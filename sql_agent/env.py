"""SQL environment: the tools the agent can call, executed against a read-only SQLite database.

The same environment is used for baselines, evaluation and RL rollouts, so every model
is scored under identical conditions.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_ROWS_SHOWN = 20          # rows returned to the model per query
MAX_CELL_CHARS = 80          # truncate long text cells
QUERY_TIMEOUT_S = 5.0        # abort runaway queries

# Provider-neutral tool specs (JSON Schema). Backends convert these to their own format.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_tables",
        "description": "List all tables in the database.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "describe_table",
        "description": "Show the columns (name, type, primary/foreign keys) and 3 example rows of a table.",
        "parameters": {
            "type": "object",
            "properties": {"table": {"type": "string", "description": "Table name"}},
            "required": ["table"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_sql",
        "description": (
            "Run a read-only SQL query (SELECT or WITH) and see up to "
            f"{MAX_ROWS_SHOWN} result rows. Use this to explore data and test queries."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "SQLite query"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit the final SQL query that answers the question. This ends the task.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Final SQLite query"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


class SQLError(Exception):
    """A query the environment refused or that failed; shown to the model as a tool error."""


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite read-only, so no tool call can modify the database."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode(errors="replace")
    return conn


def execute(conn: sqlite3.Connection, query: str, timeout_s: float = QUERY_TIMEOUT_S,
            max_rows: int | None = None) -> tuple[list[str], list[tuple]]:
    """Execute a single read-only query with a timeout. Returns (column names, rows).

    max_rows: fetch at most this many rows (None = all; the reward needs the full result)."""
    q = query.strip().rstrip(";").strip()
    if not q:
        raise SQLError("Empty query.")
    if ";" in q:
        raise SQLError("Only one statement per query is allowed.")
    if q.split(None, 1)[0].upper() not in {"SELECT", "WITH"}:
        raise SQLError("Only SELECT / WITH queries are allowed.")

    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = conn.execute(q)
        rows = cur.fetchall() if max_rows is None else cur.fetchmany(max_rows)
        cols = [d[0] for d in cur.description or []]
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise SQLError(f"Query timed out after {timeout_s:.0f}s.") from e
        raise SQLError(str(e)) from e
    except sqlite3.Error as e:
        raise SQLError(str(e)) from e
    finally:
        conn.set_progress_handler(None, 0)
    return cols, rows


def format_table(cols: list[str], rows: list[tuple], max_rows: int = MAX_ROWS_SHOWN) -> str:
    def cell(v: Any) -> str:
        s = "NULL" if v is None else str(v)
        return s if len(s) <= MAX_CELL_CHARS else s[: MAX_CELL_CHARS - 3] + "..."

    lines = [" | ".join(cols)] + [" | ".join(cell(v) for v in r) for r in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows)} rows total, showing first {max_rows})")
    elif not rows:
        lines.append("(0 rows)")
    return "\n".join(lines)


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    done: bool = False  # True when the agent submitted its answer


@dataclass
class SQLEnv:
    """One episode's environment: a database plus a record of what the agent submitted."""

    db_path: str | Path
    submitted_sql: str | None = None
    last_ok_sql: str | None = None   # last run_sql that executed without error (diagnostics)
    tool_calls: int = 0
    _conn: sqlite3.Connection | None = field(default=None, repr=False)

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = connect_readonly(self.db_path)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        self.tool_calls += 1
        try:
            if name == "list_tables":
                _, rows = execute(self.conn, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
                return ToolResult("\n".join(r[0] for r in rows if not r[0].startswith("sqlite_")))
            if name == "describe_table":
                return ToolResult(self._describe(str(args.get("table", ""))))
            if name == "run_sql":
                cols, rows = execute(self.conn, str(args.get("query", "")))
                self.last_ok_sql = str(args.get("query", ""))
                return ToolResult(format_table(cols, rows))
            if name == "submit_answer":
                query = str(args.get("query", ""))
                execute(self.conn, query)  # must at least run
                self.submitted_sql = query
                return ToolResult("Answer submitted.", done=True)
            return ToolResult(f"Unknown tool '{name}'.", is_error=True)
        except SQLError as e:
            return ToolResult(f"Error: {e}", is_error=True)

    def _describe(self, table: str) -> str:
        _, names = execute(self.conn, "SELECT name FROM sqlite_master WHERE type='table'")
        if table not in {n[0] for n in names}:
            raise SQLError(f"No table named '{table}'. Use list_tables.")
        quoted = '"' + table.replace('"', '""') + '"'
        cols = self.conn.execute(f"PRAGMA table_info({quoted})").fetchall()
        fks = self.conn.execute(f"PRAGMA foreign_key_list({quoted})").fetchall()
        fk_map = {fk[3]: f"{fk[2]}.{fk[4]}" for fk in fks}
        lines = [f"Table {table}:"]
        for _, name, ctype, _, _, pk in cols:
            extra = " PRIMARY KEY" if pk else ""
            if name in fk_map:
                extra += f" -> {fk_map[name]}"
            lines.append(f"  {name} {ctype}{extra}")
        ecols, erows = execute(self.conn, f"SELECT * FROM {quoted} LIMIT 3")
        lines += ["Example rows:", format_table(ecols, erows)]
        return "\n".join(lines)
