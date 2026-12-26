"""SQL environment: the tools the agent can call, executed against a read-only SQLite database.

The same environment is used for baselines, evaluation and RL rollouts, so every model
is scored under identical conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .db import (
    QUERY_TIMEOUT_S,
    QueryResult,
    SQLError,
    connect_readonly,
    execute,
    reads_a_table,
    run_query,
)
from .executor import Executor, LocalExecutor

__all__ = [
    "QUERY_TIMEOUT_S",
    "TOOLS",
    "QueryResult",
    "SQLEnv",
    "SQLError",
    "ToolResult",
    "connect_readonly",
    "execute",
    "format_table",
    "run_query",
]

MAX_ROWS_SHOWN = 20          # rows returned to the model per query
MAX_CELL_CHARS = 80          # truncate long text cells

CONSTANT_ANSWER = ("Error: the final query must compute the answer from the tables, not from numbers you copied. "
                   "Combine your queries into one query and submit that.")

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


def format_table(cols: list[str], rows: list[tuple], max_rows: int = MAX_ROWS_SHOWN,
                 total: int | None = None) -> str:
    """total: rows the query returned (rows may hold only the first ones); default len(rows)."""
    total = len(rows) if total is None else total

    def cell(v: Any) -> str:
        s = "NULL" if v is None else str(v)
        return s if len(s) <= MAX_CELL_CHARS else s[: MAX_CELL_CHARS - 3] + "..."

    lines = [" | ".join(cols)] + [" | ".join(cell(v) for v in r) for r in rows[:max_rows]]
    if total > max_rows:
        lines.append(f"... ({total} rows total, showing first {max_rows})")
    elif not total:
        lines.append("(0 rows)")
    return "\n".join(lines)


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    done: bool = False  # True when the agent submitted its answer


@dataclass
class SQLEnv:
    """One episode's environment: a database plus a record of what the agent submitted.

    The queries run on `executor` if given (e.g. the sandbox service), else on the file db_path."""

    db_path: str | Path | None = None
    submitted_sql: str | None = None
    last_ok_sql: str | None = None   # last run_sql that executed without error (diagnostics)
    tool_calls: int = 0
    executor: Executor | None = field(default=None, repr=False)
    # Send back, once, an answer with the numbers typed in (SELECT 83.0 / 150) instead of a query.
    # Off in the evaluation and in training so far, so results stay comparable.
    reject_constants: bool = False
    # {table: {column: meaning}} in lower case, shown by describe_table (data.load_descriptions)
    descriptions: dict[str, dict[str, str]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.executor is None:
            if self.db_path is None:
                raise ValueError("SQLEnv needs a db_path or an executor")
            self.executor = LocalExecutor(self.db_path)

    def close(self) -> None:
        self.executor.close()

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        self.tool_calls += 1
        try:
            if name == "list_tables":
                return ToolResult("\n".join(self.executor.tables()))
            if name == "describe_table":
                return ToolResult(self._describe(str(args.get("table", ""))))
            if name == "run_sql":
                r = self.executor.query(str(args.get("query", "")), keep=MAX_ROWS_SHOWN)
                self.last_ok_sql = str(args.get("query", ""))
                return ToolResult(format_table(r.columns, r.rows, total=r.row_count))
            if name == "submit_answer":
                query = str(args.get("query", ""))
                if self.reject_constants and not reads_a_table(query):
                    self.reject_constants = False
                    return ToolResult(CONSTANT_ANSWER, is_error=True)
                self.executor.query(query, keep=0)  # must run to the end without an error
                self.submitted_sql = query
                return ToolResult("Answer submitted.", done=True)
            return ToolResult(f"Unknown tool '{name}'.", is_error=True)
        except SQLError as e:
            return ToolResult(f"Error: {e}", is_error=True)

    def _describe(self, table: str) -> str:
        info = self.executor.table_info(table)
        meaning = self.descriptions.get(table.lower(), {})
        lines = [f"Table {table}:"]
        for c in info.columns:
            extra = " PRIMARY KEY" if c.primary_key else ""
            if c.name in info.foreign_keys:
                extra += f" -> {info.foreign_keys[c.name]}"
            if c.name.lower() in meaning:
                extra += f" -- {meaning[c.name.lower()]}"
            lines.append(f"  {c.name} {c.type}{extra}")
        quoted = '"' + table.replace('"', '""') + '"'
        ex = self.executor.query(f"SELECT * FROM {quoted} LIMIT 3")
        lines += ["Example rows:", format_table(ex.columns, ex.rows)]
        return "\n".join(lines)
