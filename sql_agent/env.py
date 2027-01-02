"""SQL environment: the tools the agent can call, executed against a read-only SQLite database.

The same environment is used for baselines, evaluation and RL rollouts, so every model
is scored under identical conditions.
"""

from __future__ import annotations

import re
from collections import Counter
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

TOTALS_SENT_BACK = "Error: not submitted. This query adds up or ranks rows"   # start of the message
TOTALS_WARNING = "Warning: this query adds up or ranks rows"
COMPARE_ROWS = 1000             # rows compared with and without the total rows
WITH_START = re.compile(r"\s*WITH(\s+RECURSIVE)?\s+", re.IGNORECASE)
ADDS_UP = re.compile(r"\b(SUM|TOTAL|AVG|COUNT|MAX|MIN)\s*\(|\bORDER\s+BY\b", re.IGNORECASE)


def names(query: str, name: str) -> bool:
    """Does the query name this table or column (as a whole word, quoted or not, any case)?"""
    return re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", query, re.IGNORECASE) is not None


def unfiltered_totals(query: str, totals: dict[str, dict[str, list[str]]]) -> list[tuple[str, str, list[str]]]:
    """(table, column, total values) for each column with total rows that a query adding up or ranking rows of
    its table never names: nothing may then keep the totals out, and they are counted with the rows they add up."""
    if not ADDS_UP.search(query):
        return []
    return [(t, c, values) for t, cols in totals.items() if names(query, t)
            for c, values in cols.items() if not names(query, c)]


def without_totals(query: str, found: list[tuple[str, str, list[str]]]) -> str:
    """The query with the total rows of these columns hidden: a CTE named like each table shadows it."""
    conds: dict[str, list[str]] = {}
    for t, c, values in found:
        col = '"' + c.replace('"', '""') + '"'
        listed = ", ".join("'" + v.replace("'", "''") + "'" for v in values)
        conds.setdefault(t, []).append(f"COALESCE({col} NOT IN ({listed}), 1)")
    ctes = ", ".join(f'"{t.replace(chr(34), chr(34) * 2)}" AS (SELECT * FROM main."{t.replace(chr(34), chr(34) * 2)}" '
                     f"WHERE {' AND '.join(cs)})" for t, cs in conds.items())
    if m := WITH_START.match(query):
        return query[:m.end()] + ctes + ", " + query[m.end():]
    return f"WITH {ctes} {query}"


def counts_totals(executor: Executor, query: str, totals: dict[str, dict[str, list[str]]]
                  ) -> list[tuple[str, str, list[str]]]:
    """The unfiltered total columns (unfiltered_totals) whose total rows change the query's result: hiding them
    gives a different answer. Any doubt (the rewritten query fails) counts as no."""
    found = unfiltered_totals(query, totals)
    if not found:
        return []
    try:
        a = executor.query(query, keep=COMPARE_ROWS)
        b = executor.query(without_totals(query, found), keep=COMPARE_ROWS)
    except SQLError:
        return []
    same = a.row_count == b.row_count and Counter(map(tuple, a.rows)) == Counter(map(tuple, b.rows))
    return [] if same else found


def totals_message(found: list[tuple[str, str, list[str]]], warning: bool = False) -> str:
    def shown(values: list[str]) -> str:
        return ", ".join(repr(v) for v in values[:3]) + (f" … ({len(values)} in all)" if len(values) > 3 else "")
    cols = " or ".join(f"{c} ({shown(v)} {'holds the total' if len(v) == 1 else 'hold totals'} of its other rows)"
                       for _, c, v in found)
    tables = ", ".join(dict.fromkeys(t for t, _, _ in found))
    start = TOTALS_WARNING if warning else TOTALS_SENT_BACK
    return (f"{start} of {tables} but never filters {cols}, so "
            "those rows are counted together with the rows they add up. Filter each of these columns: to its "
            "total row alone (such as everyone, all ages) or leaving the total rows out. Then submit again.")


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
    totals_sent_back: bool = False   # the total-rows check sent an answer back (diagnostics)
    executor: Executor | None = field(default=None, repr=False)
    # Send back, once, an answer with the numbers typed in (SELECT 83.0 / 150) instead of a query.
    # Off in the evaluation and in training so far, so results stay comparable.
    reject_constants: bool = False
    # Send back, once, an answer that adds up or ranks rows without filtering a column that has total rows
    # ({table: {column: total values}}, profile.total_rows); empty = no check.
    check_totals: dict[str, dict[str, list[str]]] = field(default_factory=dict, repr=False)
    # The same, as a warning under each run_sql result while the model explores (costs no turn).
    warn_totals: dict[str, dict[str, list[str]]] = field(default_factory=dict, repr=False)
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
                out = format_table(r.columns, r.rows, total=r.row_count)
                if self.warn_totals and (found := counts_totals(self.executor, self.last_ok_sql, self.warn_totals)):
                    out += "\n\n" + totals_message(found, warning=True)
                return ToolResult(out)
            if name == "submit_answer":
                query = str(args.get("query", ""))
                if self.reject_constants and not reads_a_table(query):
                    self.reject_constants = False
                    return ToolResult(CONSTANT_ANSWER, is_error=True)
                self.executor.query(query, keep=0)  # must run to the end without an error
                if self.check_totals and (found := counts_totals(self.executor, query, self.check_totals)):
                    self.check_totals = {}
                    self.totals_sent_back = True
                    return ToolResult(totals_message(found), is_error=True)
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
