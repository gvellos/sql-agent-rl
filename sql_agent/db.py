"""Running one read-only query against SQLite: the building block of every executor."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

QUERY_TIMEOUT_S = 5.0        # abort runaway queries


class SQLError(Exception):
    """A query the environment refused or that failed; shown to the model as a tool error."""


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite read-only, so no tool call can modify the database."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode(errors="replace")
    return conn


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]   # the first `keep` rows (all if keep is None)
    row_count: int      # rows the query returned in total


LITERALS = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?\*/", re.DOTALL)


def without_literals(query: str) -> str:
    """The query with text values, quoted names and comments blanked, to look at its structure."""
    return LITERALS.sub(" ", query)


def reads_a_table(query: str) -> bool:
    """False for an answer typed in by hand, such as SELECT 83.0 / 150."""
    return re.search(r"\bfrom\b", without_literals(query), re.IGNORECASE) is not None


def _check(query: str) -> str:
    q = query.strip().rstrip(";").strip()
    if not q:
        raise SQLError("Empty query.")
    if ";" in without_literals(q):
        raise SQLError("Only one statement per query is allowed.")
    if q.split(None, 1)[0].upper() not in {"SELECT", "WITH"}:
        raise SQLError("Only SELECT / WITH queries are allowed.")
    return q


def run_query(conn: sqlite3.Connection, query: str, timeout_s: float = QUERY_TIMEOUT_S,
              keep: int | None = None) -> QueryResult:
    """Run a single read-only query to the end, with a timeout, keeping only the first `keep` rows.

    The whole result is always computed, so errors and timeouts are the same whatever `keep` is;
    only the memory and the transfer are bounded."""
    q = _check(query)
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    rows: list[tuple] = []
    n = 0
    try:
        cur = conn.execute(q)
        cols = [d[0] for d in cur.description or []]
        for row in cur:
            if keep is None or n < keep:
                rows.append(row)
            n += 1
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise SQLError(f"Query timed out after {timeout_s:.0f}s.") from e
        raise SQLError(str(e)) from e
    except sqlite3.Error as e:
        raise SQLError(str(e)) from e
    finally:
        conn.set_progress_handler(None, 0)
    return QueryResult(cols, rows, n)


def execute(conn: sqlite3.Connection, query: str, timeout_s: float = QUERY_TIMEOUT_S) -> tuple[list[str], list[tuple]]:
    """Execute a single read-only query with a timeout. Returns (column names, all rows)."""
    r = run_query(conn, query, timeout_s)
    return r.columns, r.rows
