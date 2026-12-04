"""Where the agent's SQL runs: a local SQLite file, or the sandbox service over HTTP.

The environment (env.SQLEnv) only talks to an Executor, so the same tools behave identically
in evaluation and training (LocalExecutor, the database file next to the code) and in the
deployed system (RemoteExecutor: the agent API has no database files and sends every query to
the sandbox service, which holds them read-only and enforces the limits).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .db import (
    QUERY_TIMEOUT_S,
    QueryResult,
    SQLError,
    connect_readonly,
    execute,
    run_query,
)


@dataclass
class Column:
    name: str
    type: str
    primary_key: bool


@dataclass
class TableInfo:
    columns: list[Column]
    foreign_keys: dict[str, str] = field(default_factory=dict)   # column -> "table.column"


class Executor(Protocol):
    def tables(self) -> list[str]: ...
    def table_info(self, table: str) -> TableInfo: ...
    def query(self, sql: str, keep: int | None = None, timeout_s: float = QUERY_TIMEOUT_S) -> QueryResult:
        """Run the query to the end; return its first `keep` rows (all if None) and the row count."""
    def close(self) -> None: ...


# SQLite authorizer codes a SELECT needs; anything else (PRAGMA, ATTACH, writes, ...) is denied.
_READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                 getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def _read_only_authorizer(action: int, *_: Any) -> int:
    return sqlite3.SQLITE_OK if action in _READ_ACTIONS else sqlite3.SQLITE_DENY


class LocalExecutor:
    """One SQLite file, opened read-only. strict=True (the sandbox) also lets the queries the
    model writes perform only read operations (SQLite authorizer), on top of the read-only mode
    and the SELECT/WITH-only check."""

    def __init__(self, db_path: str | Path, strict: bool = False):
        self.db_path, self.strict = Path(db_path), strict
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = connect_readonly(self.db_path)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def tables(self) -> list[str]:
        _, rows = execute(self.conn, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        return [r[0] for r in rows if not r[0].startswith("sqlite_")]

    def table_info(self, table: str) -> TableInfo:
        _, names = execute(self.conn, "SELECT name FROM sqlite_master WHERE type='table'")
        if table not in {n[0] for n in names}:
            raise SQLError(f"No table named '{table}'. Use list_tables.")
        quoted = '"' + table.replace('"', '""') + '"'
        cols = self.conn.execute(f"PRAGMA table_info({quoted})").fetchall()
        fks = self.conn.execute(f"PRAGMA foreign_key_list({quoted})").fetchall()
        return TableInfo(columns=[Column(c[1], c[2], bool(c[5])) for c in cols],
                         foreign_keys={fk[3]: f"{fk[2]}.{fk[4]}" for fk in fks})

    def query(self, sql: str, keep: int | None = None, timeout_s: float = QUERY_TIMEOUT_S) -> QueryResult:
        if not self.strict:
            return run_query(self.conn, sql, timeout_s, keep)
        self.conn.set_authorizer(_read_only_authorizer)
        try:
            return run_query(self.conn, sql, timeout_s, keep)
        except SQLError as e:
            if "not authorized" in str(e):
                raise SQLError("Only read-only queries are allowed.") from e
            raise
        finally:
            self.conn.set_authorizer(None)


class RemoteExecutor:
    """One database of the sandbox service (sandbox/app.py). Errors come back as SQLError, so
    the model sees exactly the messages it would see locally."""

    def __init__(self, base_url: str, db_id: str, client: Any = None):
        import httpx
        self.db_id = db_id
        self.client = client or httpx.Client(base_url=base_url)

    def _call(self, method: str, path: str, timeout_s: float = QUERY_TIMEOUT_S, **kw: Any) -> Any:
        r = self.client.request(method, path, timeout=timeout_s + 10, **kw)
        if r.status_code == 400:
            raise SQLError(r.json()["detail"])
        r.raise_for_status()   # 404 / 429 / 5xx: an infrastructure problem, not the model's mistake
        return r.json()

    def tables(self) -> list[str]:
        return self._call("GET", f"/databases/{self.db_id}/tables")

    def table_info(self, table: str) -> TableInfo:
        d = self._call("POST", f"/databases/{self.db_id}/describe", json={"table": table})
        return TableInfo([Column(**c) for c in d["columns"]], d["foreign_keys"])

    def query(self, sql: str, keep: int | None = None, timeout_s: float = QUERY_TIMEOUT_S) -> QueryResult:
        d = self._call("POST", f"/databases/{self.db_id}/query", timeout_s,
                       json={"sql": sql, "keep": keep, "timeout_s": timeout_s})
        return QueryResult(d["columns"], [tuple(r) for r in d["rows"]], d["row_count"])

    def close(self) -> None:
        pass   # the HTTP client is shared by all databases of one sandbox


class Databases(Protocol):
    """The databases a service can use, and an Executor for each."""

    def ids(self) -> list[str]: ...
    def executor(self, db_id: str) -> Executor: ...


class LocalDatabases:
    def __init__(self, paths: dict[str, Path], strict: bool = False):
        self.paths, self.strict = paths, strict

    def ids(self) -> list[str]:
        return list(self.paths)

    def executor(self, db_id: str) -> Executor:
        return LocalExecutor(self.paths[db_id], strict=self.strict)


class SandboxDatabases:
    def __init__(self, base_url: str, client: Any = None):
        import httpx
        self.base_url = base_url
        self.client = client or httpx.Client(base_url=base_url)

    def ids(self) -> list[str]:
        r = self.client.get("/databases", timeout=10)
        r.raise_for_status()
        return r.json()

    def executor(self, db_id: str) -> Executor:
        return RemoteExecutor(self.base_url, db_id, client=self.client)


def find_databases(roots: list[Path]) -> dict[str, Path]:
    """db_id -> file for every <root>/<db>/<db>.sqlite; the first root wins on a name clash.
    Only these files can be opened, so a request can never name an arbitrary path."""
    dbs: dict[str, Path] = {}
    for root in roots:
        for d in sorted(root.glob("*/")) if root.is_dir() else []:
            f = d / f"{d.name}.sqlite"
            if f.is_file():
                dbs.setdefault(d.name, f)
    return dbs
