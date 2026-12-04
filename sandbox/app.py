"""SQL sandbox: the only service that holds the databases and runs the SQL the model writes.

  GET  /health                         liveness (Kubernetes probes)
  GET  /databases                      database ids
  GET  /databases/{db}/tables          table names
  POST /databases/{db}/describe        {"table"} -> columns, primary keys, foreign keys
  POST /databases/{db}/query           {"sql", "keep", "timeout_s"} -> columns, first rows, row count

A query error (bad SQL, not read-only, timeout) is a 400 with the message the model should see;
a busy sandbox answers 429. Defences, from the inside out:
  - only one SELECT / WITH statement; the SQLite authorizer allows read operations only
  - the database files are opened read-only (and are mounted read-only in Kubernetes)
  - per-query time limit, SQLite heap limit, row cap, SQL length cap, concurrency limit
  - in Kubernetes: its own pod, non-root, read-only filesystem, CPU/memory limits, and a
    network policy so that only the agent API can reach it and it can reach nothing

Settings (env vars): SANDBOX_DB_ROOTS (folders separated by ':', default BIRD dev + toy),
SANDBOX_MAX_CONCURRENT (4), SANDBOX_HEAP_MB (256).
Run:  uvicorn sandbox.app:app --port 8090
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sql_agent.db import QUERY_TIMEOUT_S, SQLError
from sql_agent.executor import LocalExecutor, find_databases

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_ROOTS = [ROOT / "data/bird/dev/dev_databases", ROOT / "data/toy/databases"]
MAX_SQL_CHARS = 20_000
MAX_KEEP = 10_000          # rows returned per query, at most
MAX_TIMEOUT_S = 60.0       # a caller may ask for more time than the default 5 s, up to this
BUSY_WAIT_S = 10.0         # wait this long for a free slot, then answer 429


class QueryRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=MAX_SQL_CHARS)
    keep: int | None = Field(default=None, ge=0, description="rows to return (default and max: MAX_KEEP)")
    timeout_s: float = Field(default=QUERY_TIMEOUT_S, gt=0, le=MAX_TIMEOUT_S)


class DescribeRequest(BaseModel):
    table: str = Field(max_length=1000)


def json_value(v: Any) -> Any:
    """SQLite values as JSON: BLOBs as the text the agent's tools would show for them."""
    return str(v) if isinstance(v, bytes) else v


def set_heap_limit(mb: int) -> None:
    """SQLite's memory limit for this process (all connections): a huge sort or join fails with
    an error instead of exhausting the container."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(f"PRAGMA hard_heap_limit = {int(mb) * 1024 * 1024}")
    finally:
        conn.close()


def create_app(databases: dict[str, Path] | None = None, max_concurrent: int | None = None,
               busy_wait_s: float = BUSY_WAIT_S) -> FastAPI:
    if databases is None:
        roots = ([Path(p) for p in os.environ["SANDBOX_DB_ROOTS"].split(":") if p]
                 if os.environ.get("SANDBOX_DB_ROOTS") else DEFAULT_DB_ROOTS)
        databases = find_databases(roots)
    slots = threading.BoundedSemaphore(max_concurrent or int(os.environ.get("SANDBOX_MAX_CONCURRENT", "4")))
    set_heap_limit(int(os.environ.get("SANDBOX_HEAP_MB", "256")))
    app = FastAPI(title="SQL Sandbox")

    def run(db_id: str, fn):
        """fn(executor) with a fresh read-only, strict connection, in one of the limited slots."""
        if db_id not in databases:
            raise HTTPException(404, f"Unknown database '{db_id}'.")
        if not slots.acquire(timeout=busy_wait_s):
            raise HTTPException(429, "The sandbox is busy; try again.")
        ex = LocalExecutor(databases[db_id], strict=True)
        try:
            return fn(ex)
        except SQLError as e:
            raise HTTPException(400, str(e)) from e
        finally:
            ex.close()
            slots.release()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "databases": len(databases)}

    @app.get("/databases")
    def list_databases() -> list[str]:
        return list(databases)

    @app.get("/databases/{db_id}/tables")
    def tables(db_id: str) -> list[str]:
        return run(db_id, lambda ex: ex.tables())

    @app.post("/databases/{db_id}/describe")
    def describe(db_id: str, req: DescribeRequest) -> dict[str, Any]:
        info = run(db_id, lambda ex: ex.table_info(req.table))
        return {"columns": [c.__dict__ for c in info.columns], "foreign_keys": info.foreign_keys}

    @app.post("/databases/{db_id}/query")
    def query(db_id: str, req: QueryRequest) -> dict[str, Any]:
        keep = MAX_KEEP if req.keep is None else min(req.keep, MAX_KEEP)
        r = run(db_id, lambda ex: ex.query(req.sql, keep=keep, timeout_s=req.timeout_s))
        return {"columns": r.columns, "rows": [[json_value(v) for v in row] for row in r.rows],
                "row_count": r.row_count}

    return app


app = create_app()
