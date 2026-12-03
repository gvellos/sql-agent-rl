"""Agent API: ask a question about a database, get the agent's steps, final SQL and result table.

  GET  /api/health                  liveness (Kubernetes probes)
  GET  /api/models                  models the UI can pick
  GET  /api/databases               databases the UI can pick, with their tables
  GET  /api/databases/{db}/schema   columns of every table (the UI's schema panel)
  POST /api/ask                     run the agent, return everything at the end
  POST /api/ask/stream              same, streamed as Server-Sent Events: one `step` event per
                                    model turn or tool result, then `done` with the answer

The agent runs the same loop, tools and read-only sandbox as the evaluation (sql_agent), so the
served model behaves as it was measured. Run:  uvicorn api.app:app --port 8080
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from sql_agent.agent import Episode, run_episode
from sql_agent.backends.base import Backend
from sql_agent.env import SQLEnv, SQLError, connect_readonly, execute

from . import config

RESULT_ROWS = 200   # rows of the final answer sent to the UI


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    db_id: str
    model: str
    evidence: str = Field(default="", max_length=2000, description="optional hint, as in BIRD")


def default_backend(cfg: config.ModelConfig) -> Backend:
    from sql_agent.backends.openai_compat import OpenAICompatBackend
    return OpenAICompatBackend(cfg.model, base_url=cfg.base_url, think=cfg.think)


def create_app(models: dict[str, config.ModelConfig] | None = None,
               databases: dict[str, Path] | None = None,
               make_backend: Callable[[config.ModelConfig], Backend] = default_backend,
               max_turns: int = config.MAX_TURNS) -> FastAPI:
    models = config.load_models() if models is None else models
    databases = config.find_databases() if databases is None else databases
    backends: dict[str, Backend] = {}   # one client per model, reused across requests

    app = FastAPI(title="SQL Agent API")

    def resolve(req: AskRequest) -> tuple[Backend, Path]:
        if req.model not in models:
            raise HTTPException(404, f"Unknown model '{req.model}'. See /api/models.")
        if req.db_id not in databases:
            raise HTTPException(404, f"Unknown database '{req.db_id}'. See /api/databases.")
        if req.model not in backends:
            backends[req.model] = make_backend(models[req.model])
        return backends[req.model], databases[req.db_id]

    def answer(ep: Episode, db_path: Path) -> dict[str, Any]:
        """The episode plus the submitted query's result, run again in the read-only sandbox."""
        out: dict[str, Any] = {k: v for k, v in ep.to_dict().items() if k != "trace"}
        out["result"] = None
        if ep.submitted_sql:
            conn = connect_readonly(db_path)
            try:
                cols, rows = execute(conn, ep.submitted_sql, max_rows=RESULT_ROWS + 1)
                out["result"] = {"columns": cols, "rows": [list(r) for r in rows[:RESULT_ROWS]],
                                 "truncated": len(rows) > RESULT_ROWS}
            except SQLError as e:
                out["result"] = {"error": str(e)}
            finally:
                conn.close()
        return out

    def run(req: AskRequest, backend: Backend, db_path: Path,
            on_event: Callable[[dict[str, Any]], None] | None = None) -> Episode:
        env = SQLEnv(db_path)
        try:
            return run_episode(backend, env, req.question, req.evidence, max_turns=max_turns,
                               on_event=on_event)
        finally:
            env.close()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "models": len(models), "databases": len(databases)}

    @app.get("/api/models")
    def list_models() -> list[dict[str, str]]:
        return [{"name": m.name, "description": m.description} for m in models.values()]

    @app.get("/api/databases")
    def list_databases() -> list[dict[str, Any]]:
        out = []
        for db_id, path in databases.items():
            conn = connect_readonly(path)
            try:
                _, rows = execute(conn, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            finally:
                conn.close()
            out.append({"id": db_id, "tables": [r[0] for r in rows if not r[0].startswith("sqlite_")]})
        return out

    @app.get("/api/databases/{db_id}/schema")
    def schema(db_id: str) -> dict[str, Any]:
        if db_id not in databases:
            raise HTTPException(404, f"Unknown database '{db_id}'.")
        conn = connect_readonly(databases[db_id])
        try:
            _, names = execute(conn, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            tables = []
            for (name,) in names:
                if name.startswith("sqlite_"):
                    continue
                quoted = '"' + name.replace('"', '""') + '"'
                cols = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
                tables.append({"name": name, "columns": [
                    {"name": c[1], "type": c[2], "primary_key": bool(c[5])} for c in cols]})
        finally:
            conn.close()
        return {"id": db_id, "tables": tables}

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        backend, db_path = resolve(req)
        ep = run(req, backend, db_path)
        return {**answer(ep, db_path), "trace": ep.trace}

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        backend, db_path = resolve(req)   # bad requests fail with 404 before the stream starts
        events: queue.Queue[tuple[str, Any]] = queue.Queue()

        def worker() -> None:
            try:
                ep = run(req, backend, db_path, on_event=lambda e: events.put(("step", e)))
                events.put(("done", answer(ep, db_path)))
            except Exception as e:  # noqa: BLE001 - reported to the client as an event
                events.put(("error", {"text": f"{type(e).__name__}: {e}"}))

        def stream() -> Iterator[str]:
            threading.Thread(target=worker, daemon=True).start()
            while True:
                kind, data = events.get()
                yield f"event: {kind}\ndata: {json.dumps(data, default=str)}\n\n"
                if kind != "step":
                    return

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
