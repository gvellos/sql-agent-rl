"""Agent API: ask a question about a database, get the agent's steps, final SQL and result table.

  GET  /api/health                  liveness (Kubernetes probes)
  GET  /api/models                  models the UI can pick
  GET  /api/databases               databases the UI can pick, with their tables
  GET  /api/databases/{db}/schema   columns of every table (the UI's schema panel)
  GET  /api/databases/{db}/examples example questions; asking one with its example_id also
                                    checks the answer against the reference SQL
  POST /api/ask                     run the agent, return everything at the end
  POST /api/ask/stream              same, streamed as Server-Sent Events: one `step` event per
                                    model turn or tool result, then `done` with the answer

The agent runs the same loop, tools and read-only sandbox as the evaluation (sql_agent), so the
served model behaves as it was measured. The chat UI (ui/) is served at /.
Run:  uvicorn api.app:app --port 8080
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
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sql_agent.agent import Episode, run_episode
from sql_agent.backends.base import Backend
from sql_agent.env import SQLEnv, SQLError
from sql_agent.executor import Databases, Executor, LocalDatabases
from sql_agent.reward import PRED_TIMEOUT_S, _normalise

from . import config

RESULT_ROWS = 200   # rows of the final answer sent to the UI
REFERENCE_TIMEOUT_S = 60.0   # the reference query of an example (a few BIRD ones are slow)
UI_DIR = Path(__file__).resolve().parents[1] / "ui"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    db_id: str
    model: str
    evidence: str = Field(default="", max_length=2000, description="optional hint, as in BIRD")
    example_id: str | None = Field(default=None, description="an example's id: check the answer")


def default_backend(cfg: config.ModelConfig) -> Backend:
    from sql_agent.backends.openai_compat import OpenAICompatBackend
    return OpenAICompatBackend(cfg.model, base_url=cfg.base_url, think=cfg.think)


def create_app(models: dict[str, config.ModelConfig] | None = None,
               databases: Databases | dict[str, Path] | None = None,
               make_backend: Callable[[config.ModelConfig], Backend] = default_backend,
               examples: dict[str, list[config.Example]] | None = None,
               max_turns: int = config.MAX_TURNS) -> FastAPI:
    models = config.load_models() if models is None else models
    dbs: Databases = (config.load_databases() if databases is None else
                      LocalDatabases(databases) if isinstance(databases, dict) else databases)
    examples = config.load_examples() if examples is None else examples
    examples_by_id = {ex.id: ex for exs in examples.values() for ex in exs}
    backends: dict[str, Backend] = {}   # one client per model, reused across requests

    app = FastAPI(title="SQL Agent API")

    def known(db_id: str) -> None:
        if db_id not in dbs.ids():
            raise HTTPException(404, f"Unknown database '{db_id}'. See /api/databases.")

    def resolve(req: AskRequest) -> Backend:
        if req.model not in models:
            raise HTTPException(404, f"Unknown model '{req.model}'. See /api/models.")
        known(req.db_id)
        if req.example_id is not None and examples_by_id.get(req.example_id, None) is None:
            raise HTTPException(404, f"Unknown example '{req.example_id}'.")
        if req.model not in backends:
            backends[req.model] = make_backend(models[req.model])
        return backends[req.model]

    def same_result(ex: Executor, pred: str | None, reference: str) -> bool | None:
        """Execution match (sets of rows, as in the evaluation); None if it can't be decided."""
        try:
            gold = ex.query(reference, timeout_s=REFERENCE_TIMEOUT_S)
        except SQLError:
            return None   # the reference itself fails or is too slow: no verdict
        if not pred:
            return False
        try:
            got = ex.query(pred, timeout_s=PRED_TIMEOUT_S)
        except SQLError:
            return False
        if len(gold.rows) < gold.row_count or len(got.rows) < got.row_count:
            return None   # results larger than the sandbox returns: can't compare
        return _normalise(got.rows) == _normalise(gold.rows)

    def answer(ep: Episode, req: AskRequest) -> dict[str, Any]:
        """The episode plus the submitted query's result, run again in the read-only sandbox, and
        for an example question (unchanged, on its own database) whether it matches the reference."""
        out: dict[str, Any] = {k: v for k, v in ep.to_dict().items() if k != "trace"}
        out["result"], out["correct"], out["reference_sql"] = None, None, None
        ex = dbs.executor(req.db_id)
        try:
            example = examples_by_id.get(req.example_id or "")
            if example is not None and example.db_id == req.db_id and example.question == req.question.strip():
                out["reference_sql"] = example.sql
                # an error (model server down, ...) is not the model's answer: no verdict
                if ep.stop != "error":
                    out["correct"] = same_result(ex, ep.submitted_sql, example.sql)
            if ep.submitted_sql:
                try:
                    r = ex.query(ep.submitted_sql, keep=RESULT_ROWS)
                    out["result"] = {"columns": r.columns, "rows": [list(row) for row in r.rows],
                                     "truncated": r.row_count > len(r.rows)}
                except SQLError as e:
                    out["result"] = {"error": str(e)}
        finally:
            ex.close()
        return out

    def run(req: AskRequest, backend: Backend,
            on_event: Callable[[dict[str, Any]], None] | None = None) -> Episode:
        env = SQLEnv(executor=dbs.executor(req.db_id))
        try:
            return run_episode(backend, env, req.question, req.evidence, max_turns=max_turns,
                               on_event=on_event)
        finally:
            env.close()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "models": len(models)}

    @app.get("/api/models")
    def list_models() -> list[dict[str, str]]:
        return [{"name": m.name, "description": m.description} for m in models.values()]

    @app.get("/api/databases")
    def list_databases() -> list[dict[str, Any]]:
        out = []
        for db_id in dbs.ids():
            ex = dbs.executor(db_id)
            try:
                out.append({"id": db_id, "tables": ex.tables()})
            finally:
                ex.close()
        return out

    @app.get("/api/databases/{db_id}/schema")
    def schema(db_id: str) -> dict[str, Any]:
        known(db_id)
        ex = dbs.executor(db_id)
        try:
            tables = [{"name": t, "columns": [c.__dict__ for c in ex.table_info(t).columns]}
                      for t in ex.tables()]
        finally:
            ex.close()
        return {"id": db_id, "tables": tables}

    @app.get("/api/databases/{db_id}/examples")
    def list_examples(db_id: str) -> list[dict[str, str]]:
        known(db_id)
        return [{"id": ex.id, "question": ex.question, "evidence": ex.evidence,
                 "difficulty": ex.difficulty} for ex in examples.get(db_id, [])]

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        backend = resolve(req)
        ep = run(req, backend)
        return {**answer(ep, req), "trace": ep.trace}

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        backend = resolve(req)   # bad requests fail with 404 before the stream starts
        events: queue.Queue[tuple[str, Any]] = queue.Queue()

        def worker() -> None:
            try:
                ep = run(req, backend, on_event=lambda e: events.put(("step", e)))
                events.put(("done", answer(ep, req)))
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

    if UI_DIR.is_dir():   # last, so the /api routes take precedence
        app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")
    return app


app = create_app()
