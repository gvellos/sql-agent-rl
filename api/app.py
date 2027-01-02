"""Agent API: ask a question about a database, get the agent's steps, final SQL and result table.

  GET  /api/health                  liveness (Kubernetes probes)
  GET  /api/models                  models the UI can pick
  GET  /api/databases               databases the UI can pick, with their tables
  GET  /api/databases/{db}/schema   columns of every table (the UI's schema panel)
  GET  /api/databases/{db}/examples example questions; asking one with its example_id also
                                    checks the answer against the reference SQL
  GET  /api/databases/{db}/suggested-notes  notes drafted from the data (sql_agent/profile.py): totals mixed
                                    in with rows, codes, one column per period, numbers kept as text
  POST /api/ask                     run the agent, return everything at the end
  POST /api/ask/stream              same, streamed as Server-Sent Events: one `step` event per
                                    model turn or tool result, then `done` with the answer
  POST /api/databases/{db}/query    run a query the user corrected (read-only, like the model's)
  With a workspace (the app on your own machine, sql_agent/workspace.py):
  PUT    /api/databases/{db}/files/{filename}   add a CSV, Excel or SQLite file (the raw body)
  PUT    /api/databases/{db}/notes              what its columns mean; given to the model as a hint
  GET    /api/databases/{db}/saved-queries      queries the user marked as correct, newest first
  PUT    /api/databases/{db}/saved-queries      save one ({question, sql}; it must run); the most similar
                                                saved ones go with each question as examples (sql_agent/saved.py)
  DELETE /api/databases/{db}/saved-queries/{id} forget one
  DELETE /api/databases/{db}                    delete one of your databases

The agent runs the same loop, tools and read-only access as the evaluation, with two additions:
`attempts` > 1 asks several times and votes. An answer with typed-in numbers is sent back once, and so is one
that counts total rows ('I alt', 'World') together with the rows they add up; run_sql results warn about it too.
The chat UI (ui/) is served at /.
Run:  uvicorn api.app:app --port 8080
"""

from __future__ import annotations

import hashlib
import json
import queue
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from sql_agent.agent import Episode
from sql_agent.backends.base import Backend
from sql_agent.db import reads_a_table
from sql_agent.env import TOTALS_SENT_BACK, SQLEnv, SQLError
from sql_agent.executor import Databases, Executor, LocalDatabases
from sql_agent.importer import ImportFileError
from sql_agent.profile import suggest_notes, total_rows
from sql_agent.reward import PRED_TIMEOUT_S, _normalise
from sql_agent.saved import compose_hint, key, similar
from sql_agent.vote import RETRY_TEMPERATURE, Vote
from sql_agent.vote import ask as ask_and_vote
from sql_agent.workspace import MAX_NOTES_CHARS, WorkspaceDatabases

from . import config

RESULT_ROWS = 200   # rows of the final answer sent to the UI
REFERENCE_TIMEOUT_S = 60.0   # the reference query of an example (a few BIRD ones are slow)
MAX_ATTEMPTS = 5
MAX_UPLOAD_MB = 200
UI_DIR = Path(__file__).resolve().parents[1] / "ui"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    db_id: str
    model: str
    evidence: str = Field(default="", max_length=2000, description="optional hint, as in BIRD")
    example_id: str | None = Field(default=None, description="an example's id: check the answer")
    attempts: int = Field(default=1, ge=1, le=MAX_ATTEMPTS, description="ask this often and vote on the result")


class QueryRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=20_000)


class NotesRequest(BaseModel):
    text: str = Field(max_length=MAX_NOTES_CHARS)


class SavedQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    sql: str = Field(min_length=1, max_length=20_000)


def saved_id(question: str) -> str:
    return hashlib.sha1(key(question).encode()).hexdigest()[:12]


def default_backend(cfg: config.ModelConfig) -> Backend:
    from sql_agent.backends.openai_compat import OpenAICompatBackend
    return OpenAICompatBackend(cfg.model, base_url=cfg.base_url, think=cfg.think, temperature=cfg.temperature)


def create_app(models: dict[str, config.ModelConfig] | None = None,
               databases: Databases | dict[str, Path] | None = None,
               make_backend: Callable[[config.ModelConfig], Backend] = default_backend,
               examples: dict[str, list[config.Example]] | None = None,
               max_turns: int = config.MAX_TURNS, allowed_hosts: list[str] | None = None) -> FastAPI:
    models = config.load_models() if models is None else models
    dbs: Databases = (config.load_databases() if databases is None else
                      LocalDatabases(databases) if isinstance(databases, dict) else databases)
    examples = config.load_examples() if examples is None else examples
    examples_by_id = {ex.id: ex for exs in examples.values() for ex in exs}
    backends: dict[tuple[str, bool], Backend] = {}   # (model, is a retry) -> client, reused across requests
    workspace = dbs if isinstance(dbs, WorkspaceDatabases) else None

    app = FastAPI(title="SQL Agent API")
    if workspace:   # no login on a personal machine, so other websites must not reach it by any name
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or config.ALLOWED_HOSTS)

    def known(db_id: str) -> None:
        if db_id not in dbs.ids():
            raise HTTPException(404, f"Unknown database '{db_id}'. See /api/databases.")

    def own(db_id: str) -> WorkspaceDatabases:
        if workspace is None:
            raise HTTPException(404, "This deployment has no workspace for your own data.")
        if db_id not in workspace.own():
            raise HTTPException(404, f"'{db_id}' is not one of your databases.")
        return workspace

    def resolve(req: AskRequest) -> None:
        if req.model not in models:
            raise HTTPException(404, f"Unknown model '{req.model}'. See /api/models.")
        known(req.db_id)
        if req.example_id is not None and examples_by_id.get(req.example_id, None) is None:
            raise HTTPException(404, f"Unknown example '{req.example_id}'.")
        for retry in {False, req.attempts > 1}:
            if (req.model, retry) not in backends:
                cfg = models[req.model]
                backends[req.model, retry] = make_backend(replace(cfg, temperature=RETRY_TEMPERATURE) if retry else cfg)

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

    def table(ex: Executor, sql: str) -> dict[str, Any]:
        try:
            r = ex.query(sql, keep=RESULT_ROWS, timeout_s=PRED_TIMEOUT_S)
        except SQLError as e:
            return {"error": str(e)}
        return {"columns": r.columns, "rows": [[str(v) if isinstance(v, bytes) else v for v in row] for row in r.rows],
                "row_count": r.row_count, "truncated": r.row_count > len(r.rows)}

    def answer(ep: Episode, v: Vote, episodes: list[Episode], used: list[dict[str, str]],
               req: AskRequest) -> dict[str, Any]:
        """The winning episode plus the submitted query's result, run again in the read-only sandbox, and
        for an example question (unchanged, on its own database) whether it matches the reference.
        used: the saved queries given to the model as examples."""
        out: dict[str, Any] = {k: v for k, v in ep.to_dict().items() if k != "trace"}
        out["saved_examples"] = [x["question"] for x in used]
        out["result"], out["correct"], out["reference_sql"] = None, None, None
        out["agree"], out["attempts"], out["chosen"] = v.agree, v.attempts, v.chosen + 1
        out["output_tokens"] = sum(e.output_tokens for e in episodes)
        out["typed_in"] = bool(ep.submitted_sql) and not reads_a_table(ep.submitted_sql)
        out["totals_sent_back"] = any(str(step.get("content", "")).startswith(TOTALS_SENT_BACK)
                                      for step in ep.to_dict()["trace"])
        ex = dbs.executor(req.db_id)
        try:
            example = examples_by_id.get(req.example_id or "")
            if example is not None and example.db_id == req.db_id and example.question == req.question.strip():
                out["reference_sql"] = example.sql
                # an error (model server down, ...) is not the model's answer: no verdict
                if ep.stop != "error":
                    out["correct"] = same_result(ex, ep.submitted_sql, example.sql)
            if ep.submitted_sql:
                out["result"] = table(ex, ep.submitted_sql)
        finally:
            ex.close()
        return out

    totals_cache: dict[tuple[str, float], dict[str, dict[str, list[str]]]] = {}

    def totals(db_id: str) -> dict[str, dict[str, list[str]]]:
        """Total rows of a database (profile.total_rows), found again only when its file changes."""
        path = workspace.own().get(db_id) if workspace else None
        k = (db_id, path.stat().st_mtime if path and path.exists() else 0.0)
        if k not in totals_cache:
            ex = dbs.executor(db_id)
            try:
                totals_cache[k] = total_rows(ex)
            except SQLError:
                totals_cache[k] = {}
            finally:
                ex.close()
        return totals_cache[k]

    def run(req: AskRequest, on_event: Callable[[dict[str, Any]], None] | None = None
            ) -> tuple[Episode, Vote, list[Episode], list[dict[str, str]]]:
        notes, used = "", []
        if workspace and req.db_id in workspace.own():
            notes, used = workspace.notes(req.db_id), similar(req.question, workspace.saved(req.db_id))
        hint = compose_hint(notes, req.evidence, used)
        check = totals(req.db_id)
        return (*ask_and_vote(backends[req.model, False], backends.get((req.model, True)),
                              lambda: SQLEnv(executor=dbs.executor(req.db_id), reject_constants=True,
                                             check_totals=check, warn_totals=check),
                              req.question, hint, req.attempts, on_event, max_turns=max_turns, preload=True), used)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "models": len(models), "workspace": workspace is not None}

    @app.get("/api/models")
    def list_models() -> list[dict[str, str]]:
        return [{"name": m.name, "description": m.description} for m in models.values()]

    @app.get("/api/databases")
    def list_databases() -> list[dict[str, Any]]:
        out = []
        for db_id in dbs.ids():
            ex = dbs.executor(db_id)
            try:
                out.append({"id": db_id, "tables": ex.tables(), "own": bool(workspace) and db_id in workspace.own()})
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
        return {"id": db_id, "tables": tables, "notes": workspace.notes(db_id) if workspace else ""}

    @app.get("/api/databases/{db_id}/examples")
    def list_examples(db_id: str) -> list[dict[str, str]]:
        known(db_id)
        return [{"id": ex.id, "question": ex.question, "evidence": ex.evidence,
                 "difficulty": ex.difficulty} for ex in examples.get(db_id, [])]

    @app.get("/api/databases/{db_id}/suggested-notes")
    def suggested_notes(db_id: str) -> dict[str, str]:
        known(db_id)
        ex = dbs.executor(db_id)
        try:
            return {"text": suggest_notes(ex, workspace.found(db_id) if workspace else None)}
        finally:
            ex.close()

    @app.post("/api/databases/{db_id}/query")
    def query(db_id: str, req: QueryRequest) -> dict[str, Any]:
        known(db_id)
        ex = dbs.executor(db_id)
        try:
            return table(ex, req.sql)
        finally:
            ex.close()

    # PUT and DELETE with no CORS headers: a browser refuses to send these from another website.
    @app.put("/api/databases/{db_id}/files/{filename}")
    async def add_file(db_id: str, filename: str, request: Request) -> dict[str, Any]:
        if workspace is None:
            raise HTTPException(404, "This deployment has no workspace for your own data.")
        with tempfile.NamedTemporaryFile() as f:
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
                f.write(chunk)
            f.flush()
            try:
                return {"id": db_id, "notes": await run_in_threadpool(workspace.add_file, db_id, Path(f.name), filename)}
            except ImportFileError as e:
                raise HTTPException(400, str(e)) from e

    @app.put("/api/databases/{db_id}/notes")
    def set_notes(db_id: str, req: NotesRequest) -> dict[str, str]:
        ws = own(db_id)
        ws.set_notes(db_id, req.text)
        return {"notes": ws.notes(db_id)}

    @app.get("/api/databases/{db_id}/saved-queries")
    def list_saved(db_id: str) -> list[dict[str, str]]:
        return [{"id": saved_id(x["question"]), **x} for x in reversed(own(db_id).saved(db_id))]

    @app.put("/api/databases/{db_id}/saved-queries")
    def save_query(db_id: str, req: SavedQueryRequest) -> list[dict[str, str]]:
        ws = own(db_id)
        ex = ws.executor(db_id)
        try:   # only a query that runs is worth showing the model
            ex.query(req.sql, keep=1, timeout_s=PRED_TIMEOUT_S)
        except SQLError as e:
            raise HTTPException(400, f"The query doesn't run: {e}") from e
        finally:
            ex.close()
        ws.save_query(db_id, req.question, req.sql)
        return list_saved(db_id)

    @app.delete("/api/databases/{db_id}/saved-queries/{query_id}")
    def forget_query(db_id: str, query_id: str) -> list[dict[str, str]]:
        ws = own(db_id)
        for x in ws.saved(db_id):
            if saved_id(x["question"]) == query_id:
                ws.forget_query(db_id, x["question"])
                return list_saved(db_id)
        raise HTTPException(404, "No such saved query.")

    @app.delete("/api/databases/{db_id}")
    def delete_database(db_id: str) -> dict[str, str]:
        own(db_id).delete(db_id)
        return {"deleted": db_id}

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        resolve(req)
        ep, v, episodes, used = run(req)
        return {**answer(ep, v, episodes, used, req), "trace": ep.trace}

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        resolve(req)   # bad requests fail with 404 before the stream starts
        events: queue.Queue[tuple[str, Any]] = queue.Queue()

        def worker() -> None:
            try:
                events.put(("done", answer(*run(req, on_event=lambda e: events.put(("step", e))), req)))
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
