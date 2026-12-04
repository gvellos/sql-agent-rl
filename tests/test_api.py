"""Agent API tests with a scripted fake model: no LLM or network needed."""

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api.app import RESULT_ROWS, create_app
from api.config import ModelConfig
from sql_agent.backends.base import Turn
from tests.test_agent import ScriptedBackend, call

GOLD = "SELECT COUNT(*) FROM customers WHERE country = 'Denmark'"


def client(toy_db, turns):
    app = create_app(models={"fake": ModelConfig(name="fake", model="fake", description="scripted")},
                     databases={"shop": toy_db}, make_backend=lambda cfg: ScriptedBackend(turns))
    return TestClient(app)


def solving_turns():
    return [Turn(tool_calls=[call("list_tables")]),
            Turn(text="Counting Danish customers.", tool_calls=[call("submit_answer", 1, query=GOLD)])]


def test_lists_models_and_databases(toy_db):
    c = client(toy_db, [])
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.get("/api/models").json() == [{"name": "fake", "description": "scripted"}]
    [db] = c.get("/api/databases").json()
    assert db["id"] == "shop" and "customers" in db["tables"]
    schema = c.get("/api/databases/shop/schema").json()
    customers = next(t for t in schema["tables"] if t["name"] == "customers")
    assert any(col["primary_key"] for col in customers["columns"])


def test_ask_returns_sql_result_and_trace(toy_db):
    r = client(toy_db, solving_turns()).post(
        "/api/ask", json={"question": "How many Danish customers?", "db_id": "shop", "model": "fake"})
    body = r.json()
    assert r.status_code == 200 and body["stop"] == "submitted" and body["submitted_sql"] == GOLD
    assert body["result"]["columns"] == ["COUNT(*)"] and len(body["result"]["rows"]) == 1
    assert [e["role"] for e in body["trace"]] == ["assistant", "tool", "assistant", "tool"]


def test_stream_sends_each_step_then_the_answer(toy_db):
    with client(toy_db, solving_turns()).stream(
            "POST", "/api/ask/stream", json={"question": "q", "db_id": "shop", "model": "fake"}) as r:
        text = "".join(r.iter_text())
    events = [(b.split("\n")[0].removeprefix("event: "), json.loads(b.split("\n")[1].removeprefix("data: ")))
              for b in text.strip().split("\n\n")]
    kinds = [k for k, _ in events]
    assert kinds == ["step", "step", "step", "step", "done"]
    assert events[0][1]["tool_calls"][0]["name"] == "list_tables"
    assert events[-1][1]["result"]["rows"] and "trace" not in events[-1][1]


def test_unknown_model_or_database_is_404(toy_db):
    c = client(toy_db, [])
    assert c.post("/api/ask", json={"question": "q", "db_id": "shop", "model": "nope"}).status_code == 404
    # a path instead of a known db_id is rejected: only discovered databases can be opened
    assert c.post("/api/ask", json={"question": "q", "db_id": "../../etc", "model": "fake"}).status_code == 404
    assert c.post("/api/ask/stream", json={"question": "q", "db_id": "x", "model": "fake"}).status_code == 404


def test_no_answer_and_large_results(toy_db):
    body = client(toy_db, [Turn(text="I don't know.")] * 3).post(
        "/api/ask", json={"question": "q", "db_id": "shop", "model": "fake"}).json()
    assert body["stop"] == "no_tool_calls" and body["result"] is None

    big = f"WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < {RESULT_ROWS + 50}) SELECT i FROM n"
    body = client(toy_db, [Turn(tool_calls=[call("submit_answer", query=big)])]).post(
        "/api/ask", json={"question": "q", "db_id": "shop", "model": "fake"}).json()
    assert len(body["result"]["rows"]) == RESULT_ROWS and body["result"]["truncated"]


def test_examples_and_reference_check(toy_db):
    from api.config import Example
    ex = Example(id="shop:1", db_id="shop", question="How many Danish customers?", evidence="",
                 difficulty="simple", sql=GOLD)
    app = create_app(models={"fake": ModelConfig(name="fake", model="fake")}, databases={"shop": toy_db},
                     examples={"shop": [ex]}, make_backend=lambda cfg: ScriptedBackend(solving_turns()))
    c = TestClient(app)
    assert c.get("/api/databases/shop/examples").json() == [
        {"id": "shop:1", "question": ex.question, "evidence": "", "difficulty": "simple"}]

    req = {"question": ex.question, "db_id": "shop", "model": "fake", "example_id": "shop:1"}
    body = c.post("/api/ask", json=req).json()
    assert body["correct"] is True and body["reference_sql"] == GOLD
    # an edited question is no longer the example: no verdict, no reference shown
    body = c.post("/api/ask", json={**req, "question": "How many customers?"}).json()
    assert body["correct"] is None and body["reference_sql"] is None
    assert c.post("/api/ask", json={**req, "example_id": "shop:999"}).status_code == 404


def test_model_server_down_is_no_verdict(toy_db):
    """A connection error is not a wrong answer: the example is not marked as failed."""
    from api.config import Example

    class Down:   # every model call fails, as when the vLLM server is not running
        def new_session(self, *a, **kw):
            return self

        def step(self):
            raise ConnectionError("Connection error.")

    ex = Example(id="shop:1", db_id="shop", question="How many Danish customers?", evidence="",
                 difficulty="simple", sql=GOLD)
    app = create_app(models={"fake": ModelConfig(name="fake", model="fake")}, databases={"shop": toy_db},
                     examples={"shop": [ex]}, make_backend=lambda cfg: Down())
    body = TestClient(app).post("/api/ask", json={"question": ex.question, "db_id": "shop",
                                                  "model": "fake", "example_id": "shop:1"}).json()
    assert body["stop"] == "error" and body["correct"] is None and body["reference_sql"] == GOLD


def test_ui_is_served(toy_db):
    page = client(toy_db, []).get("/")
    assert page.status_code == 200 and "SQL Agent" in page.text
