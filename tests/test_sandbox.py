"""SQL sandbox service, and the agent tools running through it (RemoteExecutor)."""

import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api.app import create_app as create_api
from api.config import ModelConfig
from sandbox.app import MAX_KEEP, create_app
from sql_agent.env import SQLEnv
from sql_agent.executor import RemoteExecutor, SandboxDatabases
from tests.test_agent import ScriptedBackend
from tests.test_api import GOLD, solving_turns

# RemoteExecutor sets an HTTP timeout, which Starlette's test client only warns about
pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")


@pytest.fixture
def sandbox(toy_db):
    return TestClient(create_app(databases={"shop": toy_db}))


def test_query_describe_and_limits(sandbox):
    assert sandbox.get("/health").json()["status"] == "ok"
    assert sandbox.get("/databases").json() == ["shop"]
    assert "customers" in sandbox.get("/databases/shop/tables").json()
    d = sandbox.post("/databases/shop/describe", json={"table": "customers"}).json()
    assert d["columns"][0] == {"name": "id", "type": "INTEGER", "primary_key": True}

    r = sandbox.post("/databases/shop/query", json={"sql": "SELECT name FROM customers", "keep": 2}).json()
    assert r["columns"] == ["name"] and len(r["rows"]) == 2 and r["row_count"] > 2

    big = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 20000) SELECT i FROM n"
    r = sandbox.post("/databases/shop/query", json={"sql": big}).json()
    assert len(r["rows"]) == MAX_KEEP and r["row_count"] == 20000


@pytest.mark.parametrize("sql, message", [
    ("DELETE FROM customers", "Only SELECT"),
    ("SELECT 1; DROP TABLE customers", "one statement"),
    ("SELECT * FROM pragma_table_info('customers')", "read-only"),
    ("SELECT * FROM nope", "no such table"),
])
def test_rejected_queries_are_400_with_the_reason(sandbox, sql, message):
    r = sandbox.post("/databases/shop/query", json={"sql": sql})
    assert r.status_code == 400 and message in r.json()["detail"]


def test_timeout_unknown_db_and_bad_requests(sandbox):
    forever = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    r = sandbox.post("/databases/shop/query", json={"sql": forever, "timeout_s": 0.3})
    assert r.status_code == 400 and "timed out" in r.json()["detail"]
    assert sandbox.post("/databases/../shop/query", json={"sql": "SELECT 1"}).status_code == 404
    assert sandbox.post("/databases/x/query", json={"sql": "SELECT 1"}).status_code == 404
    assert sandbox.post("/databases/shop/query", json={"sql": "SELECT 1", "timeout_s": 999}).status_code == 422
    assert sandbox.post("/databases/shop/query", json={"sql": "x" * 30_000}).status_code == 422


def test_busy_sandbox_answers_429(toy_db):
    c = TestClient(create_app(databases={"shop": toy_db}, max_concurrent=1, busy_wait_s=0.2))
    forever = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    slow = threading.Thread(target=lambda: c.post("/databases/shop/query", json={"sql": forever, "timeout_s": 2}))
    slow.start()
    try:
        for _ in range(50):   # until the slow query holds the only slot
            r = c.post("/databases/shop/query", json={"sql": "SELECT 1"})
            if r.status_code == 429:
                break
        assert r.status_code == 429
    finally:
        slow.join()


def test_agent_tools_are_identical_locally_and_through_the_sandbox(toy_db, sandbox):
    local, remote = SQLEnv(toy_db), SQLEnv(executor=RemoteExecutor("", "shop", client=sandbox))
    calls = [("list_tables", {})] + [("describe_table", {"table": t}) for t in local.call("list_tables", {}).content.split()]
    calls += [("describe_table", {"table": "nope"}), ("run_sql", {"query": "SELECT * FROM order_items"}),
              ("run_sql", {"query": "SELECT name FROM customers WHERE 0"}), ("run_sql", {"query": "UPDATE x SET y = 1"}),
              ("run_sql", {"query": "SELECT * FROM nope"}), ("submit_answer", {"query": GOLD})]
    for name, args in calls:
        a, b = local.call(name, args), remote.call(name, args)
        assert (a.content, a.is_error, a.done) == (b.content, b.is_error, b.done), (name, args)
    assert local.submitted_sql == remote.submitted_sql == GOLD


def test_agent_api_runs_on_the_sandbox(toy_db, sandbox):
    from api.config import Example
    ex = Example(id="shop:1", db_id="shop", question="How many Danish customers?", evidence="",
                 difficulty="simple", sql=GOLD)
    api = TestClient(create_api(models={"fake": ModelConfig(name="fake", model="fake")},
                                databases=SandboxDatabases("", client=sandbox), examples={"shop": [ex]},
                                make_backend=lambda cfg: ScriptedBackend(solving_turns())))
    assert [d["id"] for d in api.get("/api/databases").json()] == ["shop"]
    assert api.get("/api/databases/shop/schema").json()["tables"]
    body = api.post("/api/ask", json={"question": ex.question, "db_id": "shop", "model": "fake",
                                      "example_id": "shop:1"}).json()
    assert body["stop"] == "submitted" and body["correct"] is True and body["result"]["rows"]
    assert api.post("/api/ask", json={"question": "q", "db_id": "other", "model": "fake"}).status_code == 404
