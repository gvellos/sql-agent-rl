"""The user's own data and voting, through the API, with a scripted model."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api.app import create_app
from api.config import ModelConfig
from sql_agent.agent import Episode
from sql_agent.backends.base import Turn
from sql_agent.env import CONSTANT_ANSWER, SQLEnv
from sql_agent.executor import LocalExecutor
from sql_agent.vote import vote
from sql_agent.workspace import WorkspaceDatabases
from tests.test_agent import ScriptedBackend, call

CSV = "name;amount;day\nAda;10,5;31-01-2025\nBob;2,5;01-02-2025\n"


def submit(sql):
    return [Turn(tool_calls=[call("submit_answer", query=sql)])]


class Scripts:
    """make_backend: each new session plays the next script; records prompts and temperatures."""

    def __init__(self, *scripts):
        self.scripts, self.prompts, self.temperatures = list(scripts), [], []

    def __call__(self, cfg):
        outer = self

        class Backend:
            def new_session(self, system, user, tools):
                outer.prompts.append(user)
                outer.temperatures.append(cfg.temperature)
                return ScriptedBackend(outer.scripts.pop(0)).new_session(system, user, tools)
        return Backend()


def app(tmp_path, toy_db, scripts=None, **kw):
    ws = WorkspaceDatabases(tmp_path / "ws", {"shop": toy_db})
    return TestClient(create_app(models={"fake": ModelConfig(name="fake", model="fake")}, databases=ws, examples={},
                                 make_backend=scripts or Scripts(), allowed_hosts=["testserver"]), **kw)


def ask(c, **kw):
    return c.post("/api/ask", json={"question": "Total?", "db_id": "sales", "model": "fake", **kw}).json()


def test_add_a_file_and_ask_about_it(tmp_path, toy_db):
    scripts = Scripts(submit("SELECT SUM(amount) FROM my_sales"))
    c = app(tmp_path, toy_db, scripts)
    r = c.put("/api/databases/sales/files/my sales.csv", content=CSV)
    assert r.status_code == 200 and "2 rows, 3 columns" in r.json()["notes"][0]
    assert {d["id"]: d["own"] for d in c.get("/api/databases").json()} == {"sales": True, "shop": False}
    c.put("/api/databases/sales/notes", json={"text": "amount is in DKK"})
    assert c.get("/api/databases/sales/schema").json()["notes"] == "amount is in DKK"
    assert ask(c, evidence="all days")["result"]["rows"] == [[13.0]]
    assert scripts.prompts == ["Question: Total?\nHint: amount is in DKK\nall days"]

    c.put("/api/databases/sales/files/staff.csv", content="name\nAda\n")       # a second table
    assert [t["name"] for t in c.get("/api/databases/sales/schema").json()["tables"]] == ["my_sales", "staff"]
    assert c.get("/api/databases/sales/schema").json()["notes"] == "amount is in DKK"
    assert c.delete("/api/databases/sales").status_code == 200
    assert [d["id"] for d in c.get("/api/databases").json()] == ["shop"]


def test_saved_queries_go_with_similar_questions(tmp_path, toy_db):
    scripts = Scripts(submit("SELECT SUM(amount) FROM my_sales"), submit("SELECT COUNT(*) FROM my_sales"))
    c = app(tmp_path, toy_db, scripts)
    c.put("/api/databases/sales/files/my sales.csv", content=CSV)
    url = "/api/databases/sales/saved-queries"
    r = c.put(url, json={"question": "Total amount in January?", "sql": "SELECT nope FROM my_sales"})
    assert r.status_code == 400 and "doesn't run" in r.json()["detail"]
    sql = "SELECT SUM(amount) FROM my_sales WHERE day LIKE '%-01-%'"
    assert c.put(url, json={"question": "Total amount in January?", "sql": sql}).status_code == 200
    c.put(url, json={"question": "Who is Bob?", "sql": "SELECT * FROM my_sales WHERE name = 'Bob'"})
    saved = c.put(url, json={"question": "total amount in january", "sql": sql + " "}).json()   # same question
    assert [x["question"] for x in saved] == ["total amount in january", "Who is Bob?"]   # newest first

    a = ask(c, question="Total amount?")
    assert a["saved_examples"] == ["total amount in january"]
    assert scripts.prompts[0] == ("Question: Total amount?\nHint: Queries the user checked as correct, for similar "
                                  f"questions (adapt them to this question):\n\nQuestion: total amount in january\nSQL: {sql}")
    assert ask(c, question="How many rows?")["saved_examples"] == []     # shares no word with a saved one
    assert scripts.prompts[1] == "Question: How many rows?"

    assert c.delete(f"{url}/{saved[1]['id']}").json() == saved[:1]
    assert c.delete(f"{url}/{saved[1]['id']}").status_code == 404
    assert c.get("/api/databases/shop/saved-queries").status_code == 404   # built-in: nowhere to keep them


def test_a_failed_import_keeps_the_old_data(tmp_path, toy_db):
    c = app(tmp_path, toy_db)
    c.put("/api/databases/sales/files/t.csv", content=CSV)
    r = c.put("/api/databases/sales/files/t.csv", content="a,b\n1,2,3\n")
    assert r.status_code == 400 and "row 2" in r.json()["detail"]
    assert len(c.get("/api/databases/sales/schema").json()["tables"][0]["columns"]) == 3
    assert [p.name for p in (tmp_path / "ws").iterdir()] == ["sales"]   # nothing left behind


@pytest.mark.parametrize("db_id", ["shop", "..", "A b", "%2e%2e%2fetc", "x" * 80])
def test_names_that_are_not_allowed(tmp_path, toy_db, db_id):
    c = app(tmp_path, toy_db)
    assert c.put(f"/api/databases/{db_id}/files/t.csv", content=CSV).status_code in (400, 404, 405)
    assert c.delete(f"/api/databases/{db_id}").status_code in (404, 405)
    assert not (tmp_path / "ws").exists() and toy_db.exists()


def test_other_websites_cannot_reach_the_app(tmp_path, toy_db):
    c = app(tmp_path, toy_db)
    assert c.get("/api/databases", headers={"Host": "evil.example"}).status_code == 400   # DNS rebinding
    r = c.options("/api/databases/sales/files/t.csv", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "PUT"})
    assert "access-control-allow-origin" not in r.headers


def test_no_workspace_behind_a_sandbox(toy_db):
    c = TestClient(create_app(models={}, databases={"shop": toy_db}, examples={}))
    assert c.get("/api/health").json()["workspace"] is False
    assert c.put("/api/databases/x/files/t.csv", content=CSV).status_code == 404
    assert c.delete("/api/databases/shop").status_code == 404


def test_attempts_vote_on_results_not_on_sql(tmp_path, toy_db):
    scripts = Scripts(submit("SELECT COUNT(*) FROM orders"), submit("SELECT COUNT(*) FROM customers"),
                      submit("SELECT COUNT(id) AS n FROM customers"))
    body = ask(app(tmp_path, toy_db, scripts), db_id="shop", attempts=3)
    assert (body["agree"], body["attempts"], body["chosen"]) == (2, 3, 2)
    assert body["submitted_sql"] == "SELECT COUNT(*) FROM customers"
    assert scripts.temperatures == [0.0, 0.7, 0.7]   # the first attempt is the model's best guess


def test_vote_ties_and_missing_answers(toy_db):
    def ep(sql):
        return Episode(question="q", submitted_sql=sql)
    ex = LocalExecutor(toy_db)
    a, b = "SELECT 1 FROM customers", "SELECT 2 FROM customers"
    v = vote(ex, [ep(None), ep(a), ep(b)])
    assert (v.chosen, v.agree) == (1, 1)
    v = vote(ex, [ep(None), ep("SELECT nope FROM customers")])
    assert (v.chosen, v.agree) == (0, 0)


def test_typed_in_answer_is_sent_back_once(toy_db):
    env = SQLEnv(toy_db, reject_constants=True)
    first = env.call("submit_answer", {"query": "SELECT 5.0 / 12 -- from customers"})
    assert first.content == CONSTANT_ANSWER and not first.done
    assert env.call("submit_answer", {"query": "SELECT 5.0 / 12"}).done   # no endless loop
    assert SQLEnv(toy_db).call("submit_answer", {"query": "SELECT 5.0 / 12"}).done   # as evaluated


def test_the_user_can_correct_the_sql(tmp_path, toy_db):
    c = app(tmp_path, toy_db)
    def q(sql, db="shop"):
        return c.post(f"/api/databases/{db}/query", json={"sql": sql})
    body = q("SELECT COUNT(*), x'00ff' FROM customers").json()
    assert body["row_count"] == 1 and isinstance(body["rows"][0][1], str) and not body["truncated"]
    assert "SELECT / WITH" in q("DELETE FROM customers").json()["error"]
    assert "read-only" in q("WITH x AS (SELECT 1) INSERT INTO customers SELECT * FROM x").json()["error"]
    assert q("SELECT 1", "nope").status_code == 404


def test_suggested_notes_include_what_the_import_found(tmp_path, toy_db):
    c = app(tmp_path, toy_db)
    table = "Sales by region, 2025\nregion;amount\n" + "".join(f"Region {r};{100 + r}\n" for r in range(3)) \
        + "".join(f"Town {t};{t}\n" for t in range(20)) + "Total;999\n"
    c.put("/api/databases/sales/files/sales.csv", content=table)
    text = c.get("/api/databases/sales/suggested-notes").json()["text"]
    assert text.splitlines()[0] == "sales: skipped 1 line above the header: 'Sales by region, 2025'."
    assert "sales.region: 'Total' holds the total of the other rows" in text
    assert "the 3 values starting with 'Region'" in text
    # the same table again from a file without a title: the old finding goes
    c.put("/api/databases/sales/files/sales.csv", content="region;amount\nA;1\nB;2\n")
    assert "skipped" not in c.get("/api/databases/sales/suggested-notes").json()["text"]
    assert c.get("/api/databases/shop/suggested-notes").status_code == 200


def test_excel_upload_through_the_app(tmp_path, toy_db):
    openpyxl = pytest.importorskip("openpyxl")
    import io
    book = openpyxl.Workbook()
    book.active.append(["name", "amount"])
    book.active.append(["Ada", 3])
    data = io.BytesIO()
    book.save(data)
    c = app(tmp_path, toy_db)
    r = c.put("/api/databases/budget/files/budget.xlsx", content=data.getvalue())
    assert r.status_code == 200, r.text
    assert "1 rows, 2 columns" in r.json()["notes"][0]
