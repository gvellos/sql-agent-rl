"""The evaluation's options: preloaded schema, column descriptions, voting, typed-in answers."""

import json
from types import SimpleNamespace

from eval.run_eval import evaluate_one, summarise
from sql_agent.agent import run_episode
from sql_agent.backends.base import Turn
from sql_agent.backends.openai_compat import OpenAICompatSession
from sql_agent.data import Example, load_descriptions
from sql_agent.env import TOOLS, SQLEnv
from tests.test_agent import ScriptedBackend, call

GOLD = "SELECT COUNT(*) FROM customers"


def submit(sql):
    return [Turn(tool_calls=[call("submit_answer", query=sql)])]


def test_preload_shows_every_table_and_costs_no_turns(toy_db):
    sent = []

    def create(messages, **_):
        sent.append(json.loads(json.dumps(messages)))
        tc = SimpleNamespace(id="1", function=SimpleNamespace(name="submit_answer", arguments=json.dumps({"query": GOLD})))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))],
                               usage=None, model="m")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    backend = SimpleNamespace(new_session=lambda s, u, t: OpenAICompatSession(client, "m", s, u, t, 0.0, 100))
    env = SQLEnv(toy_db)
    ep = run_episode(backend, env, "How many?", preload=True)
    assert (ep.stop, ep.turns, ep.tool_calls) == ("submitted", 1, 1)
    roles = [m["role"] for m in sent[0]]
    tables = env.executor.tables()
    assert roles == ["system", "user", "assistant", "tool", "assistant"] + ["tool"] * len(tables)
    ids = [c["id"] for m in sent[0] if m["role"] == "assistant" for c in m["tool_calls"]]
    assert ids == [m["tool_call_id"] for m in sent[0] if m["role"] == "tool"] and len(set(ids)) == len(ids)
    assert all(any(f"Table {t}:" in m["content"] for m in sent[0]) for t in tables) and len(TOOLS) == 4


def test_descriptions_appear_in_describe_table(toy_db, tmp_path):
    (tmp_path / "database_description").mkdir()
    (tmp_path / "database_description/Customers.csv").write_bytes(
        "original_column_name,column_name,column_description,data_format,value_description\n"
        "Country ,,where they live,text,\"full\nname\"\nname,,name,text,\n".encode("utf-8-sig"))
    d = load_descriptions(tmp_path / "x.sqlite")
    assert d == {"customers": {"country": "where they live; full name"}}   # "name: name" says nothing
    plain, described = (SQLEnv(toy_db, descriptions=x).call("describe_table", {"table": "customers"}).content for x in ({}, d))
    assert described.replace(" -- where they live; full name", "") == plain != described


def test_attempts_are_scored_by_the_vote(toy_db):
    class Sequence:
        def __init__(self, *sqls):
            self.sqls = list(sqls)

        def new_session(self, *a):
            return ScriptedBackend(submit(self.sqls.pop(0))).new_session(*a)

    ex = Example("1", "shop", "How many customers?", "", GOLD, toy_db, "simple")
    r = evaluate_one(Sequence("SELECT COUNT(*) FROM orders"), ex, 10,
                     retry=Sequence(GOLD, "SELECT COUNT(id) FROM customers"), attempts=3)
    assert r["correct"] and (r["agree"], r["attempts"], len(r["all_sql"])) == (2, 3, 3)
    n = SQLEnv(toy_db).executor.query(GOLD).rows[0][0]
    typed = evaluate_one(Sequence(f"SELECT {n}"), ex, 10)
    assert typed["correct"] and typed["typed_in"] and "agree" not in typed
    s = summarise([r, typed])
    assert (s["typed_in_answers"], s["typed_in_correct"]) == (1, 1)
    assert s["by_agreement"] == {"2": {"share": 0.5, "accuracy": 1.0}}


def test_preload_is_skipped_where_it_cannot_work(toy_db, monkeypatch):
    from sql_agent import agent
    ep = run_episode(ScriptedBackend(submit(GOLD)), SQLEnv(toy_db), "How many?", preload=True)   # no add_past_calls
    assert ep.stop == "submitted" and not any(e.get("preloaded") for e in ep.trace)
    monkeypatch.setattr(agent, "PRELOAD_MAX_TABLES", 1)
    session = ScriptedBackend(submit(GOLD)).session
    session.add_past_calls = lambda results: (_ for _ in ()).throw(AssertionError("schema too large to preload"))
    assert run_episode(SimpleNamespace(new_session=lambda *a: session), SQLEnv(toy_db), "How many?", preload=True).stop == "submitted"
