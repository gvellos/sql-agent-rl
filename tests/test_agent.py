"""Agent-loop tests with a scripted fake model: no LLM or network needed."""

from sql_agent.agent import run_episode
from sql_agent.backends.base import ToolCall, Turn
from sql_agent.env import SQLEnv
from sql_agent.reward import execution_match


class ScriptedSession:
    def __init__(self, turns):
        self.turns = list(turns)
        self.tool_results = []
        self.user_texts = []

    def step(self):
        return self.turns.pop(0) if self.turns else Turn(text="I give up.")

    def add_tool_results(self, results):
        self.tool_results.append(results)

    def add_user_text(self, text):
        self.user_texts.append(text)


class ScriptedBackend:
    name = "scripted"

    def __init__(self, turns):
        self.session = ScriptedSession(turns)

    def new_session(self, system, user, tools):
        assert "Question:" in user and {t["name"] for t in tools} >= {"run_sql", "submit_answer"}
        return self.session


def call(name, i=0, **args):
    return ToolCall(id=f"c{i}", name=name, args=args)


def test_successful_multi_step_episode(toy_db):
    gold = "SELECT COUNT(*) FROM customers WHERE country = 'Denmark'"
    backend = ScriptedBackend([
        Turn(tool_calls=[call("list_tables")], input_tokens=10, output_tokens=5),
        Turn(tool_calls=[call("run_sql", 1, query="SELECT country FROM customers")]),
        Turn(tool_calls=[call("submit_answer", 2, query=gold)]),
    ])
    ep = run_episode(backend, SQLEnv(toy_db), "How many Danish customers?")
    assert ep.stop == "submitted" and ep.turns == 3 and ep.tool_calls == 3
    assert ep.input_tokens == 10
    assert execution_match(ep.submitted_sql, gold, toy_db)


def test_sql_errors_are_returned_to_model(toy_db):
    backend = ScriptedBackend([
        Turn(tool_calls=[call("run_sql", query="SELECT * FROM customer")]),  # typo -> error
        Turn(tool_calls=[call("submit_answer", 1, query="SELECT COUNT(*) FROM customers")]),
    ])
    ep = run_episode(backend, SQLEnv(toy_db), "q")
    first_result = backend.session.tool_results[0][0][1]
    assert first_result.is_error and "no such table" in first_result.content
    assert ep.stop == "submitted"


def test_nudges_then_gives_up_without_tool_calls(toy_db):
    query = "SELECT COUNT(*) FROM customers"
    backend = ScriptedBackend([Turn(tool_calls=[call("run_sql", query=query)])]
                              + [Turn(text="The answer is 12.")] * 3)
    ep = run_episode(backend, SQLEnv(toy_db), "q", max_nudges=2)
    assert ep.stop == "no_tool_calls" and len(backend.session.user_texts) == 2
    assert ep.submitted_sql is None
    # Early stop must still record what happened in the episode
    assert ep.last_ok_sql == query and ep.tool_calls == 1


def test_max_turns(toy_db):
    backend = ScriptedBackend([Turn(tool_calls=[call("list_tables", i)]) for i in range(5)])
    ep = run_episode(backend, SQLEnv(toy_db), "q", max_turns=3)
    assert ep.stop == "max_turns" and ep.turns == 3


def test_invalid_tool_arguments_are_reported(toy_db):
    bad = ToolCall(id="x", name="run_sql", args={}, parse_error="invalid JSON arguments")
    backend = ScriptedBackend([Turn(tool_calls=[bad]),
                               Turn(tool_calls=[call("submit_answer", query="SELECT 1")])])
    run_episode(backend, SQLEnv(toy_db), "q")
    assert backend.session.tool_results[0][0][1].is_error
