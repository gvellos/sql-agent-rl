"""The agent loop: model <-> tools until it submits an answer or runs out of turns.

The loop is provider-agnostic; it produces an Episode (full trace + outcome) that is used
for evaluation now and as an RL rollout later.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .backends.base import Backend, ToolCall
from .env import TOOLS, SQLEnv, ToolResult

SYSTEM_PROMPT = """You are an expert data analyst who answers questions by writing SQLite queries.

You have tools to inspect the database and run read-only queries. Work step by step:
1. Look at the relevant tables and columns.
2. Write and test your query with run_sql; check the result makes sense.
3. Call submit_answer with the final query.

The submitted query should return exactly the columns the question asks for, nothing extra."""

NUDGE = "Please continue using the tools. When you are confident, call submit_answer with your final SQL query."


def build_user_prompt(question: str, evidence: str = "") -> str:
    prompt = f"Question: {question}"
    if evidence:
        prompt += f"\nHint: {evidence}"
    return prompt


@dataclass
class Episode:
    question: str
    submitted_sql: str | None = None
    last_ok_sql: str | None = None  # last query that ran fine, submitted or not
    stop: str = ""                  # submitted | max_turns | refused | no_tool_calls | error
    turns: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRELOAD_MAX_TABLES = 30   # larger schemas would crowd the context; the model looks them up itself


def run_episode(backend: Backend, env: SQLEnv, question: str, evidence: str = "",
                max_turns: int = 10, max_nudges: int = 2,
                on_event: Callable[[dict[str, Any]], None] | None = None, preload: bool = False) -> Episode:
    """on_event: called with each trace entry as it happens (the API streams them to the UI).
    preload: start as if the model had already listed and described every table, which costs no turns
    (OpenAI-compatible backends; skipped for databases with more than PRELOAD_MAX_TABLES tables)."""
    ep = Episode(question=question)

    def log(entry: dict[str, Any]) -> None:
        ep.trace.append(entry)
        if on_event is not None:
            on_event(entry)

    session = backend.new_session(SYSTEM_PROMPT, build_user_prompt(question, evidence), TOOLS)
    nudges = 0
    tables = env.executor.tables() if preload and hasattr(session, "add_past_calls") else []
    if 0 < len(tables) <= PRELOAD_MAX_TABLES:
        for calls in ([ToolCall("pre_0", "list_tables", {})],
                      [ToolCall(f"pre_{i}", "describe_table", {"table": t}) for i, t in enumerate(tables, 1)]):
            results = [(c, env.call(c.name, c.args)) for c in calls]
            session.add_past_calls(results)
            for c, r in results:
                log({"role": "tool", "name": c.name, "content": r.content, "is_error": r.is_error, "preloaded": True})
        env.tool_calls = 0

    try:
        while ep.turns < max_turns:
            turn = session.step()
            ep.turns += 1
            ep.input_tokens += turn.input_tokens
            ep.output_tokens += turn.output_tokens
            ep.model = turn.model or ep.model
            log({"role": "assistant", "text": turn.text,
                 "tool_calls": [{"name": c.name, "args": c.args} for c in turn.tool_calls]})

            if turn.refused:
                ep.stop = "refused"
                break

            if not turn.tool_calls:
                if nudges >= max_nudges:
                    ep.stop = "no_tool_calls"
                    break
                nudges += 1
                session.add_user_text(NUDGE)
                log({"role": "user", "text": NUDGE})
                continue

            results: list[tuple[Any, ToolResult]] = []
            done = False
            for call in turn.tool_calls:
                if call.parse_error:
                    res = ToolResult(f"Error: {call.parse_error}", is_error=True)
                elif done:
                    res = ToolResult("Ignored: an answer was already submitted.", is_error=True)
                else:
                    res = env.call(call.name, call.args)
                    done = done or res.done
                results.append((call, res))
                log({"role": "tool", "name": call.name, "content": res.content, "is_error": res.is_error})
            session.add_tool_results(results)

            if done:
                ep.stop = "submitted"
                break
        else:
            ep.stop = "max_turns"
    except Exception as e:  # noqa: BLE001 - one failed episode must not stop an eval run
        ep.stop = "error"
        log({"role": "error", "text": f"{type(e).__name__}: {e}"})

    ep.submitted_sql = env.submitted_sql
    ep.last_ok_sql = env.submitted_sql or env.last_ok_sql
    ep.tool_calls = env.tool_calls
    return ep
