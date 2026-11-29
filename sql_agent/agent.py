"""The agent loop: model <-> tools until it submits an answer or runs out of turns.

The loop is provider-agnostic; it produces an Episode (full trace + outcome) that is used
for evaluation now and as an RL rollout later.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .backends.base import Backend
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


def run_episode(backend: Backend, env: SQLEnv, question: str, evidence: str = "",
                max_turns: int = 10, max_nudges: int = 2) -> Episode:
    ep = Episode(question=question)
    session = backend.new_session(SYSTEM_PROMPT, build_user_prompt(question, evidence), TOOLS)
    nudges = 0

    try:
        while ep.turns < max_turns:
            turn = session.step()
            ep.turns += 1
            ep.input_tokens += turn.input_tokens
            ep.output_tokens += turn.output_tokens
            ep.model = turn.model or ep.model
            ep.trace.append({"role": "assistant", "text": turn.text,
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
                ep.trace.append({"role": "user", "text": NUDGE})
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
                ep.trace.append({"role": "tool", "name": call.name, "content": res.content,
                                 "is_error": res.is_error})
            session.add_tool_results(results)

            if done:
                ep.stop = "submitted"
                break
        else:
            ep.stop = "max_turns"
    except Exception as e:  # noqa: BLE001 - one failed episode must not stop an eval run
        ep.stop = "error"
        ep.trace.append({"role": "error", "text": f"{type(e).__name__}: {e}"})

    ep.submitted_sql = env.submitted_sql
    ep.last_ok_sql = env.submitted_sql or env.last_ok_sql
    ep.tool_calls = env.tool_calls
    return ep
