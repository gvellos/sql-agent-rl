"""Backend for Claude via the official Anthropic SDK: the frontier-model baseline.

Uses a manual tool loop (driven by sql_agent.agent) so Claude runs in exactly the same
environment, tools and turn limit as the small models it is compared against.
"""

from __future__ import annotations

from typing import Any

import anthropic

from ..env import ToolResult
from .base import ToolCall, Turn

DEFAULT_MODEL = "claude-opus-5-5"


class ClaudeSession:
    def __init__(self, client: anthropic.Anthropic, model: str, system: str, user: str,
                 tools: list[dict[str, Any]], effort: str):
        self.client, self.model, self.system, self.effort = client, model, system, effort
        self.tools = [
            {"name": t["name"], "description": t["description"],
             "input_schema": t["parameters"], "strict": True}
            for t in tools
        ]
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": user}]

    def step(self) -> Turn:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
            output_config={"effort": self.effort},
            # On a safety-classifier decline, the API retries on a suitable fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        # Append the full content (incl. thinking blocks) unchanged: history stays append-only.
        self.messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "refusal":
            return Turn(refused=True, model=resp.model,
                        input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)

        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, args=dict(b.input))
                 for b in resp.content if b.type == "tool_use"]
        return Turn(text=text, tool_calls=calls, model=resp.model,
                    input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)

    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        # All results for one turn go back in a single user message.
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": res.content, "is_error": res.is_error}
            for call, res in results
        ]})

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class ClaudeBackend:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium"):
        self.name = f"claude:{model}"
        self.model, self.effort = model, effort
        self.client = anthropic.Anthropic()

    def new_session(self, system: str, user: str, tools: list[dict[str, Any]]) -> ClaudeSession:
        return ClaudeSession(self.client, self.model, system, user, tools, self.effort)
