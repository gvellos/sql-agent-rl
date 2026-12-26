"""Backend for open models served behind an OpenAI-compatible API (vLLM, Ollama, llama.cpp).

This is how the small models — base and RL-trained — are run, both locally and on Kubernetes.
"""

from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from ..env import ToolResult
from .base import ToolCall, Turn

DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")  # Ollama default


class OpenAICompatSession:
    def __init__(self, client: OpenAI, model: str, system: str, user: str,
                 tools: list[dict[str, Any]], temperature: float, max_tokens: int,
                 extra_body: dict[str, Any] | None = None):
        self.client, self.model, self.extra_body = client, model, extra_body
        self.temperature, self.max_tokens = temperature, max_tokens
        self.tools = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["parameters"]}}
            for t in tools
        ]
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def step(self) -> Turn:
        resp = self.client.chat.completions.create(
            model=self.model, messages=self.messages, tools=self.tools,
            temperature=self.temperature, max_tokens=self.max_tokens, extra_body=self.extra_body,
        )
        msg = resp.choices[0].message
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                err = None if isinstance(args, dict) else "arguments must be a JSON object"
                args = args if isinstance(args, dict) else {}
            except json.JSONDecodeError as e:
                args, err = {}, f"invalid JSON arguments: {e}"
            calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args, parse_error=err))

        assistant: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        self.messages.append(assistant)

        usage = resp.usage
        return Turn(text=msg.content or "", tool_calls=calls,
                    input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    model=resp.model or self.model)

    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        for call, res in results:
            self.messages.append({"role": "tool", "tool_call_id": call.id, "content": res.content})

    def add_past_calls(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        """Tool calls the model did not make itself, shown to it as its own (run_episode's preload)."""
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
            for c, _ in results]})
        self.add_tool_results(results)

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class OpenAICompatBackend:
    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 2048, think: bool | None = None):
        """think=False turns off Qwen3-style reasoning (chat template flag; vLLM only)."""
        self.name = f"openai-compat:{model}" + ("" if think is None else f"(think={think})")
        self.extra_body = None if think is None else {"chat_template_kwargs": {"enable_thinking": think}}
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "not-needed"))

    def new_session(self, system: str, user: str, tools: list[dict[str, Any]]) -> OpenAICompatSession:
        return OpenAICompatSession(self.client, self.model, system, user, tools,
                                   self.temperature, self.max_tokens, self.extra_body)
