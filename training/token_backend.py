"""Token-level backend for RL rollouts: the same agent loop as evaluation, but every token is kept.

GRPO needs the exact tokens the model produced, and a mask that says which tokens it produced
(1) and which came from the environment (0: prompt, tool results, nudges). The loss is applied
only where the mask is 1, so the model learns from its own decisions, never to imitate database
output.

The model runs in a vLLM server (OpenAI-compatible API) on the same GPU node. The conversation
is kept as one growing list of token ids (append-only) and sent with /v1/completions, so what
the trainer later scores is exactly what was sampled. The chat format is Qwen3's (hermes tool
calls), the model family this project trains.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from sql_agent.backends.base import ToolCall, Turn
from sql_agent.env import ToolResult

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
NO_THINK_PREFIX = "<think>\n\n</think>\n\n"   # what Qwen3's template adds when thinking is off
MIN_NEW_TOKENS = 64


class ContextFull(Exception):
    """The conversation no longer fits in the model's context: the episode ends (scored as failed)."""


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Hermes-style tool calls: <tool_call>{"name": ..., "arguments": {...}}</tool_call>."""
    calls = []
    for i, raw in enumerate(TOOL_CALL_RE.findall(text)):
        cid = f"call_{i}"
        try:
            obj = json.loads(raw)
            name = str(obj.get("name", ""))
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args or "{}")
            if not isinstance(args, dict):
                calls.append(ToolCall(cid, name, {}, "arguments must be a JSON object"))
                continue
            calls.append(ToolCall(cid, name, args))
        except (json.JSONDecodeError, AttributeError) as e:
            calls.append(ToolCall(cid, "", {}, f"invalid tool call JSON: {e}"))
    return calls


def visible_text(text: str) -> str:
    """The reply without its reasoning and tool-call blocks (what eval traces show as text)."""
    return TOOL_CALL_RE.sub("", THINK_RE.sub("", text)).replace("<|im_end|>", "").strip()


def tool_results_text(results: list[tuple[ToolCall, ToolResult]], think: bool) -> str:
    """Qwen3 chat format for tool results, closing the assistant turn and opening the next."""
    body = "\n".join(f"<tool_response>\n{res.content}\n</tool_response>" for _, res in results)
    return f"\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n" + ("" if think else NO_THINK_PREFIX)


def user_text(text: str, think: bool) -> str:
    return f"\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n" + ("" if think else NO_THINK_PREFIX)


class VLLMClient:
    """The few vLLM server endpoints a rollout needs."""

    def __init__(self, base_url: str, timeout_s: float = 600.0):
        self.http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)
        self._cache: dict[str, list[int]] = {}

    def tokenize_chat(self, model: str, messages: list[dict], tools: list[dict], think: bool) -> list[int]:
        r = self.http.post("/tokenize", json={
            "model": model, "messages": messages, "tools": tools, "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": think}})
        r.raise_for_status()
        return r.json()["tokens"]

    def tokenize(self, model: str, text: str) -> list[int]:
        if text in self._cache:  # short format strings (nudges, <|im_end|>) repeat constantly
            return self._cache[text]
        r = self.http.post("/tokenize", json={"model": model, "prompt": text, "add_special_tokens": False})
        r.raise_for_status()
        toks = r.json()["tokens"]
        if len(text) <= 200:
            self._cache[text] = toks
        return toks

    def complete(self, model: str, prompt_ids: list[int], max_tokens: int, temperature: float,
                 seed: int | None = None) -> dict[str, Any]:
        body = {"model": model, "prompt": prompt_ids, "max_tokens": max_tokens,
                "temperature": temperature, "top_p": 1.0, "return_token_ids": True,
                "skip_special_tokens": False}
        if seed is not None:
            body["seed"] = seed
        r = self.http.post("/v1/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]

    def load_adapter(self, name: str, path: str) -> None:
        r = self.http.post("/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
        r.raise_for_status()

    def unload_adapter(self, name: str) -> None:
        self.http.post("/v1/unload_lora_adapter", json={"lora_name": name})


class TokenSession:
    def __init__(self, backend: TokenBackend, system: str, user: str, tools: list[dict[str, Any]]):
        self.b = backend
        oa_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                      "parameters": t["parameters"]}} for t in tools]
        self.ids: list[int] = self.b.client.tokenize_chat(
            self.b.tokenizer_model, [{"role": "system", "content": system}, {"role": "user", "content": user}],
            oa_tools, self.b.think)
        self.mask: list[int] = [0] * len(self.ids)
        self.prompt_len = len(self.ids)
        self.im_end = self.b.client.tokenize(self.b.tokenizer_model, "<|im_end|>")

    def _append(self, ids: list[int], trainable: bool) -> None:
        self.ids += ids
        self.mask += [int(trainable)] * len(ids)

    def step(self) -> Turn:
        room = self.b.max_len - len(self.ids)
        if room < MIN_NEW_TOKENS:
            raise ContextFull(f"context full ({len(self.ids)} tokens)")
        choice = self.b.client.complete(self.b.model, self.ids, min(self.b.max_tokens, room),
                                        self.b.temperature)
        out = list(choice.get("token_ids") or [])
        self._append(out, trainable=True)
        if out[-len(self.im_end):] != self.im_end:   # cut off by max_tokens: close the turn
            self._append(self.im_end, trainable=False)
        text = choice.get("text", "")
        return Turn(text=visible_text(text), tool_calls=parse_tool_calls(text),
                    input_tokens=len(self.ids) - len(out), output_tokens=len(out), model=self.b.model)

    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        text = tool_results_text(results, self.b.think)
        self._append(self.b.client.tokenize(self.b.tokenizer_model, text), trainable=False)

    def add_user_text(self, text: str) -> None:
        self._append(self.b.client.tokenize(self.b.tokenizer_model, user_text(text, self.b.think)),
                     trainable=False)


class TokenBackend:
    """One backend per episode: after run_episode, `.session` holds that episode's tokens and mask."""

    def __init__(self, client: VLLMClient, model: str, tokenizer_model: str, think: bool = False,
                 temperature: float = 1.0, max_tokens: int = 1024, max_len: int = 8192):
        self.client, self.model, self.tokenizer_model = client, model, tokenizer_model
        self.think, self.temperature = think, temperature
        self.max_tokens, self.max_len = max_tokens, max_len
        self.name = f"vllm-tokens:{model}"
        self.session: TokenSession | None = None

    def new_session(self, system: str, user: str, tools: list[dict[str, Any]]) -> TokenSession:
        self.session = TokenSession(self, system, user, tools)
        return self.session
