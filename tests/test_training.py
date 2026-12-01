"""Training pieces that need no GPU: tool-call parsing, token masks, GRPO advantages."""

import json

from sql_agent.agent import run_episode
from sql_agent.backends.base import ToolCall
from sql_agent.env import SQLEnv, ToolResult
from training.rollout import group_advantages
from training.token_backend import (
    NO_THINK_PREFIX,
    TokenBackend,
    parse_tool_calls,
    tool_results_text,
    visible_text,
)

IM_END = 999


def tool_call(name, **args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


class FakeClient:
    """Stands in for the vLLM server: scripted completions, a toy tokenizer (one id per character)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def tokenize_chat(self, model, messages, tools, think):
        assert {t["function"]["name"] for t in tools} >= {"run_sql", "submit_answer"}
        return [1, 2, 3]

    def tokenize(self, model, text):
        return [IM_END] if text == "<|im_end|>" else [ord(c) for c in text]

    def complete(self, model, prompt_ids, max_tokens, temperature, seed=None):
        self.prompts.append(list(prompt_ids))
        text = self.replies.pop(0)
        return {"text": text + "<|im_end|>", "token_ids": [ord(c) % 500 for c in text] + [IM_END]}


def test_parse_tool_calls():
    text = "<think>plan</think>Let me look." + tool_call("list_tables") + tool_call("run_sql", query="SELECT 1")
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["list_tables", "run_sql"]
    assert calls[1].args == {"query": "SELECT 1"} and calls[1].parse_error is None
    assert visible_text(text + "<|im_end|>") == "Let me look."


def test_parse_tool_call_errors():
    calls = parse_tool_calls("<tool_call>{not json}</tool_call>")
    assert len(calls) == 1 and calls[0].parse_error
    calls = parse_tool_calls('<tool_call>{"name": "run_sql", "arguments": "[1]"}</tool_call>')
    assert calls[0].parse_error == "arguments must be a JSON object"


def test_tool_results_format_matches_qwen3_template():
    results = [(ToolCall("c0", "list_tables", {}), ToolResult("customers\norders"))]
    text = tool_results_text(results, think=False)
    assert text == ("\n<|im_start|>user\n<tool_response>\ncustomers\norders\n</tool_response><|im_end|>\n"
                    "<|im_start|>assistant\n" + NO_THINK_PREFIX)


def test_group_advantages():
    adv = group_advantages([1.0, 0.0, 0.0, 1.0])
    assert abs(sum(adv)) < 1e-9 and adv[0] > 0 > adv[1]
    assert group_advantages([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]   # no signal: all equal
    assert group_advantages([1.0]) == [0.0]


def test_token_episode_masks_only_model_tokens(toy_db):
    client = FakeClient([tool_call("list_tables"),
                         tool_call("submit_answer", query="SELECT COUNT(*) FROM customers")])
    backend = TokenBackend(client, "step0", "base")
    env = SQLEnv(toy_db)
    ep = run_episode(backend, env, "How many customers are there?")
    env.close()
    s = backend.session
    assert ep.stop == "submitted" and ep.turns == 2
    assert len(s.ids) == len(s.mask)
    assert s.mask[:3] == [0, 0, 0]                    # prompt
    # Exactly the two model replies (incl. their <|im_end|>) are trainable.
    expected = sum(len(r) + 1 for r in [tool_call("list_tables"),
                                        tool_call("submit_answer", query="SELECT COUNT(*) FROM customers")])
    assert sum(s.mask) == expected
    # Append-only: the second request continues exactly the first conversation.
    assert client.prompts[1][:len(client.prompts[0])] == client.prompts[0]
    # The tool result (table names) is in the context, but masked out.
    first_reply_end = 3 + len(tool_call("list_tables")) + 1
    assert s.mask[first_reply_end] == 0 and "customers" in "".join(
        chr(i) for i in s.ids[first_reply_end:] if 0 < i < 0x110000 and i != IM_END)


def test_context_full_ends_episode(toy_db):
    client = FakeClient([tool_call("list_tables")] * 5)
    backend = TokenBackend(client, "step0", "base", max_len=200)
    env = SQLEnv(toy_db)
    ep = run_episode(backend, env, "How many customers are there?")
    env.close()
    assert ep.stop == "error" and ep.trace[-1]["text"].startswith("ContextFull")
