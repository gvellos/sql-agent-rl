"""Backend interface: one chat session with a model that can call tools.

Each backend keeps the conversation in its own native format (append-only), so the agent
loop never has to translate message histories between providers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..env import ToolResult


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]
    parse_error: str | None = None  # set when the model produced invalid JSON arguments


@dataclass
class Turn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False
    model: str = ""


class Session(Protocol):
    def step(self) -> Turn:
        """Send the current conversation to the model and record its reply."""

    def add_tool_results(self, results: list[tuple[ToolCall, ToolResult]]) -> None:
        """Append the results of the tool calls from the last turn."""

    def add_user_text(self, text: str) -> None:
        """Append a plain user message (e.g. a nudge to use the tools)."""


class Backend(Protocol):
    name: str

    def new_session(self, system: str, user: str, tools: list[dict[str, Any]]) -> Session: ...
