from .base import Backend, Session, ToolCall, Turn

__all__ = ["Backend", "Session", "ToolCall", "Turn", "make_backend"]


def make_backend(kind: str, model: str, **kwargs) -> Backend:
    """kind: 'openai' (vLLM / Ollama / any OpenAI-compatible server) or 'claude'."""
    if kind == "openai":
        from .openai_compat import OpenAICompatBackend
        return OpenAICompatBackend(model, **kwargs)
    if kind == "claude":
        from .claude import ClaudeBackend
        return ClaudeBackend(model, **kwargs)
    raise ValueError(f"Unknown backend '{kind}'")
