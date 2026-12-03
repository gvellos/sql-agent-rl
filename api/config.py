"""Settings of the agent API, from environment variables (the same names work in Kubernetes).

SQL_AGENT_DB_ROOTS  folders separated by ':'; each <root>/<db>/<db>.sqlite is one database
                    (default: BIRD dev and the toy shop database)
SQL_AGENT_MODELS    JSON {"<name>": {"model": "<served name>", "base_url": "...", "think": false}}
                    (default: the trained grpo-v3 adapter and the base Qwen3-4B, both on one
                    vLLM server at OPENAI_BASE_URL, as `scripts/hpc.sh serve` with LORA starts it)
SQL_AGENT_MAX_TURNS agent turns per question (default 10, as in the evaluation)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_ROOTS = [ROOT / "data/bird/dev/dev_databases", ROOT / "data/toy/databases"]
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")


@dataclass(frozen=True)
class ModelConfig:
    name: str                 # what the UI shows and the API accepts
    model: str                # the model name on the OpenAI-compatible server
    base_url: str = DEFAULT_BASE_URL
    think: bool | None = False
    description: str = ""


DEFAULT_MODELS = {
    "grpo-v3": {"model": "grpo-v3", "description": "Qwen3-4B + GRPO (step 110): 46.9% on BIRD dev"},
    "qwen3-4b": {"model": "qwen3-4b", "description": "Qwen3-4B, untrained: 31.4% on BIRD dev"},
}


def load_models() -> dict[str, ModelConfig]:
    raw = json.loads(os.environ["SQL_AGENT_MODELS"]) if os.environ.get("SQL_AGENT_MODELS") else DEFAULT_MODELS
    return {name: ModelConfig(name=name, **cfg) for name, cfg in raw.items()}


def find_databases() -> dict[str, Path]:
    """db_id -> path. Only these files can be opened, so a request can never name an arbitrary path."""
    roots = ([Path(p) for p in os.environ["SQL_AGENT_DB_ROOTS"].split(":") if p]
             if os.environ.get("SQL_AGENT_DB_ROOTS") else DEFAULT_DB_ROOTS)
    dbs: dict[str, Path] = {}
    for root in roots:
        for d in sorted(root.glob("*/")) if root.is_dir() else []:
            f = d / f"{d.name}.sqlite"
            if f.is_file():
                dbs.setdefault(d.name, f)
    return dbs


MAX_TURNS = int(os.environ.get("SQL_AGENT_MAX_TURNS", "10"))
