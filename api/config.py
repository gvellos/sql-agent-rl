"""Settings of the agent API, from environment variables (the same names work in Kubernetes).

SQL_AGENT_SANDBOX_URL  run all SQL in the sandbox service (sandbox/app.py) at this URL
SQL_AGENT_DB_ROOTS  otherwise: folders separated by ':'; each <root>/<db>/<db>.sqlite is one
                    database, opened directly (default: BIRD dev, the public real-world test
                    databases if built with scripts/make_realworld.py, and the toy shop database)
SQL_AGENT_WORKSPACE where the user's own databases are kept (default data/workspace); only without
                    a sandbox URL, i.e. when the app runs for one person on their own machine
SQL_AGENT_ALLOWED_HOSTS  with a workspace: host names the app answers to (default: this machine)
SQL_AGENT_MODELS    JSON {"<name>": {"model": "<served name>", "base_url": "...", "think": false}}
                    (default: Qwen3.5-4B with thinking off on the vLLM server at OPENAI_BASE_URL,
                    as `scripts/hpc.sh serve-app` starts it; our trained grpo-v3 needs its own
                    server, see docs/guide.md)
SQL_AGENT_EXAMPLES  question files (BIRD format) separated by ':'; a few of their questions are
                    offered in the UI, and the answer is checked against their reference SQL
                    (default: BIRD dev, the real-world test and the toy questions)
SQL_AGENT_MAX_TURNS agent turns per question (default 10, as in the evaluation)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from sql_agent.executor import Databases, SandboxDatabases, find_databases
from sql_agent.workspace import WorkspaceDatabases

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_ROOTS = [ROOT / "data/bird/dev/dev_databases", ROOT / "data/realworld/databases", ROOT / "data/toy/databases"]
DEFAULT_WORKSPACE = ROOT / "data/workspace"
ALLOWED_HOSTS = os.environ.get("SQL_AGENT_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")


@dataclass(frozen=True)
class ModelConfig:
    name: str                 # what the UI shows and the API accepts
    model: str                # the model name on the OpenAI-compatible server
    base_url: str = DEFAULT_BASE_URL
    think: bool | None = False
    description: str = ""
    temperature: float = 0.0


# Qwen3.5-4B, untrained, matched or beat our GRPO-trained Qwen3-4B (docs/guide.md, "Which model the app uses").
DEFAULT_MODELS = {
    "qwen3.5-4b": {"model": "qwen3.5-4b", "description": "Qwen3.5-4B (open, Apache 2.0), thinking off"},
}


def load_models() -> dict[str, ModelConfig]:
    raw = json.loads(os.environ["SQL_AGENT_MODELS"]) if os.environ.get("SQL_AGENT_MODELS") else DEFAULT_MODELS
    return {name: ModelConfig(name=name, **cfg) for name, cfg in raw.items()}


def load_databases() -> Databases:
    """The sandbox service if SQL_AGENT_SANDBOX_URL is set (Kubernetes: the API has no database
    files), else the SQLite files under SQL_AGENT_DB_ROOTS plus the user's own (on their machine)."""
    if os.environ.get("SQL_AGENT_SANDBOX_URL"):
        return SandboxDatabases(os.environ["SQL_AGENT_SANDBOX_URL"])
    roots = ([Path(p) for p in os.environ["SQL_AGENT_DB_ROOTS"].split(":") if p]
             if os.environ.get("SQL_AGENT_DB_ROOTS") else DEFAULT_DB_ROOTS)
    return WorkspaceDatabases(Path(os.environ.get("SQL_AGENT_WORKSPACE") or DEFAULT_WORKSPACE), find_databases(roots))


DEFAULT_EXAMPLE_FILES = [ROOT / "data/bird/dev/dev.json", ROOT / "data/realworld/questions.json",
                         ROOT / "data/toy/questions.json"]
EXAMPLES_PER_DB = 8


@dataclass(frozen=True)
class Example:
    id: str
    db_id: str
    question: str
    evidence: str
    difficulty: str
    sql: str


def load_examples() -> dict[str, list[Example]]:
    """db_id -> a few example questions, spread over the difficulty levels."""
    files = ([Path(p) for p in os.environ["SQL_AGENT_EXAMPLES"].split(":") if p]
             if os.environ.get("SQL_AGENT_EXAMPLES") else DEFAULT_EXAMPLE_FILES)
    by_db: dict[str, dict[str, list[Example]]] = {}
    for f in files:
        if not f.is_file():
            continue
        for i, it in enumerate(json.loads(f.read_text())):
            ex = Example(id=f"{it['db_id']}:{it.get('question_id', i)}", db_id=it["db_id"],
                         question=it["question"], evidence=it.get("evidence", "") or "",
                         difficulty=it.get("difficulty", "unknown"), sql=it.get("SQL") or it["sql"])
            by_db.setdefault(ex.db_id, {}).setdefault(ex.difficulty, []).append(ex)
    out: dict[str, list[Example]] = {}
    rank = {"simple": 0, "moderate": 1, "challenging": 2}
    for db_id, levels in by_db.items():
        order = sorted(levels, key=lambda lv: rank.get(lv, 3))
        picked: list[Example] = []
        while len(picked) < EXAMPLES_PER_DB and any(levels.values()):
            for level in order:   # round-robin over the difficulty levels
                if levels[level] and len(picked) < EXAMPLES_PER_DB:
                    picked.append(levels[level].pop(0))
        out[db_id] = picked
    return out


MAX_TURNS = int(os.environ.get("SQL_AGENT_MAX_TURNS", "10"))
