"""Load text-to-SQL examples in BIRD format.

BIRD layout:  <root>/dev.json  and  <root>/dev_databases/<db_id>/<db_id>.sqlite
Each item:    {question_id, db_id, question, evidence, SQL, difficulty}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Example:
    id: str
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    db_path: Path
    difficulty: str = "unknown"


def load_examples(questions_file: str | Path, db_root: str | Path, limit: int | None = None) -> list[Example]:
    db_root = Path(db_root)
    items = json.loads(Path(questions_file).read_text())
    examples = []
    for i, it in enumerate(items[:limit] if limit else items):
        db_path = db_root / it["db_id"] / f"{it['db_id']}.sqlite"
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")
        examples.append(Example(
            id=str(it.get("question_id", i)),
            db_id=it["db_id"],
            question=it["question"],
            evidence=it.get("evidence", "") or "",
            gold_sql=it.get("SQL") or it["sql"],
            db_path=db_path,
            difficulty=it.get("difficulty", "unknown"),
        ))
    return examples
