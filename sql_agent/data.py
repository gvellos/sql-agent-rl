"""Load text-to-SQL examples in BIRD format.

BIRD layout:  <root>/dev.json  and  <root>/dev_databases/<db_id>/<db_id>.sqlite
Each item:    {question_id, db_id, question, evidence, SQL, difficulty}
"""

from __future__ import annotations

import csv
import io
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


def load_descriptions(db_path: str | Path, max_chars: int = 200) -> dict[str, dict[str, str]]:
    """BIRD's column descriptions (database_description/<table>.csv next to the database):
    {table: {column: "description; values"}}, names in lower case. Empty if there are none."""
    out: dict[str, dict[str, str]] = {}
    for f in sorted((Path(db_path).parent / "database_description").glob("*.csv")):
        raw = f.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
        columns = {}
        for row in csv.DictReader(io.StringIO(text, newline="")):
            name = (row.get("original_column_name") or "").strip()
            parts = [" ".join((row.get(k) or "").split()) for k in ("column_description", "value_description")]
            meaning = "; ".join(p for p in parts if p)
            if name and meaning and meaning.lower() != name.lower():
                columns[name.lower()] = meaning[:max_chars]
        out[f.stem.strip().lower()] = columns
    return out
