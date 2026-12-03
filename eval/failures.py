"""Why answers are wrong: sort every question of an eval run into one outcome.

    python -m eval.report breakdown qwen3-4b-nothink grpo-v3-step110   # side by side, % of questions

Wrong answers are classified by running the submitted and the reference query again:
  not submitted        - answered in text / ran out of turns / crashed, no final query
  extra columns        - the right rows, plus columns the question did not ask for
  different columns    - another number of columns (or the right number, but not the asked ones)
  wrong number of rows - the right columns, but rows missing or too many (filter, join, LIMIT)
  wrong values         - the right shape (columns and row count), but different values
  query failed         - the submitted query errors or times out when run again
"""

from __future__ import annotations

import itertools
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from sql_agent.env import SQLError, connect_readonly, execute

TIMEOUT_S = 30.0
MAX_COLUMN_MATCHES = 2000   # column mappings tried when checking for extra columns

OUTCOMES = [
    ("correct", "correct"),
    ("text", "answered in text, never submitted"),
    ("max_turns", "ran out of turns"),
    ("error", "agent error"),
    ("extra_columns", "right answer plus extra columns"),
    ("columns", "different columns"),
    ("rows", "wrong number of rows (filter / join / LIMIT)"),
    ("values", "right shape, wrong values (logic, misused hint)"),
    ("failed", "submitted query fails or times out"),
]


def norm(v):
    return round(v, 6) if isinstance(v, float) else v


@lru_cache(maxsize=8192)
def result(db_path: str, sql: str) -> tuple[int, frozenset[tuple]] | None:
    """(number of columns, set of rows), or None if the query fails."""
    conn = connect_readonly(db_path)
    try:
        cols, rows = execute(conn, sql, timeout_s=TIMEOUT_S)
    except SQLError:
        return None
    finally:
        conn.close()
    return len(cols), frozenset(tuple(norm(v) for v in r) for r in rows)


def has_gold_inside(pred: frozenset[tuple], n_pred: int, gold: frozenset[tuple], n_gold: int) -> bool:
    """True if some choice of n_gold of the predicted columns gives exactly the gold rows."""
    if not gold:
        return not pred
    columns = list(zip(*pred, strict=True)) if pred else [()] * n_pred
    gold_columns = list(zip(*gold, strict=True))
    # candidate predicted columns for each gold column: the same set of values
    cands = [[i for i, c in enumerate(columns) if set(c) == set(g)] for g in gold_columns]
    if any(not c for c in cands):
        return False
    for pick in itertools.islice(itertools.product(*cands), MAX_COLUMN_MATCHES):
        if frozenset(tuple(r[i] for i in pick) for r in pred) == gold:
            return True
    return False


def classify(r: dict, db_path: Path) -> str | None:
    """Outcome key for one trace record; None if the reference query itself fails (not scorable)."""
    if r.get("gold_error"):
        return None
    if r["correct"]:
        return "correct"
    if r["stop"] != "submitted" or not r.get("submitted_sql"):
        return {"max_turns": "max_turns", "error": "error"}.get(r["stop"], "text")
    gold = result(str(db_path), r["gold_sql"])
    if gold is None:
        return None
    pred = result(str(db_path), r["submitted_sql"])
    if pred is None:
        return "failed"
    (n_pred, pred_rows), (n_gold, gold_rows) = pred, gold
    if n_pred > n_gold and has_gold_inside(pred_rows, n_pred, gold_rows, n_gold):
        return "extra_columns"
    if n_pred != n_gold:
        return "columns"
    if len(pred_rows) != len(gold_rows):
        return "rows"
    return "values"


def breakdown(records: list[dict], db_root: Path, workers: int = 8) -> Counter:
    def one(r: dict) -> str | None:
        return classify(r, db_root / r["db_id"] / f"{r['db_id']}.sqlite")

    with ThreadPoolExecutor(workers) as pool:
        return Counter(k for k in pool.map(one, records) if k is not None)
