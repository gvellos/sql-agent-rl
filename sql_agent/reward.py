"""Rewards: did the agent's SQL return the same result as the gold SQL?

Execution accuracy (EX) follows the BIRD convention: results are compared as sets of rows,
so row order and duplicates don't matter. This is the verifiable signal used for RL.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .env import SQLError, connect_readonly, execute

GOLD_TIMEOUT_S = 120.0   # a few BIRD gold queries take ~1 minute
PRED_TIMEOUT_S = 30.0    # scoring timeout for the agent's query (BIRD's official eval uses 30 s)


class GoldError(Exception):
    """The reference query itself failed or timed out: the question can't be scored."""


def _normalise(rows: list[tuple]) -> frozenset[tuple]:
    def norm(v):
        return round(v, 6) if isinstance(v, float) else v

    return frozenset(tuple(norm(v) for v in r) for r in rows)


def _run(db_path: str, sql: str, timeout_s: float) -> frozenset[tuple]:
    conn = connect_readonly(db_path)
    try:
        return _normalise(execute(conn, sql, timeout_s=timeout_s)[1])
    finally:
        conn.close()


@lru_cache(maxsize=4096)
def gold_result(db_path: str, gold_sql: str) -> tuple[frozenset[tuple], float]:
    """(rows, seconds) of the gold query, computed once and cached: RL scores each question many times."""
    t0 = time.monotonic()
    try:
        rows = _run(db_path, gold_sql, GOLD_TIMEOUT_S)
    except SQLError as e:
        raise GoldError(f"Gold SQL failed on {db_path}: {e}") from e
    return rows, time.monotonic() - t0


def execution_match(pred_sql: str | None, gold_sql: str, db_path: str | Path) -> bool:
    """True if pred_sql returns the same set of rows as gold_sql. Raises GoldError if gold fails."""
    gold, gold_seconds = gold_result(str(db_path), gold_sql)
    if not pred_sql:
        return False
    # A correct answer to a question whose gold query is slow must get at least as much time.
    timeout = max(PRED_TIMEOUT_S, 2 * gold_seconds)
    try:
        return _run(str(db_path), pred_sql, timeout) == gold
    except SQLError:
        return False


@dataclass
class RewardConfig:
    correct: float = 1.0
    submitted_bonus: float = 0.1     # small reward for ending with a valid submit_answer
    step_penalty: float = 0.01       # discourage needlessly long episodes
    max_turns_penalty: float = 0.0   # extra penalty if the agent ran out of turns


def shaped_reward(correct: bool, submitted: bool, turns: int, hit_max_turns: bool,
                  cfg: RewardConfig | None = None) -> float:
    """Scalar reward for RL. Correctness dominates; the rest is light shaping."""
    cfg = cfg or RewardConfig()
    r = cfg.correct * correct + cfg.submitted_bonus * submitted - cfg.step_penalty * turns
    if hit_max_turns:
        r -= cfg.max_turns_penalty
    return r
