"""Rewards: did the agent's SQL return the same result as the gold SQL?

Execution accuracy (EX) follows the BIRD convention: results are compared as sets of rows,
so row order and duplicates don't matter. This is the verifiable signal used for RL.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .env import SQLError, connect_readonly, execute


def _normalise(rows: list[tuple]) -> set[tuple]:
    def norm(v):
        return round(v, 6) if isinstance(v, float) else v

    return {tuple(norm(v) for v in r) for r in rows}


def execution_match(pred_sql: str | None, gold_sql: str, db_path: str | Path) -> bool:
    if not pred_sql:
        return False
    conn = connect_readonly(db_path)
    try:
        try:
            _, gold = execute(conn, gold_sql, timeout_s=30)
        except SQLError as e:
            raise ValueError(f"Gold SQL failed on {db_path}: {e}") from e
        try:
            _, pred = execute(conn, pred_sql)
        except SQLError:
            return False
        return _normalise(pred) == _normalise(gold)
    finally:
        conn.close()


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
    r =cfg.correct * correct + cfg.submitted_bonus * submitted - cfg.step_penalty * turns
    if hit_max_turns:
        r -= cfg.max_turns_penalty
    return r
