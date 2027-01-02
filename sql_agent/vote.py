"""Ask several times and keep the answer most attempts agree on.

Two attempts agree when their queries return the same rows, however the SQL is written. How many
agree is also the best sign we have of whether to trust the answer (docs/results.md, "When to trust it").
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .agent import Episode, run_episode
from .backends.base import Backend
from .env import SQLEnv, SQLError
from .executor import Executor
from .reward import _normalise

RETRY_TEMPERATURE = 0.7   # attempts after the first, which is always the model's most likely answer
VOTE_ROWS = 10_000        # larger results are compared by their first rows and their row count
VOTE_TIMEOUT_S = 30.0


@dataclass
class Vote:
    chosen: int             # index of the winning attempt
    agree: int              # attempts with the same result as the winner, itself included (0: no answer)
    attempts: int


def result_key(ex: Executor, sql: str | None) -> str | None:
    if not sql:
        return None
    try:
        r = ex.query(sql, keep=VOTE_ROWS, timeout_s=VOTE_TIMEOUT_S)
    except SQLError:
        return None
    rows = sorted(map(repr, _normalise(r.rows)))
    count = r.row_count if r.row_count > VOTE_ROWS else ""
    return hashlib.sha256(repr((len(r.columns), count, rows)).encode()).hexdigest()


def vote(ex: Executor, episodes: list[Episode]) -> Vote:
    """The largest group of equal results wins; on a tie, the group with the earliest attempt (the
    first attempt is the model's most likely answer)."""
    keys = [result_key(ex, ep.submitted_sql) for ep in episodes]
    counts = Counter(k for k in keys if k)
    if not counts:
        return Vote(0, 0, len(episodes))
    top = max(counts.values())
    return Vote(next(i for i, k in enumerate(keys) if k and counts[k] == top), top, len(episodes))


def ask(first: Backend, retry: Backend | None, make_env: Callable[[], SQLEnv], question: str, evidence: str = "",
        attempts: int = 1, on_event: Callable[[dict[str, Any]], None] | None = None,
        **episode_args: Any) -> tuple[Episode, Vote, list[Episode]]:
    """Ask `attempts` times, one after another: the winning episode, the vote, and all episodes.
    `retry` is the same model at RETRY_TEMPERATURE; events carry the attempt's number."""
    episodes: list[Episode] = []
    for n in range(1, attempts + 1):
        env = make_env()
        try:
            episodes.append(run_episode(
                first if n == 1 else retry, env, question, evidence,
                on_event=None if on_event is None else lambda e, n=n: on_event({**e, "attempt": n}), **episode_args))
            if episodes[-1].stop == "error":   # the model server is down: asking again won't help
                break
            if n == attempts:
                v = (vote(env.executor, episodes) if attempts > 1
                     else Vote(0, int(bool(episodes[0].submitted_sql)), 1))
                return episodes[v.chosen], v, episodes
        finally:
            env.close()
    return episodes[-1], Vote(len(episodes) - 1, 0, len(episodes)), episodes
