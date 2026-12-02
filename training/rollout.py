"""GRPO rollouts: each question is attempted G times by the current policy, then scored.

GRPO needs no value network: an attempt's advantage is how much better its reward is than the
average of the other attempts at the same question. Questions where all G attempts get the
same reward give no learning signal and are skipped.

Two refinements against the grpo-v1 collapse:
  - informative groups (DAPO "dynamic sampling"): only groups where some attempts are correct and
    some are not are trained on. Otherwise tiny shaping differences (one turn more or less) become
    full-size updates once divided by a tiny std; that is noise, and it pushed grpo-v1 into gibberish.
  - overlong penalty (DAPO): a soft penalty on episodes that generate more than `start` tokens,
    growing linearly to `scale` at `end`, so rambling is discouraged before it hits the context limit.
"""

from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from sql_agent.agent import run_episode
from sql_agent.data import Example
from sql_agent.env import SQLEnv
from sql_agent.reward import GoldError, RewardConfig, execution_match, shaped_reward

from .token_backend import TokenBackend, VLLMClient


@dataclass
class Rollout:
    example_id: str
    ids: list[int]
    mask: list[int]          # 1 = token the model generated (trained on), 0 = prompt / tool output
    reward: float
    correct: bool
    stop: str
    turns: int
    advantage: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def generated_tokens(self) -> int:
        return sum(self.mask)


def group_advantages(rewards: list[float], eps: float = 1e-4, norm: str = "std") -> list[float]:
    """r - group mean, divided by the group std when norm="std" (GRPO) or not when norm="none"
    (Dr. GRPO: avoids blowing up tiny differences). All zeros when the rewards are all equal."""
    if len(rewards) < 2:
        return [0.0] * len(rewards)
    mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
    if std < eps:
        return [0.0] * len(rewards)
    scale = std + eps if norm == "std" else 1.0
    return [(r - mean) / scale for r in rewards]


def informative(group: list[Rollout]) -> bool:
    """Some attempts right and some wrong: the only groups whose differences are about correctness."""
    n_correct = sum(r.correct for r in group)
    return 0 < n_correct < len(group)


def overlong_penalty(n_tokens: int, start: int, end: int, scale: float) -> float:
    """0 up to `start` generated tokens, then linear up to `scale` at `end` (and beyond)."""
    if scale <= 0 or n_tokens <= start or end <= start:
        return 0.0
    return scale * min((n_tokens - start) / (end - start), 1.0)


def run_one(client: VLLMClient, model: str, tokenizer_model: str, ex: Example, *, think: bool,
            max_turns: int, max_tokens: int, max_len: int, reward_cfg: RewardConfig,
            overlong: tuple[int, int, float] = (0, 0, 0.0)) -> Rollout | None:
    """One attempt at one question. None if the episode failed for infrastructure reasons."""
    backend = TokenBackend(client, model, tokenizer_model, think=think, max_tokens=max_tokens, max_len=max_len)
    env = SQLEnv(ex.db_path)
    try:
        ep = run_episode(backend, env, ex.question, ex.evidence, max_turns=max_turns)
    finally:
        env.close()
    s = backend.session
    if s is None or ep.stop == "error" and not any(e.get("text", "").startswith("ContextFull")
                                                    for e in ep.trace if e.get("role") == "error"):
        return None   # server unreachable etc.: says nothing about the policy
    correct = execution_match(ep.submitted_sql, ex.gold_sql, ex.db_path)
    reward = shaped_reward(correct, ep.stop == "submitted", ep.turns, ep.stop == "max_turns", reward_cfg)
    reward -= overlong_penalty(sum(s.mask), *overlong)
    return Rollout(ex.id, s.ids, s.mask, reward, correct, ep.stop, ep.turns, trace=ep.trace)


def collect(client: VLLMClient, model: str, tokenizer_model: str, examples: list[Example], group_size: int,
            *, workers: int = 64, adv_norm: str = "std", only_informative: bool = False,
            **kw: Any) -> tuple[list[list[Rollout]], dict[str, int]]:
    """G attempts per question, all run concurrently (vLLM batches them). Returns groups + counts.
    With only_informative, groups that are all right or all wrong get advantage 0 (not trained on)."""
    stats = {"gold_errors": 0, "infra_errors": 0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(ex, [pool.submit(run_one, client, model, tokenizer_model, ex, **kw)
                         for _ in range(group_size)]) for ex in examples]
        groups = []
        for ex, fs in futures:
            try:
                rs = [f.result() for f in fs]
            except GoldError:
                stats["gold_errors"] += 1
                continue
            ok = [r for r in rs if r is not None]
            stats["infra_errors"] += len(rs) - len(ok)
            if not only_informative or informative(ok):
                for r, a in zip(ok, group_advantages([r.reward for r in ok], norm=adv_norm), strict=True):
                    r.advantage = a
            groups.append(ok)
    return groups, stats


def summarise_step(groups: list[list[Rollout]]) -> dict[str, float]:
    rs = [r for g in groups for r in g]
    n = max(len(rs), 1)
    return {
        "reward": round(sum(r.reward for r in rs) / n, 4),
        "accuracy": round(sum(r.correct for r in rs) / n, 4),
        "submit_rate": round(sum(r.stop == "submitted" for r in rs) / n, 4),
        "turns": round(sum(r.turns for r in rs) / n, 2),
        "gen_tokens": round(sum(r.generated_tokens for r in rs) / n),
        "seq_len": round(sum(len(r.ids) for r in rs) / n),
        "groups": len(groups),
        "groups_with_signal": sum(any(r.advantage != 0 for r in g) for g in groups),
        "groups_mixed": sum(informative(g) for g in groups),
    }
