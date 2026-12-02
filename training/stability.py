"""Guards against the failure seen in grpo-v1: slow drift, then a collapse into gibberish.

  lr_at        warmup, then cosine decay: small steps at the start and late in the run.
  KLController adapts the KL penalty so the policy stays about `target` away from the base model
               (fixed penalty when target is 0), instead of hand-tuning the coefficient.
  Alarm        flags a step whose gradient norm or token entropy jumps far above its recent level
               (a ratio and, for tiny values like entropy without thinking, a minimum absolute rise);
               the trainer then rolls back to the last checkpoint with a lower learning rate.
"""

from __future__ import annotations

import math
import statistics
from collections import deque


def lr_at(step: int, base_lr: float, total_steps: int, warmup: int = 10, min_ratio: float = 0.1) -> float:
    """Learning rate for a 1-based step: linear warmup, then cosine decay to min_ratio * base_lr."""
    if warmup > 0 and step <= warmup:
        return base_lr * step / warmup
    span = max(total_steps - warmup, 1)
    progress = min(max((step - warmup) / span, 0.0), 1.0)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


class KLController:
    """coef *= factor when the measured KL is above 1.5x target, /= factor when below target/1.5."""

    def __init__(self, coef: float, target: float = 0.0, factor: float = 1.5,
                 lo: float = 0.01, hi: float = 1.0):
        # lo: a floor, so the penalty can come back within a few steps when the policy starts drifting.
        self.coef, self.target, self.factor, self.lo, self.hi = coef, target, factor, lo, hi

    def update(self, kl: float) -> float:
        if self.target > 0 and self.coef > 0:
            if kl > 1.5 * self.target:
                self.coef = min(self.coef * self.factor, self.hi)
            elif kl < self.target / 1.5:
                self.coef = max(self.coef / self.factor, self.lo)
        return self.coef


class Alarm:
    """Fires when a value is `ratio` times its median over the last `window` healthy steps and at
    least `min_rise` above it (entropy without thinking is ~0.02: doubling it is noise, gibberish is
    several nats)."""

    def __init__(self, ratio: float, window: int = 20, min_history: int = 10, min_rise: float = 0.0):
        self.ratio, self.min_history, self.min_rise = ratio, min_history, min_rise
        self.history: deque[float] = deque(maxlen=window)

    def check(self, value: float) -> bool:
        """True if `value` is abnormal. Normal values are added to the history; abnormal ones are not."""
        if math.isnan(value):
            return True
        if len(self.history) >= self.min_history:
            median = statistics.median(self.history)
            if value > self.ratio * median and value - median > self.min_rise:
                return True
        self.history.append(value)
        return False
