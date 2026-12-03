"""The guards added after grpo-v1 collapsed (no GPU needed)."""

from itertools import pairwise

from training.rollout import Rollout, group_advantages, informative, overlong_penalty
from training.stability import Alarm, KLController, lr_at
from training.train import keep_first_informative


def roll(correct, reward=None):
    return Rollout("q", [1, 2], [0, 1], reward if reward is not None else float(correct), correct, "submitted", 3)


def test_lr_warmup_then_cosine_decay():
    assert abs(lr_at(1, 1e-5, 100, warmup=10) - 1e-6) < 1e-12
    assert abs(lr_at(10, 1e-5, 100, warmup=10) - 1e-5) < 1e-12
    assert abs(lr_at(100, 1e-5, 100, warmup=10, min_ratio=0.1) - 1e-6) < 1e-12
    lrs = [lr_at(s, 1e-5, 100) for s in range(10, 101)]
    assert all(a >= b for a, b in pairwise(lrs))


def test_kl_controller_moves_towards_target():
    ctl = KLController(0.04, target=0.02)
    assert ctl.update(0.1) > 0.04            # too far from the base model: stronger penalty
    ctl = KLController(0.04, target=0.02)
    assert ctl.update(0.001) < 0.04          # well within: weaker penalty
    assert KLController(0.04, target=0.0).update(1.0) == 0.04   # fixed coefficient


def test_alarm_fires_on_a_jump_and_ignores_noise():
    a = Alarm(ratio=4.0, min_history=5)
    assert not any(a.check(v) for v in [0.09, 0.1, 0.08, 0.11, 0.1, 0.12])
    assert a.check(1.3)                      # grpo-v1 step ~81: 0.09 -> 1.3
    assert a.check(float("nan"))
    assert not a.check(0.1)                  # the jump was not added to the history


def test_dr_grpo_advantages_keep_small_differences_small():
    rewards = [-0.03, -0.04, -0.03, -0.04]   # all wrong, tiny shaping differences
    assert max(abs(a) for a in group_advantages(rewards, norm="std")) > 0.9   # blown up to ~±1
    assert max(abs(a) for a in group_advantages(rewards, norm="none")) < 0.01


def test_only_mixed_groups_are_informative():
    assert informative([roll(True), roll(False)])
    assert not informative([roll(False), roll(False)])
    assert not informative([roll(True), roll(True)])


def test_overlong_penalty():
    assert overlong_penalty(1000, 1500, 3000, 0.5) == 0.0
    assert overlong_penalty(2250, 1500, 3000, 0.5) == 0.25
    assert overlong_penalty(9000, 1500, 3000, 0.5) == 0.5
    assert overlong_penalty(9000, 1500, 3000, 0.0) == 0.0


def test_keep_first_informative_caps_the_batch():
    groups = []
    for _ in range(3):
        g = [roll(True), roll(False)]
        g[0].advantage, g[1].advantage = 0.5, -0.5
        groups.append(g)
    keep_first_informative(groups, 2)
    assert [any(r.advantage for r in g) for g in groups] == [True, True, False]


def test_entropy_alarm_ignores_small_rises_but_catches_gibberish():
    # grpo-v2 steps 1-14: entropy ~0.02-0.06 with thinking off. The old 1.5x rule rolled back 4 times.
    a = Alarm(ratio=3.0, min_rise=0.3)
    seen = [0.039, 0.021, 0.021, 0.025, 0.03, 0.028, 0.035, 0.04, 0.03, 0.033, 0.06, 0.059, 0.062, 0.059]
    assert not any(a.check(v) for v in seen)
    assert a.check(2.5)                      # gibberish: several nats per token


def test_kl_coefficient_has_a_floor():
    ctl = KLController(0.04, target=0.02, lo=0.01)
    for _ in range(20):
        ctl.update(0.0003)
    assert ctl.coef == 0.01


def test_reward_flags_default_to_shaped_and_allow_binary(monkeypatch):
    import sys

    from sql_agent.reward import RewardConfig, shaped_reward
    from training.train import parse_args

    monkeypatch.setattr(sys, "argv", ["train", "--out", "x"])
    a = parse_args()
    assert (a.submit_bonus, a.step_penalty) == (RewardConfig.submitted_bonus, RewardConfig.step_penalty)

    monkeypatch.setattr(sys, "argv", ["train", "--out", "x", "--submit-bonus", "0", "--step-penalty", "0"])
    a = parse_args()
    binary = RewardConfig(submitted_bonus=a.submit_bonus, step_penalty=a.step_penalty)
    assert shaped_reward(True, True, 7, False, binary) == 1.0
    assert shaped_reward(False, True, 3, False, binary) == 0.0
