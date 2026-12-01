import json
import xml.dom.minidom

from training import report


def make_run(root, name, n_steps, acc=lambda s: 0.3, reward=None, submit=lambda s: 0.8):
    d = root / name
    d.mkdir(parents=True)
    rows = []
    for s in range(1, n_steps + 1):
        a = acc(s)
        rows.append({"step": s, "reward": reward(s) if reward else a + 0.08, "accuracy": a,
                     "submit_rate": submit(s), "turns": 6.0, "gen_tokens": 280, "seq_len": 1500,
                     "groups": 16, "groups_with_signal": 12, "gold_errors": 0, "infra_errors": 0,
                     "loss": 0.1, "grad_norm": 0.2, "kl": 0.0, "trained_episodes": 100,
                     "rollout_s": 50.0, "step_s": 140.0, "max_cuda_gb": 14.0})
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (d / "config.json").write_text(json.dumps({"steps": 200, "model": "Qwen/Qwen3-4B", "group_size": 8,
                                               "questions_per_step": 16, "lr": 2e-5, "lora_r": 32, "kl": 0}))
    return d


def test_moving_average_and_ends():
    assert report.moving_average([1, 2, 3, 4], window=2) == [1, 1.5, 2.5, 3.5]
    assert report.ends([0] * 10 + [1] * 10) == (0, 1)


def test_improving_run_has_no_warnings(tmp_path):
    d = make_run(tmp_path, "good", 60, acc=lambda s: 0.3 + s / 300)
    text = report.render_text(d, report.load_metrics(d))
    assert "60/200 steps" in text and "No warning signs." in text
    assert "✓" in text  # accuracy went up


def test_reward_hacking_is_flagged(tmp_path):
    # Reward climbs through the shaping terms while accuracy stays flat.
    d = make_run(tmp_path, "hack", 60, acc=lambda s: 0.3, reward=lambda s: 0.2 + s / 200)
    assert any("Reward rises but accuracy does not" in w for w in report.warnings(report.load_metrics(d)))


def test_too_early_and_resumed_steps(tmp_path):
    d = make_run(tmp_path, "early", 5)
    with open(d / "metrics.jsonl", "a") as f:   # a resumed run repeats step 5
        f.write("\n" + json.dumps({**report.load_metrics(d)[-1], "accuracy": 0.9}))
    rows = report.load_metrics(d)
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 5] and rows[-1]["accuracy"] == 0.9
    assert "too early" in report.warnings(rows)[0]


def test_svg_is_well_formed(tmp_path):
    d = make_run(tmp_path, "svg", 30, acc=lambda s: 0.3 + s / 300)
    svg = report.render_svg(d, report.load_metrics(d))
    xml.dom.minidom.parseString(svg)   # raises if not valid XML
    assert svg.count('class="avg"') == len(report.CURVES)


def test_find_run_by_partial_name(tmp_path):
    make_run(tmp_path, "grpo-v1", 3)
    assert report.find_train_run("v1", tmp_path).name == "grpo-v1"
