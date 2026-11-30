import json

import pytest

from eval import report


def make_run(root, name, model, correct_flags):
    d = root / name
    d.mkdir(parents=True)
    results = [{
        "id": str(i), "question": f"Q{i}", "difficulty": "simple", "gold_sql": "SELECT 1",
        "correct": c, "last_ok_correct": c, "submitted_sql": "SELECT 1" if c else None,
        "last_ok_sql": "SELECT 1", "stop": "submitted" if c else "no_tool_calls", "turns": 3,
        "seconds": 1.0, "trace": [{"role": "assistant", "text": "", "tool_calls": [
            {"name": "run_sql", "args": {"query": "SELECT 1"}}]},
            {"role": "tool", "name": "run_sql", "content": "1", "is_error": False}],
    } for i, c in enumerate(correct_flags)]
    (d / "traces.jsonl").write_text("\n".join(json.dumps(r) for r in results))
    n, acc = len(results), sum(correct_flags) / len(correct_flags)
    (d / "summary.json").write_text(json.dumps({
        "backend": f"openai-compat:{model}", "data": "toy", "n": n, "execution_accuracy": acc,
        "by_difficulty": {"simple": acc}, "last_ok_query_accuracy": acc, "submit_rate": acc,
        "avg_turns": 3, "avg_input_tokens": 100, "avg_output_tokens": 10, "avg_seconds": 1.0,
        "stop_reasons": {"submitted": sum(correct_flags)},
    }))


@pytest.fixture
def runs(tmp_path):
    make_run(tmp_path, "20260101-000000_toy_small", "small", [False, False, True, False])
    make_run(tmp_path, "20260102-000000_toy_small", "small", [True, False, True, False])
    make_run(tmp_path, "20260103-000000_toy_big", "big", [True, True, True, False])
    return report.load_runs(tmp_path)


def test_latest_per_model_keeps_newest(runs):
    latest = report.latest_per_model(runs)
    assert [r.name for r in latest] == ["20260103-000000_toy_big", "20260102-000000_toy_small"]


def test_find_run_by_partial_name(runs):
    assert report.find_run(runs, "small").name == "20260102-000000_toy_small"
    with pytest.raises(SystemExit):
        report.find_run(runs, "missing")


def test_ci95():
    assert report.ci95(0.5, 100) == pytest.approx(0.098, abs=1e-3)
    assert report.ci95(0.5, 0) == 0.0


def test_commands_print(runs, capsys):
    report.cmd_summary(runs, show_all=False)
    report.cmd_failures(report.find_run(runs, "big"))
    report.cmd_trace(report.find_run(runs, "big"), 0)
    report.cmd_compare(report.find_run(runs, "small"), report.find_run(runs, "big"))
    out = capsys.readouterr().out
    assert "75.0%" in out and "1 of 4 wrong" in out and "🔧 run_sql" in out
    assert "fixed (✗ → ✓): 1" in out and "A 50.0% → B 75.0% (+25.0 points)" in out
