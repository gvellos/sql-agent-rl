"""Readable reports over evaluation runs in runs/eval/.

    python -m eval.report                         # compare all runs (latest per model + dataset)
    python -m eval.report --all                   # every run, including older ones
    python -m eval.report failures qwen3          # wrong answers of the latest run matching "qwen3"
    python -m eval.report trace qwen3 3           # full agent conversation for question #3
    python -m eval.report compare llama3.2 qwen3  # per-question differences between two runs
    python -m eval.report breakdown base grpo     # why answers are wrong, runs side by side
    python -m eval.report train grpo-v1 [--svg f] # GRPO training curves (runs/train/), optional chart

A run is selected by any part of its folder name (model, dataset or date); the newest match wins.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

RUNS_DIR = Path("runs/eval")


@dataclass
class Run:
    path: Path
    summary: dict
    _results: list[dict] | None = None

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def model(self) -> str:
        return self.summary.get("backend", "?").split(":", 1)[-1]

    @property
    def data(self) -> str:
        return self.summary.get("data", "?")

    @property
    def results(self) -> list[dict]:
        if self._results is None:
            lines = (self.path / "traces.jsonl").read_text().splitlines()
            self._results = sorted((json.loads(line) for line in lines if line.strip()),
                                   key=lambda r: int(r["id"]) if str(r["id"]).isdigit() else str(r["id"]))
        return self._results


def load_runs(runs_dir: Path = RUNS_DIR) -> list[Run]:
    runs = [Run(p.parent, json.loads(p.read_text())) for p in runs_dir.glob("*/summary.json")]
    return sorted(runs, key=lambda r: r.name)  # folder names start with a timestamp


def latest_per_model(runs: list[Run]) -> list[Run]:
    latest: dict[tuple[str, str], Run] = {}
    for r in runs:
        latest[(r.model, r.data)] = r
    return sorted(latest.values(), key=lambda r: (r.data, -r.summary.get("execution_accuracy", 0)))


def find_run(runs: list[Run], query: str) -> Run:
    matches = [r for r in runs if query.lower() in r.name.lower()]
    if not matches:
        raise SystemExit(f"No run matches '{query}'. Available:\n  " + "\n  ".join(r.name for r in runs))
    return matches[-1]


def ci95(p: float, n: int) -> float:
    """Half-width of a 95% confidence interval for an accuracy (normal approximation)."""
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else 0.0


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [max(len(str(c)) for c in col) for col in zip(headers, *rows)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    return "\n".join([fmt.format(*headers), fmt.format(*("-" * w for w in widths))]
                     + [fmt.format(*map(str, r)) for r in rows])


# ---------------------------------------------------------------- commands

def cmd_summary(runs: list[Run], show_all: bool) -> None:
    if not runs:
        print(f"No runs in {RUNS_DIR}/ yet. Run an evaluation first, e.g.  make eval-local")
        return
    selected = runs if show_all else latest_per_model(runs)
    rows = []
    for r in selected:
        s = r.summary
        acc, n = s["execution_accuracy"], s["n"]
        rows.append([
            r.model, r.data, n,
            f"{pct(acc)} ±{ci95(acc, n) * 100:.0f}",
            pct(s.get("submit_rate", 0)),
            pct(s.get("last_ok_query_accuracy", 0)),
            s["avg_turns"],
            f"{s['avg_input_tokens'] + s['avg_output_tokens']:,}",
            f"{s['avg_seconds']}s",
            ", ".join(f"{k}:{v}" for k, v in s["stop_reasons"].items()),
        ])
    print(table(rows, ["model", "data", "n", "accuracy (95% CI)", "submit", "last-ok",
                       "turns", "tokens/q", "time/q", "stop reasons"]))

    diffs = sorted({d for r in selected for d in r.summary.get("by_difficulty", {})})
    if diffs:
        print("\nAccuracy by difficulty")
        print(table([[r.model, r.data] + [pct(r.summary["by_difficulty"].get(d, 0)) for d in diffs]
                     for r in selected], ["model", "data", *diffs]))
    small = [r for r in selected if r.summary["n"] < 100]
    if small:
        print(f"\nNote: runs with < 100 questions ({', '.join(r.model for r in small)}) have wide "
              "confidence intervals; use BIRD (`make bird`, --data bird) for real comparisons.")


def cmd_failures(run: Run) -> None:
    wrong = [r for r in run.results if not r["correct"]]
    print(f"{run.name}: {len(wrong)} of {len(run.results)} wrong\n")
    for i, r in enumerate(run.results):
        if r["correct"]:
            continue
        hint = ("  (had a correct query but didn't submit it)"
                if r.get("last_ok_correct") and r["stop"] != "submitted" else "")
        print(f"✗ #{i} [{r['difficulty']}] {r['question']}")
        print(f"   stop : {r['stop']} after {r['turns']} turns{hint}")
        print(f"   gold : {r['gold_sql']}")
        print(f"   agent: {r['submitted_sql'] or '(nothing submitted)'}")
        if not r["submitted_sql"] and r.get("last_ok_sql"):
            print(f"   last : {r['last_ok_sql']}")
        print()


def cmd_trace(run: Run, index: int, width: int = 300) -> None:
    if not 0 <= index < len(run.results):
        raise SystemExit(f"Question index must be 0..{len(run.results) - 1}")
    r = run.results[index]
    print(f"{run.model} · #{index} [{r['difficulty']}] {'✓ correct' if r['correct'] else '✗ wrong'} "
          f"· stop={r['stop']} · {r['turns']} turns · {r['seconds']}s")
    print(f"QUESTION: {r['question']}\nGOLD    : {r['gold_sql']}\n")
    for t in r["trace"]:
        role = t["role"]
        if role == "assistant":
            if t.get("text", "").strip():
                print(f"MODEL : {t['text'].strip()[:width]}")
            for c in t.get("tool_calls", []):
                args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
                print(f"MODEL : 🔧 {c['name']}({args})"[: width + 20])
        elif role == "tool":
            body = t["content"].replace("\n", "\n        ")
            print(f"TOOL  : {'⚠️  ' if t.get('is_error') else ''}{body[:width]}")
        else:
            print(f"{role.upper():6s}: {t.get('text', '')[:width]}")
    print(f"\nSUBMITTED: {r['submitted_sql'] or '(nothing)'}")


def cmd_compare(a: Run, b: Run) -> None:
    by_q_a = {r["question"]: r for r in a.results}
    by_q_b = {r["question"]: r for r in b.results}
    common = [q for q in by_q_a if q in by_q_b]
    if not common:
        raise SystemExit("These runs share no questions (different datasets?).")
    groups = {"fixed (✗ → ✓)": [], "broken (✓ → ✗)": [], "both ✓": [], "both ✗": []}
    for q in common:
        ca, cb = by_q_a[q]["correct"], by_q_b[q]["correct"]
        key = ("both ✓" if ca and cb else "both ✗" if not ca and not cb
               else "fixed (✗ → ✓)" if cb else "broken (✓ → ✗)")
        groups[key].append(q)
    acc_a = sum(by_q_a[q]["correct"] for q in common) / len(common)
    acc_b = sum(by_q_b[q]["correct"] for q in common) / len(common)
    print(f"A = {a.name}\nB = {b.name}\n{len(common)} shared questions: "
          f"A {pct(acc_a)} → B {pct(acc_b)} ({(acc_b - acc_a) * 100:+.1f} points)\n")
    for label, qs in groups.items():
        print(f"{label}: {len(qs)}")
        if label.startswith(("fixed", "broken")):
            for q in qs:
                print(f"   - {q}")


def cmd_breakdown(runs: list[Run], db_root: Path) -> None:
    from .failures import OUTCOMES, breakdown

    counts = [breakdown(r.results, db_root) for r in runs]
    totals = [sum(c.values()) for c in counts]
    rows = [[label] + [f"{100 * c[key] / t:.1f}%" if t else "-" for c, t in zip(counts, totals, strict=True)]
            for key, label in OUTCOMES if any(c[key] for c in counts)]
    print(table(rows, ["outcome (share of all questions)"] + [r.name for r in runs]))
    print(f"\nscored questions: {', '.join(str(t) for t in totals)} (reference query failures excluded)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="summary", choices=["summary", "failures", "trace", "compare", "train", "breakdown"])
    ap.add_argument("args", nargs="*", help="run name (part of it), question index, or two runs for compare")
    ap.add_argument("--all", action="store_true", help="summary: show every run, not just the latest")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--svg", type=Path, default=None, help="train: also write the learning curves as SVG")
    ap.add_argument("--db-root", type=Path, default=Path("data/bird/dev/dev_databases"),
                    help="breakdown: where the runs' databases are")
    opts = ap.parse_args()
    if opts.command == "train":
        from training.report import cmd_train
        cmd_train(opts.args[0] if opts.args else "", opts.svg)
        return
    runs = load_runs(opts.runs_dir)

    if opts.command == "summary":
        cmd_summary(runs, opts.all)
    elif opts.command == "failures":
        cmd_failures(find_run(runs, opts.args[0] if opts.args else ""))
    elif opts.command == "trace":
        if len(opts.args) != 2:
            raise SystemExit("usage: python -m eval.report trace <run> <question index>")
        cmd_trace(find_run(runs, opts.args[0]), int(opts.args[1]))
    elif opts.command == "compare":
        if len(opts.args) != 2:
            raise SystemExit("usage: python -m eval.report compare <run A> <run B>")
        cmd_compare(find_run(runs, opts.args[0]), find_run(runs, opts.args[1]))
    elif opts.command == "breakdown":
        if not opts.args:
            raise SystemExit("usage: python -m eval.report breakdown <run> [<run> ...]")
        cmd_breakdown([find_run(runs, a) for a in opts.args], opts.db_root)


if __name__ == "__main__":
    main()
