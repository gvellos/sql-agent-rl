"""Evaluate a model as a SQL agent: execution accuracy, turns, tokens, failure modes.

Examples:
    # small local model via Ollama, on the toy database
    python -m eval.run_eval --backend openai --model llama3.2 --data toy

    # frontier baseline (Claude) on 100 BIRD dev questions
    python -m eval.run_eval --backend claude --model claude-opus-5-5 --data bird --limit 100

    # a model served by vLLM (e.g. your RL-trained checkpoint)
    OPENAI_BASE_URL=http://localhost:8000/v1 python -m eval.run_eval --backend openai --model sql-agent-grpo
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sql_agent.agent import run_episode
from sql_agent.backends import make_backend
from sql_agent.data import Example, load_examples
from sql_agent.env import SQLEnv
from sql_agent.reward import GoldError, execution_match

SAMPLE_SEED = 42

DATASETS = {
    "toy": ("data/toy/questions.json", "data/toy/databases"),
    "bird": ("data/bird/dev/dev.json", "data/bird/dev/dev_databases"),
}


def evaluate_one(backend, ex: Example, max_turns: int) -> dict:
    env = SQLEnv(ex.db_path)
    try:
        t0 = time.monotonic()
        ep = run_episode(backend, env, ex.question, ex.evidence, max_turns=max_turns)
        try:
            correct = execution_match(ep.submitted_sql, ex.gold_sql, ex.db_path)
            # Diagnostic only: would the last working query have been right? Separates
            # "can't write the SQL" from "wrote it but didn't follow the submit protocol".
            last_ok_correct = execution_match(ep.last_ok_sql, ex.gold_sql, ex.db_path)
            gold_error = None
        except GoldError as e:  # broken reference query: excluded from the scores
            correct = last_ok_correct = False
            gold_error = str(e)
        return {"id": ex.id, "db_id": ex.db_id, "difficulty": ex.difficulty, "gold_sql": ex.gold_sql,
                "correct": correct, "last_ok_correct": last_ok_correct, "gold_error": gold_error,
                "seconds": round(time.monotonic() - t0, 2), **ep.to_dict()}
    finally:
        env.close()


def summarise(all_results: list[dict]) -> dict:
    results = [r for r in all_results if not r.get("gold_error")]
    n = len(results)
    by_diff: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_diff[r["difficulty"]].append(r["correct"])
    return {
        "n": n,
        "execution_accuracy": round(sum(r["correct"] for r in results) / max(n, 1), 4),
        "by_difficulty": {d: round(sum(v) / len(v), 4) for d, v in sorted(by_diff.items())},
        "last_ok_query_accuracy": round(sum(r["last_ok_correct"] for r in results) / max(n, 1), 4),
        "submit_rate": round(sum(r["stop"] == "submitted" for r in results) / max(n, 1), 4),
        "avg_turns": round(sum(r["turns"] for r in results) / max(n, 1), 2),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in results) / max(n, 1)),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in results) / max(n, 1)),
        "avg_seconds": round(sum(r["seconds"] for r in results) / max(n, 1), 2),
        "stop_reasons": dict(Counter(r["stop"] for r in results)),
        "excluded_gold_errors": len(all_results) - n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["openai", "claude"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", choices=list(DATASETS), default="toy")
    ap.add_argument("--limit", type=int, default=None, help="first N questions")
    ap.add_argument("--sample", type=int, default=None,
                    help="random N questions, the same N for every model (fixed seed)")
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    args = ap.parse_args()

    questions, db_root = DATASETS[args.data]
    examples = load_examples(questions, db_root, limit=args.limit)
    if args.sample and args.sample < len(examples):
        examples = random.Random(SAMPLE_SEED).sample(examples, args.sample)
    backend = make_backend(args.backend, args.model)

    subset = f"s{args.sample}" if args.sample else (f"n{args.limit}" if args.limit else "all")
    run_dir = (args.out / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.data}-{subset}_"
                          f"{args.model.replace('/', '_')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {backend.name} on {len(examples)} {args.data} questions -> {run_dir}")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(run_dir / "traces.jsonl", "w") as f:
        futures = [pool.submit(evaluate_one, backend, ex, args.max_turns) for ex in examples]
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            f.write(json.dumps(r) + "\n")
            print(f"[{i:4d}/{len(examples)}] {'✓' if r['correct'] else '✗'} {r['stop']:13s} "
                  f"turns={r['turns']:2d}  {r['question'][:70]}")

    summary = {"backend": backend.name, "data": args.data, **summarise(results)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
