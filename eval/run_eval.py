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
# The model server could not be reached (e.g. the SSH tunnel dropped). Such questions say
# nothing about the model: they are excluded from the scores and re-run by --resume.
INFRA_ERRORS = ("APIConnectionError", "APITimeoutError", "InternalServerError")
MAX_INFRA_ERRORS_IN_A_ROW = 5

DATASETS = {
    "toy": ("data/toy/questions.json", "data/toy/databases"),
    "bird": ("data/bird/dev/dev.json", "data/bird/dev/dev_databases"),
}


def is_infra_error(r: dict) -> bool:
    last = r.get("trace", [])[-1:]
    return (r.get("stop") == "error" and bool(last)
            and last[0].get("text", "").startswith(INFRA_ERRORS))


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
    scored = [r for r in all_results if not is_infra_error(r)]
    results = [r for r in scored if not r.get("gold_error")]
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
        "excluded_gold_errors": len(scored) - n,
        "excluded_infra_errors": len(all_results) - len(scored),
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
    ap.add_argument("--no-think", action="store_true",
                    help="turn off Qwen3 reasoning (as in RL training), via the chat template")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    ap.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR",
                    help="continue a run: keep its finished questions, redo the missing and "
                         "server-error ones (same --data/--sample/--limit as the original run)")
    args = ap.parse_args()

    questions, db_root = DATASETS[args.data]
    examples = load_examples(questions, db_root, limit=args.limit)
    if args.sample and args.sample < len(examples):
        examples = random.Random(SAMPLE_SEED).sample(examples, args.sample)
    backend = (make_backend(args.backend, args.model, think=False) if args.no_think
               else make_backend(args.backend, args.model))

    subset = f"s{args.sample}" if args.sample else (f"n{args.limit}" if args.limit else "all")
    done: list[dict] = []
    if args.resume:
        run_dir = args.resume
        old = [json.loads(line) for line in (run_dir / "traces.jsonl").read_text().splitlines() if line]
        done = [r for r in old if not is_infra_error(r)]
        finished = {r["id"] for r in done}
        examples = [ex for ex in examples if ex.id not in finished]
        print(f"Resuming {run_dir}: {len(done)} finished, {len(examples)} to run")
    else:
        run_dir = (args.out / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.data}-{subset}_"
                              f"{args.model.replace('/', '_')}{'-nothink' if args.no_think else ''}")
        run_dir.mkdir(parents=True, exist_ok=True)
    total = len(done) + len(examples)
    print(f"Evaluating {backend.name} on {len(examples)} {args.data} questions -> {run_dir}")

    results = list(done)
    infra_in_a_row = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_one, backend, ex, args.max_turns) for ex in examples]
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            # Rewrite the whole file each time: it always holds the latest result per question.
            (run_dir / "traces.jsonl").write_text("".join(json.dumps(x) + "\n" for x in results))
            print(f"[{len(results):4d}/{total}] {'✓' if r['correct'] else '✗'} {r['stop']:13s} "
                  f"turns={r['turns']:2d}  {r['question'][:70]}", flush=True)
            infra_in_a_row = infra_in_a_row + 1 if is_infra_error(r) else 0
            if infra_in_a_row >= MAX_INFRA_ERRORS_IN_A_ROW:
                for f in futures:
                    f.cancel()
                print(f"\nSTOPPED: the model server is unreachable ({r['trace'][-1]['text']}).\n"
                      f"Fix the connection, then continue with:  --resume {run_dir}")
                break

    summary = {"backend": backend.name, "data": args.data, **summarise(results)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if summary["excluded_infra_errors"] or len(results) < total:
        raise SystemExit(f"Incomplete: {summary['excluded_infra_errors']} server errors, "
                         f"{total - len(results)} not run. Continue with --resume {run_dir}")


if __name__ == "__main__":
    main()
