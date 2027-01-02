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
import functools
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sql_agent.backends import make_backend
from sql_agent.data import Example, load_descriptions, load_examples
from sql_agent.db import reads_a_table
from sql_agent.env import SQLEnv
from sql_agent.executor import LocalExecutor
from sql_agent.profile import total_rows
from sql_agent.reward import GoldError, execution_match
from sql_agent.vote import RETRY_TEMPERATURE, ask

SAMPLE_SEED = 42
# The model server could not be reached (e.g. the SSH tunnel dropped). Such questions say
# nothing about the model: they are excluded from the scores and re-run by --resume.
INFRA_ERRORS = ("APIConnectionError", "APITimeoutError", "InternalServerError")
MAX_INFRA_ERRORS_IN_A_ROW = 5

DATASETS = {
    "toy": ("data/toy/questions.json", "data/toy/databases"),
    "bird": ("data/bird/dev/dev.json", "data/bird/dev/dev_databases"),
    # BIRD's revised dev set (2025-11-06): same databases, corrected questions, hints and SQL
    # public data imported like a user's own files, no hints (scripts/make_realworld.py)
    "realworld": ("data/realworld/questions.json", "data/realworld/databases"),
    "realworld-notes": ("data/realworld/questions_notes.json", "data/realworld/databases"),   # + the owner's notes
    "realworld-autonotes": ("data/realworld/questions_autonotes.json", "data/realworld/databases"),   # + notes suggested from the data
    "realworld-bothnotes": ("data/realworld/questions_bothnotes.json", "data/realworld/databases"),   # + both
    # + saved queries: the right SQL of the other questions on the same database (sql_agent/saved.py)
    "realworld-saved": ("data/realworld/questions_saved.json", "data/realworld/databases"),
    "realworld-autosaved": ("data/realworld/questions_autosaved.json", "data/realworld/databases"),
    "realworld-bothsaved": ("data/realworld/questions_bothsaved.json", "data/realworld/databases"),
    # a fresh set, written before the suggested notes or any model saw its files (scripts/make_fresh.py)
    **{f"fresh{v}": (f"data/fresh/questions{v.replace('-', '_')}.json", "data/fresh/databases")
       for v in ("", "-notes", "-autonotes", "-bothnotes", "-saved", "-autosaved", "-bothsaved")},
    "bird-1106": ("data/bird/dev_20251106/dev.json", "data/bird/dev/dev_databases"),
}


@functools.cache
def totals_of(db_path: str) -> dict[str, dict[str, list[str]]]:
    """Total rows of each database, found once (profile.total_rows), for --totals."""
    ex = LocalExecutor(db_path)
    try:
        return total_rows(ex)
    finally:
        ex.close()


def is_infra_error(r: dict) -> bool:
    last = r.get("trace", [])[-1:]
    return (r.get("stop") == "error" and bool(last)
            and last[0].get("text", "").startswith(INFRA_ERRORS))


def evaluate_one(backend, ex: Example, max_turns: int, retry=None, attempts: int = 1, preload: bool = False,
                 describe: bool = False, strict: bool = False, totals: bool = False,
                 warn: bool = False) -> dict:
    descriptions = load_descriptions(ex.db_path) if describe else {}
    check = totals_of(str(ex.db_path)) if totals or warn else {}
    envs: list[SQLEnv] = []

    def make_env() -> SQLEnv:
        envs.append(SQLEnv(ex.db_path, reject_constants=strict, descriptions=descriptions,
                           check_totals=check if totals else {}, warn_totals=check if warn else {}))
        return envs[-1]

    try:
        t0 = time.monotonic()
        ep, vote, episodes = ask(backend, retry, make_env, ex.question, ex.evidence, attempts,
                                 max_turns=max_turns, preload=preload)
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
                "seconds": round(time.monotonic() - t0, 2), **ep.to_dict(),
                "typed_in": bool(ep.submitted_sql) and not reads_a_table(ep.submitted_sql),
                **({"totals_sent_back": sum(e.totals_sent_back for e in envs)} if totals else {}),
                **({"agree": vote.agree, "attempts": vote.attempts, "all_sql": [e.submitted_sql for e in episodes],
                    "input_tokens": sum(e.input_tokens for e in episodes),
                    "output_tokens": sum(e.output_tokens for e in episodes)} if attempts > 1 else {})}
    finally:
        for env in envs:
            env.close()


def summarise(all_results: list[dict]) -> dict:
    scored = [r for r in all_results if not is_infra_error(r)]
    results = [r for r in scored if not r.get("gold_error")]
    n = len(results)
    by_diff: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_diff[r["difficulty"]].append(r["correct"])
    by_agree: dict[int, list[bool]] = defaultdict(list)
    for r in results:
        if "agree" in r:
            by_agree[r["agree"]].append(r["correct"])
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
        # answers with the numbers typed in (SELECT 83.0 / 150): how many, and how many scored as correct
        "typed_in_answers": sum(r.get("typed_in", False) for r in results),
        "typed_in_correct": sum(r.get("typed_in", False) and r["correct"] for r in results),
        "totals_sent_back": sum(bool(r.get("totals_sent_back")) for r in results),
        # with --attempts: how often k attempts agreed, and how often the answer was then right
        **({"by_agreement": {str(k): {"share": round(len(v) / n, 4), "accuracy": round(sum(v) / len(v), 4)}
                             for k, v in sorted(by_agree.items(), reverse=True)}} if by_agree else {}),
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
    ap.add_argument("--preload", action="store_true",
                    help="start with every table already listed and described (openai backend)")
    ap.add_argument("--describe", action="store_true", help="show BIRD's column descriptions in describe_table")
    ap.add_argument("--strict", action="store_true", help="send back an answer with typed-in numbers once")
    ap.add_argument("--totals", action="store_true",
                    help="send back once an answer counting total rows with the rows they add up")
    ap.add_argument("--warn-totals", action="store_true",
                    help="also warn under run_sql results that count total rows with the rows they add up")
    ap.add_argument("--attempts", type=int, default=1, help="ask N times and vote on the result (openai backend)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    ap.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR",
                    help="continue a run: keep its finished questions, redo the missing and "
                         "server-error ones (same --data/--sample/--limit as the original run)")
    args = ap.parse_args()
    if args.backend != "openai" and (args.preload or args.attempts > 1):
        ap.error("--preload and --attempts need --backend openai")

    questions, db_root = DATASETS[args.data]
    examples = load_examples(questions, db_root, limit=args.limit)
    if args.sample and args.sample < len(examples):
        examples = random.Random(SAMPLE_SEED).sample(examples, args.sample)
    think = {"think": False} if args.no_think else {}
    backend = make_backend(args.backend, args.model, **think)
    retry = make_backend(args.backend, args.model, temperature=RETRY_TEMPERATURE, **think) if args.attempts > 1 else None
    # every option that changes the result is part of the run's name
    variant = "".join(["-nothink" * args.no_think, "-preload" * args.preload, "-describe" * args.describe,
                       "-strict" * args.strict, "-totals" * args.totals, "-warn" * args.warn_totals, f"-vote{args.attempts}" * (args.attempts > 1),
                       f"-turns{args.max_turns}" * (args.max_turns != 10)])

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
                              f"{args.model.replace('/', '_')}{variant}")
        run_dir.mkdir(parents=True, exist_ok=True)
    total = len(done) + len(examples)
    print(f"Evaluating {backend.name} on {len(examples)} {args.data} questions -> {run_dir}")

    results = list(done)
    infra_in_a_row = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_one, backend, ex, args.max_turns, retry, args.attempts, args.preload,
                               args.describe, args.strict, args.totals, args.warn_totals)
                   for ex in examples]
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

    summary = {"backend": backend.name + variant.removeprefix("-nothink"), "data": args.data, **summarise(results)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if summary["excluded_infra_errors"] or len(results) < total:
        raise SystemExit(f"Incomplete: {summary['excluded_infra_errors']} server errors, "
                         f"{total - len(results)} not run. Continue with --resume {run_dir}")


if __name__ == "__main__":
    main()
