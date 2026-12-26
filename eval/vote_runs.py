"""What voting would give, from finished runs: no GPU needed.

    python -m eval.vote_runs <run> <run> <run> ... [--without <run>]

Each run (any unique part of its folder name) is one voter. The result most runs agree on wins, as in
sql_agent/vote.py; on a tie, the run named first. Prints the accuracy, and how often an answer is
right for each level of agreement. --without leaves out the questions of another run, e.g. the 200
used to choose the checkpoints. The voters are different checkpoints, so this estimates, but does not
measure, what several attempts of one model give (run_eval --attempts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from eval.failures import result
from eval.run_eval import DATASETS


def load(name: str, runs_dir: Path) -> dict[str, dict]:
    found = [d for d in runs_dir.iterdir() if name in d.name and (d / "traces.jsonl").is_file()]
    if len(found) != 1:
        raise SystemExit(f"'{name}' matches {len(found)} runs in {runs_dir}; name exactly one.")
    return {r["id"]: r for r in map(json.loads, (found[0] / "traces.jsonl").read_text().splitlines())}


def tally(keys: list, correct: list[bool]) -> tuple[bool, int]:
    """(is the winning answer correct, how many voters gave it); keys: each voter's result or None."""
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return False, 0
    top = max(counts.values())
    return correct[next(i for i, k in enumerate(keys) if k is not None and counts[k] == top)], top


def key(job: tuple[str, str]) -> str | None:
    """The same text for equal results in every worker process (hash() and the order of a set are not)."""
    r = result(*job)
    return None if r is None else hashlib.sha256(repr((r[0], sorted(map(repr, r[1])))).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--without", default=None, metavar="RUN")
    ap.add_argument("--data", choices=list(DATASETS), default="bird")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/eval"))
    args = ap.parse_args()
    voters = [load(r, args.runs_dir) for r in args.runs]
    skip = set(load(args.without, args.runs_dir)) if args.without else set()
    ids = [i for i, r in voters[0].items() if i not in skip and not r["gold_error"] and all(i in v for v in voters)]

    root = Path(DATASETS[args.data][1])
    jobs = [(str(root / v[i]["db_id"] / f"{v[i]['db_id']}.sqlite"), v[i]["submitted_sql"])
            for i in ids for v in voters if v[i]["submitted_sql"]]
    jobs = list(dict.fromkeys(jobs))
    with ProcessPoolExecutor() as pool:
        keys = dict(zip(jobs, pool.map(key, jobs, chunksize=8), strict=True))

    levels: dict[int, list[bool]] = defaultdict(list)
    for i in ids:
        db = voters[0][i]["db_id"]
        path = str(root / db / f"{db}.sqlite")
        ok, agree = tally([keys.get((path, v[i]["submitted_sql"])) for v in voters], [v[i]["correct"] for v in voters])
        levels[agree].append(ok)
    n = len(ids)
    print(f"{n} questions, {len(voters)} voters")
    for name, v in zip(args.runs, voters, strict=True):
        print(f"  {name:40s} {100 * sum(v[i]['correct'] for i in ids) / n:.1f}%")
    print(f"  {'vote':40s} {100 * sum(map(sum, levels.values())) / n:.1f}%\n")
    for agree, oks in sorted(levels.items(), reverse=True):
        print(f"  {agree} of {len(voters)} agree: {100 * len(oks) / n:4.1f}% of questions, {100 * sum(oks) / len(oks):3.0f}% correct")


if __name__ == "__main__":
    main()
