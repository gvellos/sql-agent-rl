"""Training report for a GRPO run: learning curves, trends and warning signs.

    python -m eval.report train grpo-v1                 # table + trends + warnings
    python -m eval.report train grpo-v1 --svg docs/training-grpo-v1.svg   # also a chart

Reads runs/train/<run>/metrics.jsonl (copied from the HPC by `scripts/hpc.sh fetch`).
Every step trains on different questions, so single steps are noisy: trends are judged on
10-step averages, comparing the first fifth of the run with the last fifth.
No plotting library is needed: the chart is written as a plain SVG file.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Callable
from pathlib import Path

TRAIN_DIR = Path("runs/train")
EVAL_DIR = Path("runs/eval")
WINDOW = 10
SPARK = "▁▂▃▄▅▆▇█"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def num(x: float) -> str:
    return f"{x:.2f}"


def whole(x: float) -> str:
    return f"{x:,.0f}"


# (metrics key, label, formatter, "good" direction: +1 up is good, -1 down is good, 0 neutral)
CURVES: list[tuple[str, str, Callable[[float], str], int]] = [
    ("accuracy", "Correct", pct, +1),
    ("submit_rate", "Submitted", pct, +1),
    ("turns", "Turns per episode", num, -1),
    ("gen_tokens", "Generated tokens per episode", whole, 0),
]


def find_train_run(query: str, root: Path = TRAIN_DIR) -> Path:
    runs = sorted(p.parent for p in root.glob("*/metrics.jsonl"))
    matches = [r for r in runs if query.lower() in r.name.lower()]
    if not matches:
        raise SystemExit(f"No training run matches '{query}' in {root}/. "
                         "Copy runs from the HPC with:  bash scripts/hpc.sh fetch\n  "
                         + "\n  ".join(r.name for r in runs))
    return matches[-1]


def load_metrics(run_dir: Path) -> list[dict]:
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    # A resumed run may repeat a step: keep the latest record of each.
    return sorted({r["step"]: r for r in rows}.values(), key=lambda r: r["step"])


def moving_average(xs: list[float], window: int = WINDOW) -> list[float]:
    """Trailing mean over up to `window` points (shorter at the start)."""
    out, total = [], 0.0
    for i, x in enumerate(xs):
        total += x
        if i >= window:
            total -= xs[i - window]
        out.append(total / min(i + 1, window))
    return out


def sparkline(xs: list[float], width: int = 40) -> str:
    if not xs:
        return ""
    step = max(1, len(xs) // width)
    pts = [statistics.fmean(xs[i:i + step]) for i in range(0, len(xs), step)]
    lo, hi = min(pts), max(pts)
    if hi - lo < 1e-12:
        return SPARK[3] * len(pts)
    return "".join(SPARK[round((p - lo) / (hi - lo) * (len(SPARK) - 1))] for p in pts)


def ends(xs: list[float]) -> tuple[float, float]:
    """Mean of the first and of the last fifth of the run (at least one step each)."""
    k = max(1, len(xs) // 5)
    return statistics.fmean(xs[:k]), statistics.fmean(xs[-k:])


def warnings(rows: list[dict]) -> list[str]:
    """Signs that training is not doing what we want (empty list = nothing suspicious)."""
    out: list[str] = []
    if len(rows) < 2 * WINDOW:
        out.append(f"Only {len(rows)} steps: too early to judge trends (wait for ~{2 * WINDOW}+).")
        return out
    col = {k: [r.get(k, 0) for r in rows] for k in rows[0]}
    acc0, acc1 = ends(col["accuracy"])
    rew0, rew1 = ends(col["reward"])
    sub0, sub1 = ends(col["submit_rate"])
    if rew1 - rew0 > 0.05 and acc1 - acc0 < 0.01:
        out.append("Reward rises but accuracy does not: the model may be farming the shaping terms "
                   "(submit bonus / fewer turns) instead of getting answers right.")
    if sub1 - sub0 > 0.1 and acc1 - acc0 < 0:
        out.append("Submits more but is right less often: possibly submitting too early.")
    signal = [r["groups_with_signal"] / max(r["groups"], 1) for r in rows]
    if ends(signal)[1] < 0.3:
        out.append("Few questions still give a learning signal (all attempts score the same): "
                   "the data is too easy or too hard for the model now.")
    tok0, tok1 = ends(col["gen_tokens"])
    if tok1 > 2 * tok0:
        out.append(f"Generated tokens per episode doubled ({tok0:.0f} -> {tok1:.0f}): watch for rambling.")
    elif tok1 < 0.5 * tok0:
        out.append(f"Generated tokens per episode halved ({tok0:.0f} -> {tok1:.0f}): watch for collapse.")
    gn = col["grad_norm"]
    median = statistics.median(gn) or 1e-9
    spikes = [r["step"] for r in rows if r["grad_norm"] > 5 * median]
    if spikes:
        out.append(f"Gradient-norm spikes (>5x median) at steps {spikes[:8]}.")
    if any(r["loss"] != r["loss"] for r in rows):
        out.append("NaN loss in the metrics.")
    ent = [r["entropy"] for r in rows if r.get("entropy")]
    if len(ent) >= 2 * WINDOW and ends(ent)[1] > 1.5 * ends(ent)[0]:
        out.append(f"Token entropy rose {ends(ent)[0]:.2f} -> {ends(ent)[1]:.2f}: outputs are getting more random.")
    for r in rows:
        if r.get("event"):
            out.append(f"Step {r['step']}: {r['event']}.")
    infra = sum(r.get("infra_errors", 0) for r in rows)
    if infra:
        out.append(f"{infra} episodes failed for server reasons (left out of training).")
    return out


def dev_checkpoints(run: str, eval_dir: Path = EVAL_DIR) -> list[dict]:
    """Dev-set evals of this run's checkpoints (models named <run>-step<N>, from `hpc.sh eval
    LORA=<run>`), newest eval per step. Step 0 is the untrained base model, evaluated the same
    way (thinking off) on the same questions."""
    pat = re.compile(rf"^{re.escape(run)}-step(\d+)")
    found: dict[int, dict] = {}
    subsets: set[str] = set()
    summaries = sorted(eval_dir.glob("*/summary.json"))
    for f in summaries:
        summ = json.loads(f.read_text())
        m = pat.match(summ.get("backend", "").split(":", 1)[-1])
        if m:
            found[int(m.group(1))] = {"step": int(m.group(1)), "dir": f.parent, **summ}
            subsets.add(f.parent.name.split("_")[1])          # e.g. "bird-s200"
    if found and 0 not in found:
        for f in summaries:   # the base model with thinking off, on the same questions
            summ = json.loads(f.read_text())
            name = f.parent.name
            if (summ.get("backend", "").endswith("(think=False)") and name.split("_")[1] in subsets
                    and "-step" not in name):
                found[0] = {"step": 0, "dir": f.parent, **summ}
    return [found[k] for k in sorted(found)]


def render_text(run_dir: Path, rows: list[dict], eval_dir: Path = EVAL_DIR) -> str:
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    total = cfg.get("steps", "?")
    lines = [f"Training run {run_dir.name}: {len(rows)}/{total} steps"]
    if cfg:
        lines.append(f"  {cfg.get('model')}, {cfg.get('questions_per_step')} questions x "
                     f"{cfg.get('group_size')} attempts per step, lr {cfg.get('lr')}, "
                     f"LoRA r={cfg.get('lora_r')}, KL {cfg.get('kl')}"
                     + (f" (target {cfg['kl_target']})" if cfg.get("kl_target") else "")
                     + (f", advantage norm {cfg['adv_norm']}" if cfg.get("adv_norm") else "")
                     + f", thinking {'on' if cfg.get('think') else 'off'}")
    if not rows:
        return "\n".join(lines + ["  (no steps logged yet)"])
    step_s = [r["step_s"] for r in rows]
    if isinstance(total, int) and len(rows) < total:
        eta_h = statistics.fmean(step_s[-WINDOW:]) * (total - rows[-1]["step"]) / 3600
        lines.append(f"  {statistics.fmean(step_s):.0f} s per step; about {eta_h:.1f} h to go")
    lines.append("")

    # Trends: first fifth vs last fifth of the run, plus a sparkline of the 10-step average.
    lines.append(f"{'':30s}{'start':>9s}{'now':>9s}{'change':>10s}   10-step average over the run")
    for key, label, fmt, good in [("reward", "Reward", num, +1), *CURVES]:
        xs = [r[key] for r in rows]
        a, b = ends(xs)
        delta = b - a
        sign = "+" if delta >= 0 else "-"
        change = (f"{sign}{abs(delta) * 100:.1f} pt" if fmt is pct else f"{sign}{fmt(abs(delta))}")
        verdict = ""
        if good and abs(delta) > 1e-9 and len(rows) >= 2 * WINDOW:
            verdict = " ✓" if (delta > 0) == (good > 0) else " ✗"
        lines.append(f"  {label:28s}{fmt(a):>9s}{fmt(b):>9s}{change:>10s}{verdict:2s} "
                     f"{sparkline(moving_average(xs))}")

    # Averages per block of 10 steps.
    lines.append("")
    lines.append(f"  {'steps':>9s}  {'reward':>7s}  {'correct':>8s}  {'submit':>7s}  {'turns':>5s}  "
                 f"{'tokens':>6s}  {'signal':>6s}  {'grad':>6s}  {'entropy':>7s}  {'s/step':>6s}")
    for i in range(0, len(rows), WINDOW):
        blk = rows[i:i + WINDOW]

        def m(k, blk=blk):
            return statistics.fmean(r.get(k, 0) for r in blk)

        sig = statistics.fmean(r["groups_with_signal"] / max(r["groups"], 1) for r in blk)
        lines.append(f"  {blk[0]['step']:>4d}-{blk[-1]['step']:<4d}  {m('reward'):7.3f}  {pct(m('accuracy')):>8s}  "
                     f"{pct(m('submit_rate')):>7s}  {m('turns'):5.2f}  {m('gen_tokens'):6.0f}  "
                     f"{pct(sig):>6s}  {m('grad_norm'):6.3f}  "
                     + (f"{m('entropy'):7.3f}" if "entropy" in blk[0] else f"{'-':>7s}")
                     + f"  {m('step_s'):6.0f}")

    dev = dev_checkpoints(run_dir.name, eval_dir)
    lines.append("")
    if dev:
        best = max(dev, key=lambda d: d["execution_accuracy"])
        lines.append(f"Dev accuracy of the checkpoints (BIRD dev, the same {dev[0]['n']} questions, thinking off):")
        lines.append(f"  {'step':>5s}  {'accuracy':>14s}  {'submit':>7s}  {'turns':>5s}  {'tokens/q':>8s}")
        for d in dev:
            acc, n = d["execution_accuracy"], d["n"]
            ci = 1.96 * math.sqrt(acc * (1 - acc) / n) if n else 0
            mark = "  <- best" if d is best and len(dev) > 1 else ""
            lines.append(f"  {d['step']:>5d}  {pct(acc):>7s} ±{ci * 100:4.1f}  {pct(d['submit_rate']):>7s}  "
                         f"{d['avg_turns']:5.2f}  {d['avg_input_tokens'] + d['avg_output_tokens']:8,d}{mark}")
        if len(dev) > 1:
            lines.append(f"  Change from step {dev[0]['step']} to {dev[-1]['step']}: "
                         f"{(dev[-1]['execution_accuracy'] - dev[0]['execution_accuracy']) * 100:+.1f} points "
                         "(differences under ~±7 points on 200 questions are within noise)")
    else:
        lines.append("No dev evals of the checkpoints yet. Run:\n"
                     f"  LORA={run_dir.name} NO_THINK=1 DATA=bird SAMPLE=200 bash scripts/hpc.sh eval")
    warns = warnings(rows)
    lines.append("")
    lines += ["Warnings:"] + [f"  ! {w}" for w in warns] if warns else ["No warning signs."]
    lines.append("")
    lines.append("Note: the curves above are on training questions (a new set each step); "
                 "the dev table is the real test.")
    return "\n".join(lines)


# ---------------------------------------------------------------- SVG chart

SVG_STYLE = """
  .surface { fill: #fcfcfb; }
  .title { fill: #0b0b0b; font: 600 15px system-ui, -apple-system, sans-serif; }
  .subtitle, .tick, .endlabel-sub { fill: #52514e; font: 12px system-ui, -apple-system, sans-serif; }
  .panel-title { fill: #0b0b0b; font: 600 13px system-ui, -apple-system, sans-serif; }
  .endlabel { fill: #0b0b0b; font: 600 12px system-ui, -apple-system, sans-serif; }
  .grid { stroke: #e7e6e2; stroke-width: 1; }
  .raw { stroke: #2a78d6; stroke-opacity: 0.28; stroke-width: 1; fill: none; }
  .avg { stroke: #2a78d6; stroke-width: 2; fill: none; stroke-linejoin: round; stroke-linecap: round; }
  .dot { fill: #2a78d6; stroke: #fcfcfb; stroke-width: 2; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; }
    .title, .panel-title, .endlabel { fill: #f0efec; }
    .subtitle, .tick, .endlabel-sub { fill: #c3c2b7; }
    .grid { stroke: #3a3936; }
    .raw { stroke: #3987e5; }
    .avg { stroke: #3987e5; }
    .dot { fill: #3987e5; stroke: #1a1a19; }
  }
"""


def nice_ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    """About n round tick values covering [lo, hi]."""
    if hi - lo < 1e-12:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t <= hi + step * 0.5:
        ticks.append(round(t, 10))
        t += step
    return ticks


def _panel(x0: float, y0: float, w: float, h: float, steps: list[int], xs: list[float],
           title: str, fmt: Callable[[float], str], is_pct: bool, smooth: bool = True,
           from_zero: bool = False) -> list[str]:
    """One small-multiple panel. smooth=True: faint per-step line + 10-step average;
    smooth=False: the values themselves, with a marker on each point (e.g. evaluated checkpoints)."""
    out = [f'<text class="panel-title" x="{x0}" y="{y0 - 22}">{title}</text>']
    avg = moving_average(xs) if smooth else list(xs)
    lo, hi = min(xs), max(xs)
    if is_pct:
        lo, hi = max(0.0, lo), min(1.0, hi)
    if from_zero:   # small (noisy) differences should look small
        lo = 0.0
    ticks = nice_ticks(lo, hi)
    lo, hi = ticks[0], ticks[-1]
    left = 44   # room for tick labels
    pw, ph = w - left - 56, h   # right margin for the end label
    s0, s1 = steps[0], max(steps[-1], steps[0] + 1)

    def px(s):
        return x0 + left + (s - s0) / (s1 - s0) * pw

    def py(v):
        return y0 + ph - (v - lo) / (hi - lo) * ph

    for t in ticks:
        y = py(t)
        out.append(f'<line class="grid" x1="{x0 + left}" x2="{x0 + left + pw}" y1="{y:.1f}" y2="{y:.1f}"/>')
        label = f"{t * 100:.0f}%" if is_pct else (f"{t:,.0f}" if abs(t) >= 10 else f"{t:g}")
        out.append(f'<text class="tick" x="{x0 + left - 6}" y="{y + 4:.1f}" text-anchor="end">{label}</text>')
    for s in (s0, s1):
        out.append(f'<text class="tick" x="{px(s):.1f}" y="{y0 + ph + 18}" text-anchor="middle">{s}</text>')
    out.append(f'<text class="tick" x="{x0 + left + pw / 2:.1f}" y="{y0 + ph + 18}" '
               f'text-anchor="middle">step</text>')

    def path(vals):
        return " ".join(f"{'M' if i == 0 else 'L'}{px(s):.1f},{py(v):.1f}" for i, (s, v) in enumerate(zip(steps, vals)))

    what = f"{WINDOW}-step average" if smooth else "evaluated"
    if smooth:
        out.append(f'<path class="raw" d="{path(xs)}"><title>{title}, per step</title></path>')
    out.append(f'<path class="avg" d="{path(avg)}"><title>{title}, {what}</title></path>')
    if not smooth:
        for st, v in zip(steps[:-1], avg[:-1], strict=True):
            out.append(f'<circle class="dot" cx="{px(st):.1f}" cy="{py(v):.1f}" r="4">'
                       f'<title>step {st}: {fmt(v)}</title></circle>')
    ex, ey = px(steps[-1]), py(avg[-1])
    out.append(f'<circle class="dot" cx="{ex:.1f}" cy="{ey:.1f}" r="4"><title>step {steps[-1]}: '
               f'{fmt(avg[-1])} ({what})</title></circle>')
    out.append(f'<text class="endlabel" x="{ex + 9:.1f}" y="{ey + 4:.1f}">{fmt(avg[-1])}</text>')
    return out


def render_svg(run_dir: Path, rows: list[dict], eval_dir: Path = EVAL_DIR) -> str:
    width, panel_w, panel_h = 880, 400, 150   # 20 + 400 + 40 + 400 + 20 = 880
    gap_x, top, row_gap = 40, 104, 236
    steps = [r["step"] for r in rows]
    dev = dev_checkpoints(run_dir.name, eval_dir)
    n_rows = 3 if len(dev) > 1 else 2          # third row: dev accuracy of the checkpoints
    height = top + n_rows * row_gap - 30
    parts = [(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="GRPO training curves for {run_dir.name}">'),
             f"<style>{SVG_STYLE}</style>",
             '<rect class="surface" width="100%" height="100%" rx="8"/>',
             f'<text class="title" x="20" y="30">GRPO training: {run_dir.name}</text>',
             (f'<text class="subtitle" x="20" y="50">Training questions (a new set each step). '
             f'Thin line: per step; bold line: {WINDOW}-step average, last value labelled.</text>')]
    for i, (key, label, fmt, _) in enumerate(CURVES):
        col, row = i % 2, i // 2
        x0 = 20 + col * (panel_w + gap_x)
        y0 = top + row * row_gap
        parts += _panel(x0, y0, panel_w, panel_h, steps, [r[key] for r in rows], label, fmt, fmt is pct)
    if n_rows == 3:
        parts += _panel(20, top + 2 * row_gap, 2 * panel_w + gap_x, panel_h,
                        [d["step"] for d in dev], [d["execution_accuracy"] for d in dev],
                        f"Dev accuracy of the checkpoints (BIRD dev, {dev[0]['n']} questions, thinking off)",
                        pct, True, smooth=False, from_zero=True)
    parts.append("</svg>")
    return "\n".join(parts)


def cmd_train(query: str, svg: Path | None = None, root: Path = TRAIN_DIR) -> None:
    run_dir = find_train_run(query, root)
    rows = load_metrics(run_dir)
    print(render_text(run_dir, rows))
    if svg and rows:
        svg.parent.mkdir(parents=True, exist_ok=True)
        svg.write_text(render_svg(run_dir, rows))
        print(f"\nChart written to {svg}")
