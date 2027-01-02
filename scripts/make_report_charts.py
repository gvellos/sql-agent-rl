"""Draw the charts of docs/report.md as plain SVG (no plotting library), from the numbers in docs/results.md.

    python scripts/make_report_charts.py     # writes docs/bird-accuracy.svg, real-files.svg, agreement.svg
"""

from __future__ import annotations

from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3, in order


def svg(width: int, height: int, title: str, subtitle: str, body: list[str]) -> str:
    return "\n".join([
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{title}">'),
        f"<style>text {{ font-family: {FONT}; fill: {INK}; }} .t {{ font-size: 15px; font-weight: 600; }} "
        f".s, .tick {{ font-size: 12px; fill: {INK_2}; }} .l {{ font-size: 12.5px; }} .v {{ font-size: 12.5px; "
        "font-weight: 600; } .g { font-size: 12px; font-weight: 600; fill: " + INK_2 + "; }</style>",
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text class="t" x="20" y="28">{title}</text>',
        f'<text class="s" x="20" y="47">{subtitle}</text>',
        *body, "</svg>\n"])


def hbar(x0: float, y: float, w: float, h: float, color: str) -> str:
    """A bar anchored at x0, square at the baseline and rounded (4px) at the data end."""
    r = min(4, w / 2, h / 2)
    return (f'<path d="M{x0},{y} H{x0 + w - r} Q{x0 + w},{y} {x0 + w},{y + r} V{y + h - r} '
            f'Q{x0 + w},{y + h} {x0 + w - r},{y + h} H{x0} Z" fill="{color}"/>')


def bird_accuracy() -> str:
    rows = [   # (group, label, accuracy, colour); docs/results.md: GRPO training, gains without training, Qwen3.5-4B
        ("Qwen3-4B (base model of the training)", "untrained", 31.4, BLUE),
        (None, "+ GRPO (grpo-v3-binary, step 110)", 47.9, BLUE),
        (None, "+ GRPO, every table shown", 51.4, BLUE),
        (None, "+ GRPO, every table shown, 5 attempts", 56.0, BLUE),
        ("Qwen3-32B, 8× larger", "untrained, thinking on", 54.3, ORANGE),
        ("Qwen3.5-4B (newer base model, March 2026)", "untrained", 55.3, AQUA),
        (None, "every table shown", 58.3, AQUA),
        (None, "every table shown, 5 attempts", 63.9, AQUA),
    ]
    left, right, bar_h, gap, group_gap = 300, 60, 20, 8, 26
    width = 820
    scale = (width - left - right) / 70
    body, y = [], 78
    ticks_top = y - 8
    for group, label, acc, color in rows:
        if group:
            y += group_gap if y > 78 else 8
            body.append(f'<text class="g" x="20" y="{y + 2}">{group}</text>')
            y += 10
        body.append(f'<text class="l" x="32" y="{y + 14.5}">{label}</text>')
        body.append(hbar(left, y, acc * scale, bar_h, color))
        body.append(f'<text class="v" x="{left + acc * scale + 6}" y="{y + 14.5}">{acc:.1f}%</text>')
        y += bar_h + gap
    bottom = y + 2
    grid = []
    for t in range(0, 71, 10):
        x = left + t * scale
        grid.append(f'<line x1="{x}" y1="{ticks_top}" x2="{x}" y2="{bottom}" stroke="{GRID}"/>')
        grid.append(f'<text class="tick" x="{x}" y="{bottom + 16}" text-anchor="middle">{t}%</text>')
    height = int(bottom + 34)
    return svg(width, height, "BIRD dev: share of questions answered correctly",
               "1,533 questions on 11 databases never seen in training; agent with tools, thinking off unless noted",
               grid + body)


def real_files() -> str:
    steps = ["No help", "+ notes suggested from the data", "+ saved queries"]
    series = [   # docs/results.md: notes suggested from the data (97), saved queries, a fresh test (38)
        ("97 questions, 7 public files", [65 / 97, 78 / 97, 87 / 97], BLUE),
        ("38 fresh questions, 4 new files", [18 / 38, 24 / 38, 29 / 38], ORANGE),
    ]
    width, height = 820, 380
    left, right, top, bottom = 130, 230, 80, 320
    xs = [left + i * (width - left - right) / (len(steps) - 1) for i in range(len(steps))]

    def yv(p: float) -> float:
        return bottom - (p - 0.4) / 0.6 * (bottom - top)

    body = []
    for t in range(40, 101, 10):
        body.append(f'<line x1="{left - 30}" y1="{yv(t / 100)}" x2="{xs[-1] + 10}" y2="{yv(t / 100)}" stroke="{GRID}"/>')
        body.append(f'<text class="tick" x="{left - 40}" y="{yv(t / 100) + 4}" text-anchor="end">{t}%</text>')
    for x, s in zip(xs, steps, strict=True):
        body.append(f'<text class="tick" x="{x}" y="{bottom + 22}" text-anchor="middle">{s}</text>')
    for name, values, color in series:
        pts = [(x, yv(v)) for x, v in zip(xs, values, strict=True)]
        body.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in pts)}" fill="none" stroke="{color}" '
                    'stroke-width="2"/>')
        for (x, y), v in zip(pts, values, strict=True):
            body.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
            body.append(f'<text class="v" x="{x}" y="{y - 11}" text-anchor="middle">{v * 100:.0f}%</text>')
        x, y = pts[-1]
        body.append(f'<text class="l" x="{x + 14}" y="{y + 4}">{name}</text>')
    return svg(width, height, "Your own files: context matters more than the model",
               "Qwen3.5-4B, schema shown, one attempt; each question gets the saved queries of other questions", body)


def agreement() -> str:
    rows = [("5 of 5", 47, 85), ("4 of 5", 16, 67), ("3 of 5", 15, 46), ("2 of 5", 11, 38), ("1 of 5", 9, 27),
            ("no answer", 2, 0)]   # docs/results.md: when to trust it (Qwen3.5-4B, schema shown, 5 attempts, BIRD dev)
    width, left, right, bar_h, gap = 820, 250, 60, 22, 10
    scale = (width - left - right) / 100
    body, y = ['<text class="g" x="20" y="74">Attempts that agree</text>',
               f'<text class="g" x="{left}" y="74">Answer is right</text>'], 86
    for label, share, right_pct in rows:
        body.append(f'<text class="l" x="32" y="{y + 15.5}">{label}</text>')
        body.append(f'<text class="tick" x="{left - 14}" y="{y + 15.5}" text-anchor="end">{share}% of questions</text>')
        if right_pct:
            body.append(hbar(left, y, right_pct * scale, bar_h, BLUE))
        body.append(f'<text class="v" x="{left + right_pct * scale + 6}" y="{y + 15.5}">{right_pct}%</text>')
        y += bar_h + gap
    for t in range(0, 101, 25):
        x = left + t * scale
        body.insert(0, f'<line x1="{x}" y1="80" x2="{x}" y2="{y}" stroke="{GRID}"/>')
        body.append(f'<text class="tick" x="{x}" y="{y + 16}" text-anchor="middle">{t}%</text>')
    return svg(width, int(y + 34), "When the attempts agree, the answer is usually right",
               "Qwen3.5-4B asked 5 times per question, schema shown, BIRD dev (1,533 questions)", body)


def main() -> None:
    for name, chart in (("bird-accuracy", bird_accuracy), ("real-files", real_files), ("agreement", agreement)):
        (DOCS / f"{name}.svg").write_text(chart())
        print(DOCS / f"{name}.svg")


if __name__ == "__main__":
    main()
