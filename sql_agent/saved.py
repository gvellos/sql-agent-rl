"""Queries the user marked as correct, shown to the model as examples for similar questions.

The app keeps them per database (workspace.py). Before each question, the few saved questions that share the
most words with it, weighted by how rare each word is among the saved ones, go into the hint with their SQL:
the model then reuses what the user already checked (which rows are totals, how a date is written, which
table holds what) instead of working it out again. Nothing to download and no extra model: plain word overlap,
which is enough when the saved questions are about the same few tables.
"""

from __future__ import annotations

import math
import re
from collections import Counter

SHOWN = 3            # saved queries shown with a question
MAX_CHARS = 3000     # at most this much of the hint, so a few long queries can't crowd out the question
HEADER = "Queries the user checked as correct, for similar questions (adapt them to this question):"

STOP = frozenset(re.findall(r"\w+", """
a an the of in on at to for from by with and or is are was were be been do does did what which who whom whose
how that this these those it its there their than as into per each s
og i på af til for fra med en et den det de der som er var har hvad hvor hvilke hvilken hvem om ved
"""))


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if w not in STOP}


def key(question: str) -> str:
    """Two questions that differ only in case, spacing or punctuation are the same question."""
    return " ".join(re.findall(r"\w+", question.lower()))


def similar(question: str, saved: list[dict[str, str]], k: int = SHOWN) -> list[dict[str, str]]:
    """The k saved queries whose questions share the most (rare) words with this one; none that share none.
    Later saves win ties, as the user's latest correction is the one to follow."""
    bags = [words(s["question"]) for s in saved]
    df = Counter(w for bag in bags for w in bag)
    idf = {w: math.log(1 + len(saved) / n) for w, n in df.items()}
    asked = words(question)
    scored = []
    for i, bag in enumerate(bags):
        shared = sum(idf[w] for w in asked & bag)
        if shared > 0:
            scored.append((shared / math.sqrt(sum(idf[w] for w in bag)), i))
    return [saved[i] for _, i in sorted(scored, reverse=True)[:k]]


def as_hint(examples: list[dict[str, str]], max_chars: int = MAX_CHARS) -> str:
    """The examples as hint text, most similar first; any that would go past max_chars are left out."""
    parts: list[str] = []
    for ex in examples:
        part = f"Question: {ex['question'].strip()}\nSQL: {ex['sql'].strip()}"
        if len(HEADER) + sum(len(p) + 2 for p in parts) + len(part) + 2 <= max_chars:
            parts.append(part)
    return "\n\n".join([HEADER, *parts]) if parts else ""


def compose_hint(notes: str, evidence: str = "", examples: list[dict[str, str]] | None = None) -> str:
    """The model's hint, as the app builds it: the database's notes, this question's own hint, then saved
    queries for similar questions."""
    return "\n".join(t for t in (notes.strip(), evidence.strip(), as_hint(examples or [])) if t)
