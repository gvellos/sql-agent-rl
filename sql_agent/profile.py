"""Suggest notes for a database from its data: what a model can't tell from column names and three sample rows.

Only what the data shows, never a guess about meaning:
  - values that look like totals or groups, mixed in with the rows they add up (World, I alt, Region ...)
  - a code column that is empty for some rows, and which rows those are
  - the values of columns with only a few (codes such as 0/1 or C/Q/S)
  - one column per month, quarter or year
  - numbers kept as text ('45 år'), periods and timestamps kept as text
  - columns that are mostly empty
What the data can't tell (units, what a code means) is for the user to add before saving them as notes.
"""

from __future__ import annotations

import re
from collections import defaultdict

from .executor import Executor

MAX_TABLES = 30
MAX_COLUMNS = 80          # columns profiled per table
FEW_VALUES = 15           # a column with at most this many distinct values has them listed
MAX_CHARS = 1800          # the app's notes hold 2000 characters; leave room for the user's own
LIST_VALUES = 12          # values shown in a list

TOTAL = re.compile(r"(total|totals|grand total|all|overall|world|i alt|alle|samlet|hele landet|in total)\Z|"
                   r".* (i alt|total|totals)\Z", re.IGNORECASE)
LEVEL = re.compile(r"(region|county|province|landsdel|kommune|continent) ", re.IGNORECASE)
CODE = re.compile(r"[A-Z][A-Z0-9_]{1,9}\Z")
NUMBER_WITH_UNIT = re.compile(r"-?\d+(?:[.,]\d+)?\s?[^\d\s.,][^\d]{0,5}\Z")
PERIOD_NAME = re.compile(r"_?(\d{4})(M(0[1-9]|1[0-2])|K[1-4]|Q[1-4])?\Z")
YEAR_SUFFIX = re.compile(r"(.+?)_?((?:19|20)\d{2})\Z")
QUARTER = re.compile(r"\d{4}[KQ][1-4]\Z")
MONTH = re.compile(r"\d{4}M(0[1-9]|1[0-2])\Z")
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
ID = re.compile(r"(^|_)id$|[a-z]Id$|_?ID$|_key$|_code$", re.IGNORECASE)
YEAR = re.compile(r"(^|_)(year|years|aar|år)$", re.IGNORECASE)
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

# priority of each kind of note: lower comes first and is kept when the notes are too long
FILE, GROUPS, PERIODS, FORMAT, VALUES, EMPTY = range(6)


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def lit(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def listed(values: list, n: int = LIST_VALUES) -> str:
    shown = ", ".join(str(v) for v in values[:n])
    return shown + (f" … ({len(values)} in all)" if len(values) > n else "")


def period_columns(table: str, names: list[str]) -> tuple[list[tuple[int, str]], set[str]]:
    """Notes on columns that are one per period (_2025M03, 2024, generation_gwh_2019), and their names."""
    notes, used = [], set()
    plain = [n for n in names if PERIOD_NAME.match(n)]
    if len(plain) >= 3:
        m = PERIOD_NAME.match(plain[0])
        kind = "month" if "M" in plain[0] else "quarter" if re.search("[KQ]", plain[0]) else "year"
        example = plain[0]
        if kind == "month":
            meaning = f"{example} is {MONTHS[int(m.group(3)) - 1]} {m.group(1)}"
        elif kind == "quarter":
            meaning = f"{example} is quarter {example[-1]} of {m.group(1)}"
        else:
            meaning = f"{example} is the year {m.group(1)}"
        notes.append((PERIODS, (f"{table}: {plain[0]} … {plain[-1]} are one column per {kind} ({len(plain)} columns; "
                               f"{meaning}). A total over several needs them added together.")))
        used.update(plain)
    groups: dict[str, list[str]] = defaultdict(list)
    for n in names:
        if n not in used and (m := YEAR_SUFFIX.match(n)):
            groups[m.group(1)].append(n)
    for cols in groups.values():
        if len(cols) >= 3:
            notes.append((PERIODS, f"{table}: {cols[0]} … {cols[-1]} are one column per year."))
            used.update(cols)
    return notes, used


def numeric_columns(info, types: dict[str, str]) -> list[str]:
    """Columns of measures (not ids or years), to check that a 'total' row really is larger."""
    return [c.name for c in info.columns if ("INT" in types[c.name] or "REAL" in types[c.name])
            and not c.primary_key and not ID.search(c.name) and not YEAR.search(c.name)][:3]


def larger(ex: Executor, table: str, column: str, picked: list, measures: list[str], besides: list = ()) -> bool:
    """Do the rows with these values of `column` hold larger numbers than all the other rows (`besides` aside)?"""
    if not measures:
        return False
    values = ", ".join(lit(v) for v in picked)
    others = ", ".join(lit(v) for v in [*picked, *besides])
    for m in measures:
        r = ex.query(f"SELECT MAX(CASE WHEN {q(column)} IN ({values}) THEN {q(m)} END), "
                     f"MAX(CASE WHEN {q(column)} NOT IN ({others}) THEN {q(m)} END) FROM {q(table)}").rows[0]
        if r[0] is not None and r[1] is not None and r[0] > r[1]:
            return True
    return False


def totals_in(ex: Executor, table: str, column: str, strings: list[str], measures: list[str]
              ) -> tuple[list[str], dict[str, list[str]]]:
    """Values of a text column that hold totals of the other rows ('I alt', 'World'), and groups of values that add
    up others ('Region ...' by its first word). Only where their rows hold larger numbers than the rest."""
    totals = [v for v in strings if TOTAL.match(v.strip())]
    if not (totals and len(totals) <= 3 and larger(ex, table, column, totals, measures)):
        totals = []
    by_word: dict[str, list[str]] = defaultdict(list)
    for v in strings:
        if LEVEL.match(v):
            by_word[v.split()[0]].append(v)
    levels = {word: group for word, group in by_word.items()
              if 2 <= len(group) <= 30 and len(group) < len(strings) / 3
              and larger(ex, table, column, group, measures, totals)}
    return totals, levels


def total_rows(ex: Executor) -> dict[str, dict[str, list[str]]]:
    """{table: {column: values that hold totals or groups of the other rows}}, as the suggested notes find them."""
    out: dict[str, dict[str, list[str]]] = {}
    tables = ex.tables()
    for table in tables if len(tables) <= MAX_TABLES else []:
        info = ex.table_info(table)
        types = {c.name: (c.type or "").upper() for c in info.columns}
        _, periods = period_columns(table, [c.name for c in info.columns])
        measures = numeric_columns(info, types) or [p for p in periods if p in types][:3]
        for c in info.columns[:MAX_COLUMNS]:
            if c.name in periods or "INT" in types[c.name] or "REAL" in types[c.name]:
                continue
            strings = [r[0] for r in ex.query(f"SELECT DISTINCT {q(c.name)} FROM {q(table)} "
                                              f"WHERE typeof({q(c.name)}) = 'text'", keep=5000).rows]
            totals, levels = totals_in(ex, table, c.name, strings, measures)
            found = totals + [v for group in levels.values() for v in group]
            if found:
                out.setdefault(table, {})[c.name] = found
    return out


def profile_table(ex: Executor, table: str) -> list[tuple[int, str]]:
    info = ex.table_info(table)
    types = {c.name: (c.type or "").upper() for c in info.columns}
    rows = ex.query(f"SELECT COUNT(*) FROM {q(table)}").rows[0][0]
    if not rows:
        return []
    notes, periods = period_columns(table, [c.name for c in info.columns])
    rest = [c.name for c in info.columns if c.name not in periods][:MAX_COLUMNS]
    if not rest:
        return notes
    stats = ex.query("SELECT " + ", ".join(f"COUNT(DISTINCT {q(n)}), COUNT({q(n)})" for n in rest)
                     + f" FROM {q(table)}").rows[0]
    distinct = {n: stats[2 * i] for i, n in enumerate(rest)}
    filled = {n: stats[2 * i + 1] for i, n in enumerate(rest)}
    text = [n for n in rest if "INT" not in types[n] and "REAL" not in types[n]]
    measures = numeric_columns(info, types) or [p for p in periods if p in types][:3]
    # the column that names the rows, such as country or region: the text column with the most values that
    # still repeat (a unique id names nothing)
    label = max((n for n in text if FEW_VALUES < distinct[n] < filled[n]), key=lambda n: distinct[n], default=None)
    empty = []

    for n in rest:
        if not distinct[n]:
            continue
        few = distinct[n] <= FEW_VALUES
        repeats = few and distinct[n] <= rows / 3 and filled[n] >= rows * 0.7   # codes, not a short list of names
        values = [r[0] for r in ex.query(f"SELECT {q(n)} FROM {q(table)} WHERE {q(n)} IS NOT NULL "
                                         f"GROUP BY {q(n)} ORDER BY MIN(rowid)", keep=5000).rows]
        strings = [v for v in values if isinstance(v, str)]

        if n in text and strings:
            totals, levels = totals_in(ex, table, n, strings, measures)
            if totals:
                notes.append((GROUPS, (f"{table}.{n}: {listed([repr(v) for v in totals], 3)} "
                                      f"{'holds the total' if len(totals) == 1 else 'hold totals'} of the other "
                                      "rows: leave it out when adding up or ranking them, or use it alone.")))
            for word, group in levels.items():
                notes.append((GROUPS, (f"{table}.{n}: the {len(group)} values starting with '{word}' "
                                      f"({listed(group, 3)}) add up other rows of {n}; leave them out when "
                                      "adding up or ranking the rest, or use only them.")))
            if (n != label and label and filled[n] < rows and len(strings) == len(values) >= 3
                    and all(CODE.match(v) for v in strings)):
                groups = [r[0] for r in ex.query(f"SELECT DISTINCT {q(label)} FROM {q(table)} WHERE {q(n)} IS NULL "
                                                 f"AND {q(label)} IS NOT NULL", keep=200).rows]
                if 0 < len(groups) <= min(100, max(3, distinct[label] // 4)) \
                        and larger(ex, table, label, groups, measures):
                    notes.append((GROUPS, (f"{table}.{n} is empty for {len(groups)} values of {label}, such as "
                                          f"{listed(groups, 8)}: these look like groups or totals, not single "
                                          f"{label} values.")))
            units = [v for v in strings if v not in totals]
            if len(units) >= 3 and all(NUMBER_WITH_UNIT.match(v) for v in units):
                other = f"; text such as {totals[0]!r} gives 0" if totals else ""
                notes.append((FORMAT, (f"{table}.{n} is text such as {units[len(units) // 3]!r}: CAST({n} AS INTEGER) reads the "
                                      f"number{other}.")))
            elif all(QUARTER.match(v) for v in strings):
                notes.append((FORMAT, (f"{table}.{n} holds quarters as text, such as {strings[-1]} "
                                      f"(quarter {strings[-1][-1]} of {strings[-1][:4]}).")))
            elif all(MONTH.match(v) for v in strings):
                notes.append((FORMAT, f"{table}.{n} holds months as text, such as {strings[-1]}."))
            elif all(TIMESTAMP.match(v) for v in strings[:200]):
                notes.append((FORMAT, (f"{table}.{n} is a timestamp kept as text, such as {strings[0]}; "
                                      "compare with substr() or strftime().")))
            elif all(DATE.match(v) for v in strings[:200]):
                notes.append((FORMAT, (f"{table}.{n} is a date as text (YYYY-MM-DD), from {min(strings)} to "
                                      f"{max(strings)}; use date() or strftime().")))
            elif repeats and not ID.search(n):
                notes.append((VALUES, f"{table}.{n} is " + (f"always {values[0]!r}." if len(values) == 1
                                                             else f"one of: {listed(values)}.")))
        elif repeats and not ID.search(n) and all(isinstance(v, int) for v in values):
            kind = (f"always {values[0]}" if len(values) == 1 else "0 or 1" if set(values) == {0, 1}
                    else f"one of {listed(sorted(values))}")
            notes.append((VALUES, f"{table}.{n} is {kind}."))
        decimal = next((v for v in values if isinstance(v, float) and not v.is_integer()), None)
        if "year" in n.lower() and decimal is not None:
            notes.append((FORMAT, f"{table}.{n} has decimals, such as {decimal}."))
        if filled[n] <= rows * 0.7:
            empty.append(f"{n} ({100 - round(100 * filled[n] / rows)}%)")
    if empty:
        notes.append((EMPTY, f"{table}: mostly empty columns: {listed(empty, 8)}."))
    return notes


def suggest_notes(ex: Executor, from_import: list[str] | None = None, max_chars: int = MAX_CHARS) -> str:
    """Notes for the whole database, one per line, the most useful first, at most `max_chars` long.
    `from_import`: what the importer reported that the data no longer shows, such as title lines."""
    tables = ex.tables()
    notes = [(FILE, n) for n in from_import or []]
    if len(tables) <= MAX_TABLES:
        for t in tables:
            notes += profile_table(ex, t)
    out, size = [], 0
    for _, line in sorted(notes, key=lambda x: x[0]):
        if size + len(line) + 1 > max_chars:
            continue
        out.append(line)
        size += len(line) + 1
    order = {line: i for i, (_, line) in enumerate(notes)}   # kept notes in table order, as written
    return "\n".join(sorted(out, key=order.__getitem__))
