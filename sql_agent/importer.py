"""Turn a user's own file (CSV, Excel, SQLite) into a SQLite database the agent can query.

The model was trained on SQLite with clean types, so most of the work is getting there without
changing what the data means:
  - numbers become INTEGER / REAL, except codes such as zip codes with leading zeros
  - decimal commas ("1.234,50") are understood when the whole column is written that way
  - dates become YYYY-MM-DD, the only form SQLite's date functions read; when a column fits both
    day-first and month-first (03/04/2025), it is left as it is and reported, never guessed
  - spreadsheets laid out for reading, as statistics offices publish them: title lines above the
    header are skipped (and reported), and a row label written once for a group of rows is repeated
Everything that was changed or left open is returned as a note for the user.
"""

from __future__ import annotations

import csv
import io
import itertools
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

SQLITE_MAGIC = b"SQLite format 3\x00"
CSV_SUFFIXES = {".csv", ".tsv", ".txt"}
EXCEL_SUFFIXES = {".xlsx", ".xlsm"}
SQLITE_SUFFIXES = {".sqlite", ".sqlite3", ".db"}
SUFFIXES = CSV_SUFFIXES | EXCEL_SUFFIXES | SQLITE_SUFFIXES
MAX_COLUMNS = 500

INT = re.compile(r"[+-]?(0|[1-9]\d{0,17})\Z")          # no leading zeros: 02800 is a code
REAL = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?\Z")
CODE = re.compile(r"[+-]?0\d|\+?\d{16,}\Z")             # leading zero, or too long for a float
COMMA_DECIMAL = re.compile(r"[+-]?(\d{1,3}(\.\d{3})+|\d+)(,\d+)?\Z")      # 1.234,50
COMMA_THOUSANDS = re.compile(r"[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?\Z")    # 1,234.50
DOT_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2}\.\d{3}\Z")                  # 1.234: either way
WITH_UNIT = re.compile(r"[^\d\s+-]{0,4}\s?[+-]?\d[\d.,]*\s?[^\d\s]{0,4}\Z")  # $1,200  45%  300 kr.
MISSING = {"na", "n/a", "nan", "null", "none", "-", "--", "?", "..", "...", "…", ":"}   # ".." Statistics Denmark, ":" Eurostat
HEADER_SEARCH_ROWS = 30   # title lines above the header are looked for in this many rows
DATE_FORMATS = {"day first": ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"), "month first": ("%m/%d/%Y", "%m-%d-%Y"),
                "year first": ("%Y/%m/%d", "%Y.%m.%d")}


class ImportFileError(Exception):
    """The file can't be imported; the message is for the user."""


def identifier(text: str, fallback: str) -> str:
    """A name that needs no quoting in SQL: 'Unit price (DKK)' -> 'Unit_price_DKK'."""
    name = re.sub(r"\W+", "_", text.strip()).strip("_")
    if not name:
        return fallback
    return f"_{name}" if name[0].isdigit() else name


def unique(names: list[str]) -> list[str]:
    """SQLite column names ignore case, so 'Name' and 'name' need different names."""
    seen: set[str] = set()
    out = []
    for n in names:
        candidate, i = n, 2
        while candidate.lower() in seen:
            candidate, i = f"{n}_{i}", i + 1
        seen.add(candidate.lower())
        out.append(candidate)
    return out


def date_format(values: list[str]) -> tuple[str | None, bool]:
    """(strptime format that reads every value, False), or (None, True) if two orders both fit."""
    fits = []
    for order, formats in DATE_FORMATS.items():
        for f in formats:
            try:
                for v in values:
                    datetime.strptime(v, f)
            except ValueError:
                continue
            fits.append((order, f))
    # two orders that give the same dates (01/01/2025, 02/02/2025) are no problem
    if len({tuple(datetime.strptime(v, f) for v in values) for _, f in fits}) > 1:
        return None, True
    return (fits[0][1], False) if fits else (None, False)


def numbers(name: str, present: list[str]) -> tuple[str, Any, str | None] | None:
    """(SQLite type, function str -> number, note) if every value is a number; type TEXT if they
    are numbers that can be read in two ways; None if they are not numbers."""
    if all(INT.match(v) for v in present):
        return "INTEGER", int, None
    if any(CODE.match(v) and "." not in v and "," not in v for v in present):
        return None
    if all(REAL.match(v) for v in present):
        dotted = [v for v in present if "." in v]
        note = (f"{name}: {dotted[0]} was read as a decimal number. If the dot separates thousands, "
                "remove the dots and import again.") if dotted and all(DOT_THOUSANDS.match(v) for v in dotted) else None
        return "REAL", float, note
    decimal = all(COMMA_DECIMAL.match(v) for v in present)
    thousands = all(COMMA_THOUSANDS.match(v) for v in present)
    example = next((v for v in present if "," in v), present[0])
    if decimal and thousands:
        return "TEXT", None, (f"{name}: {example} could be a decimal or a thousands comma, so the column was left as "
                              "text and can't be summed. Save the numbers without separators and import again.")
    if decimal:
        return ("REAL", lambda v: float(v.replace(".", "").replace(",", ".")),
                f"{name}: read as numbers with a decimal comma ({example}).")
    if thousands:
        return "REAL", lambda v: float(v.replace(",", "")), f"{name}: commas read as thousands separators ({example})."
    return None


def convert_column(name: str, values: list[str | None]) -> tuple[str, list[Any], str | None]:
    """(SQLite type, converted values, note for the user or None)."""
    known = [v for v in values if v is not None]
    present = [v for v in known if v.lower() not in MISSING]
    if not present:
        return "TEXT", values, None

    def apply(fn) -> list[Any]:   # "NA" counts as missing only in a column that is otherwise numbers or dates
        return [None if v is None or v.lower() in MISSING else fn(v) for v in values]

    if (num := numbers(name, present)) is not None:
        sql_type, fn, note = num
        return sql_type, (apply(fn) if fn else values), note
    if 8 <= len(present[0]) <= 10:
        distinct = list(dict.fromkeys(present))
        fmt, ambiguous = date_format(distinct)
        if ambiguous:
            return "TEXT", values, (f"{name}: {present[0]} could be day-first or month-first, so the dates were left "
                                    "as text. Save them as YYYY-MM-DD and import again to ask about dates.")
        if fmt:
            iso = {v: datetime.strptime(v, fmt).date().isoformat() for v in distinct}
            return "TEXT", apply(iso.__getitem__), f"{name}: dates rewritten as YYYY-MM-DD."
    if all(WITH_UNIT.match(v) and re.search(r"[^\d.,+-]", v) and not v[0].isalpha() for v in present):
        return "TEXT", values, (f"{name}: {present[0]} looks like a number with a unit, so it was left as text and "
                                "can't be summed. Remove the unit and import again if you need totals.")
    return "TEXT", values, None


def width(row: list[str | None]) -> int:
    return max((i + 1 for i, v in enumerate(row) if v is not None), default=0)


def find_header(rows: Iterator[list[str | None]]) -> tuple[list[str | None] | None, list[str], Iterator]:
    """(header, title lines above it, the rows after it). The header is the first row at least half as wide
    as the widest of the first rows: a title such as 'Population by region, 1 January' fills one cell."""
    first = [r for _, r in zip(range(HEADER_SEARCH_ROWS), rows)]
    filled = [r for r in first if width(r)]
    if not filled:
        return None, [], iter(())
    widest = max(width(r) for r in filled)
    enough = widest if widest <= 2 else max(2, (widest + 1) // 2)
    at = next(i for i, r in enumerate(first) if width(r) >= enough)
    titles = [" ".join(v for v in r if v) for r in first[:at] if width(r)]
    return first[at], titles, itertools.chain(first[at + 1:], rows)


def fill_down(header: list[str | None], rows: Iterator[list[str | None]]) -> tuple[Iterator, int]:
    """In a layout such as | Region | Sex | 2024 | 2025 |, the leading columns without a name hold row
    labels, written once per group of rows. Repeat each label down its group. Returns (rows, columns filled)."""
    labels = next((i for i, h in enumerate(header) if h is not None), 0)
    if labels == 0 or labels == len(header):
        return rows, 0

    def filled() -> Iterator[list[str | None]]:
        above: list[str | None] = [None] * labels
        for row in rows:
            if any(v is not None for v in row[labels:]):
                row = [v if v is not None else above[i] for i, v in enumerate(row[:labels])] + list(row[labels:])
                above = row[:labels]
            yield row
    return filled(), labels


def write_table(conn: sqlite3.Connection, table: str, rows: Iterator[list[str | None]], source: str) -> list[str]:
    """Create (or replace) `table` from rows, the first filled one being the header unless title lines
    come first (see find_header). Returns notes."""
    header, titles, rows = find_header(rows)
    if header is None:
        raise ImportFileError(f"{source} is empty.")
    while header and not header[-1]:                # trailing separators
        header = header[:-1]
    rows, labels = fill_down(header, rows)
    if len(header) > MAX_COLUMNS:
        raise ImportFileError(f"{source} has {len(header)} columns; the limit is {MAX_COLUMNS}.")
    names = unique([identifier(h or "", f"column_{i}") for i, h in enumerate(header, 1)])

    columns: list[list[str | None]] = [[] for _ in names]
    for n, row in enumerate(rows, 2):
        if not any(v is not None for v in row):
            continue
        if any(v is not None for v in row[len(names):]):
            raise ImportFileError(f"{source}, row {n}: {len(row)} values but the header has {len(names)} columns.")
        for i, col in enumerate(columns):
            col.append(row[i] if i < len(row) else None)

    notes, types, converted = [], [], []
    for name, col in zip(names, columns, strict=True):
        sql_type, values, note = convert_column(name, col)
        types.append(sql_type)
        converted.append(values)
        if note:
            notes.append(f"{table}.{note}")
    conn.execute(f'DROP TABLE IF EXISTS "{table}"')
    conn.execute(f'CREATE TABLE "{table}" (' + ", ".join(f'"{n}" {t}' for n, t in zip(names, types, strict=True)) + ")")
    conn.executemany(f'INSERT INTO "{table}" VALUES ({", ".join("?" * len(names))})', zip(*converted, strict=True))
    if titles:
        notes.insert(0, f"{table}: skipped {len(titles)} line{'s' if len(titles) > 1 else ''} above the header: "
                        + "; ".join(f"'{t[:120]}'" for t in titles) + ".")
    if labels:
        notes.append(f"{table}: {', '.join(names[:labels])} had no name and held row labels written once per group; "
                     "each label was repeated down its group. Rename them in a note, e.g. 'column_1 is the region'.")
    return [f"{table}: {len(columns[0]):,} rows, {len(names)} columns.", *notes]


def clean(v: str) -> str | None:
    v = v.replace("\xa0", " ").strip()
    return v or None


def read_csv(path: Path) -> Iterator[list[str | None]]:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")   # Excel's "CSV" on Windows
    if "\x00" in text:
        raise ImportFileError(f"{path.name} is not a text file.")
    lines = [ln for ln in text.splitlines()[:50] if ln.strip()]
    # The separator that splits the most of the first lines into the same number (> 1) of columns; not just
    # the first line, which may be a title such as "Sales by region, 2025".
    best, best_score = ",", (0, 0)
    for d in (",", ";", "\t", "|"):
        widths = Counter(n for n in (len(r) for r in csv.reader(lines, delimiter=d)) if n > 1)
        if widths and (score := max((count, n) for n, count in widths.items())) > best_score:
            best, best_score = d, score
    try:
        for row in csv.reader(io.StringIO(text, newline=""), delimiter=best):
            yield [clean(v) for v in row]
    except csv.Error as e:
        raise ImportFileError(f"{path.name}: {e}") from e


def excel_cell(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, datetime):
        return v.date().isoformat() if v.time() == time() else v.isoformat(sep=" ", timespec="seconds")
    if isinstance(v, date | time):
        return v.isoformat()
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    return clean(str(v))


def read_excel(path: Path) -> Iterable[tuple[str, Iterator[list[str | None]]]]:
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise ImportFileError("Reading Excel files needs openpyxl: pip install openpyxl") from e
    # opened as a stream: openpyxl refuses a path without .xlsx, such as the app's upload in a temporary file
    handle = path.open("rb")
    try:
        book = load_workbook(handle, read_only=True, data_only=True)
    except Exception as e:
        handle.close()
        raise ImportFileError(f"{path.name} can't be read as an Excel file.") from e
    try:
        for sheet in book.worksheets:
            rows = ([excel_cell(v) for v in row] for row in sheet.iter_rows(values_only=True))
            first = next((r for r in rows if any(r)), None)
            if first is not None:   # skip empty sheets
                yield sheet.title, iter([first, *rows])
    finally:
        book.close()
        handle.close()


def import_file(source: Path, target: Path, filename: str | None = None) -> list[str]:
    """Add `source` to the SQLite file `target` (created if missing) and return notes for the user.

    A CSV or Excel sheet becomes one table, replacing a table of the same name. A SQLite file
    becomes the whole database. `target` is only touched if everything worked, so pass a copy."""
    name = Path(filename or source.name)
    suffix = name.suffix.lower()
    if suffix not in SUFFIXES:
        raise ImportFileError(f"'{name.name}' is not a supported file. Use CSV, TSV, Excel (.xlsx) or SQLite.")

    if suffix in SQLITE_SUFFIXES:
        with source.open("rb") as f:
            if f.read(16) != SQLITE_MAGIC:
                raise ImportFileError(f"{name.name} is not a SQLite database.")
        target.write_bytes(source.read_bytes())
        conn = sqlite3.connect(target)
        try:
            conn.execute("PRAGMA journal_mode = DELETE")   # a WAL database can't be opened read-only
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
                      if not r[0].startswith("sqlite_")]
        except sqlite3.Error as e:
            raise ImportFileError(f"{name.name} can't be opened: {e}") from e
        finally:
            conn.close()
        if not tables:
            raise ImportFileError(f"{name.name} has no tables.")
        return [f"{len(tables)} table{'s' if len(tables) != 1 else ''}: {', '.join(tables[:10])}."]

    conn = sqlite3.connect(target)
    try:
        if suffix in CSV_SUFFIXES:
            notes = write_table(conn, identifier(name.stem, "data"), read_csv(source), name.name)
        else:
            notes, used = [], []
            for title, rows in read_excel(source):
                # a lone "Sheet1" says nothing: use the file's name
                label = name.stem if re.fullmatch(r"(sheet|ark|blad|tabelle|feuil)\s*1", title.strip(), re.IGNORECASE) else title
                used.append(identifier(label, "data"))
                notes += write_table(conn, unique(used)[-1], rows, f"{name.name}, sheet {title}")
            if not notes:
                raise ImportFileError(f"{name.name} has no data.")
        conn.commit()
        return notes
    except sqlite3.Error as e:
        raise ImportFileError(f"{name.name}: {e}") from e
    finally:
        conn.close()
