"""Importing a user's own files: what matters is never changing what a value means silently."""

import sqlite3

import pytest

from sql_agent.importer import ImportFileError, convert_column, import_file


def load(tmp_path, name, content, encoding="utf-8"):
    src = tmp_path / name
    src.write_bytes(content if isinstance(content, bytes) else content.encode(encoding))
    out = tmp_path / "out.sqlite"
    notes = import_file(src, out)
    return sqlite3.connect(out), notes


def test_danish_excel_csv(tmp_path):
    """Semicolons, decimal commas, day-first dates, Windows encoding: Excel's default CSV in Denmark."""
    text = "Ordre nr.;Kunde;Beløb (DKK);Dato;Postnr\n1;Søren;1.234,50;31-12-2025;0800\n2;Åse;99,95;01-02-2025;2800\n"
    db, notes = load(tmp_path, "mine ordrer.csv", text, "cp1252")
    assert db.execute("SELECT * FROM mine_ordrer").fetchall() == [
        (1, "Søren", 1234.5, "2025-12-31", "0800"), (2, "Åse", 99.95, "2025-02-01", "2800")]
    assert [r[1] for r in db.execute("PRAGMA table_info(mine_ordrer)")] == [
        "Ordre_nr", "Kunde", "Beløb_DKK", "Dato", "Postnr"]
    assert any("decimal comma" in n for n in notes) and any("YYYY-MM-DD" in n for n in notes)


@pytest.mark.parametrize("values, sql_type, expected, note", [
    (["1", "2", None], "INTEGER", [1, 2, None], None),
    (["1.5", "2", "1e3"], "REAL", [1.5, 2.0, 1000.0], None),
    (["007", "12"], "TEXT", ["007", "12"], None),                              # a code, not a number
    (["12345678901234567890", "1"], "TEXT", ["12345678901234567890", "1"], None),   # would lose digits
    (["1,234", "5,678"], "TEXT", ["1,234", "5,678"], "could be a decimal or a thousands comma"),
    (["1,234,567", "12"], "REAL", [1234567.0, 12.0], "thousands"),
    (["1,234.50", "3"], "REAL", [1234.5, 3.0], "thousands"),
    (["1.234.567", "12"], "REAL", [1234567.0, 12.0], "decimal comma"),
    (["1.234", "12.500"], "REAL", [1.234, 12.5], "If the dot separates thousands"),
    (["3", "NA", "-"], "INTEGER", [3, None, None], None),
    (["NA", "DK"], "TEXT", ["NA", "DK"], None),                                # Namibia, not missing
    (["$1,200", "$5"], "TEXT", ["$1,200", "$5"], "number with a unit"),
    (["03/04/2025", "05/06/2025"], "TEXT", ["03/04/2025", "05/06/2025"], "day-first or month-first"),
    (["03/04/2025", "25/06/2025"], "TEXT", ["2025-04-03", "2025-06-25"], "rewritten"),
    (["03/25/2025", "05/06/2025"], "TEXT", ["2025-03-25", "2025-05-06"], "rewritten"),
    (["2025-01-31", "2025-02-01"], "TEXT", ["2025-01-31", "2025-02-01"], None),
    (["A1", "B2"], "TEXT", ["A1", "B2"], None),
])
def test_column_types(values, sql_type, expected, note):
    got_type, got, got_note = convert_column("c", values)
    assert (got_type, got) == (sql_type, expected)
    assert (got_note is None) if note is None else (note in got_note)


def test_awkward_csv(tmp_path):
    db, _ = load(tmp_path, "2024.csv", '\n"Name",name,,"a ""b"""\n"x, y;z",2\n\n"multi\nline",3,4,5\n')
    assert [r[1] for r in db.execute("PRAGMA table_info(_2024)")] == ["Name", "name_2", "column_3", "a_b"]
    assert db.execute("SELECT * FROM _2024").fetchall() == [("x, y;z", 2, None, None), ("multi\nline", 3, 4, 5)]


@pytest.mark.parametrize("name, content, message", [
    ("a.csv", "", "empty"),
    ("a.csv", "x,y\n1,2,3\n", "row 2"),
    ("a.pdf", "x", "not a supported file"),
    ("a.db", "hello", "not a SQLite database"),
    ("a.xlsx", "hello", "Excel"),
    ("a.csv", b"PK\x03\x04\x00\x00binary", "not a text file"),
])
def test_bad_files_explain_themselves(tmp_path, name, content, message):
    with pytest.raises(ImportFileError, match=message):
        load(tmp_path, name, content)


def test_excel_sheets_become_tables(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from datetime import datetime
    book = openpyxl.Workbook()
    book.active.title = "Sheet1"   # says nothing, so the table is named after the file
    book.active.append(["id", "when", "amount"])
    book.active.append([1, datetime(2025, 3, 4), 2.5])
    other = book.create_sheet("Team members")
    other.append(["name"])
    other.append(["Ada"])
    book.create_sheet("Empty")
    book.save(tmp_path / "budget.xlsx")
    out = tmp_path / "out.sqlite"
    import_file(tmp_path / "budget.xlsx", out)
    db = sqlite3.connect(out)
    assert db.execute("SELECT * FROM budget").fetchall() == [(1, "2025-03-04", 2.5)]
    assert db.execute("SELECT * FROM Team_members").fetchall() == [("Ada",)]


def test_wal_sqlite_file_is_readable_afterwards(tmp_path):
    from sql_agent.db import connect_readonly, execute
    src = sqlite3.connect(tmp_path / "app.db")
    src.execute("PRAGMA journal_mode = WAL")
    src.execute("CREATE TABLE t (x)")
    src.execute("INSERT INTO t VALUES (1)")
    src.commit()
    src.close()
    out = tmp_path / "out.sqlite"
    import_file(tmp_path / "app.db", out)
    out.chmod(0o444)
    assert execute(connect_readonly(out), "SELECT x FROM t")[1] == [(1,)]


def test_semicolon_in_a_text_value_is_one_statement(toy_db):
    from sql_agent.db import SQLError, connect_readonly, execute
    conn = connect_readonly(toy_db)
    assert execute(conn, "SELECT 'a;b' -- done; really")[1] == [("a;b",)]
    with pytest.raises(SQLError, match="one statement"):
        execute(conn, "SELECT 1; SELECT 2")


def test_statistics_office_layout(tmp_path):
    """As Statistics Denmark exports a table: title lines, unnamed label columns written once per group,
    '..' for values not available, one column per period."""
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "BIL51"
    for row in (["New cars by owner, fuel and month"], ["Unit: number"], [None, None, "2025M01", "2025M02"],
                ["All", "Petrol", 10, 12], [None, "Electric", 30, ".."],
                ["Households", "Petrol", 4, 5], [None, "Electric", 20, 21]):
        ws.append(row)
    book.save(tmp_path / "cars.xlsx")
    out = tmp_path / "out.sqlite"
    notes = import_file(tmp_path / "cars.xlsx", out)
    db = sqlite3.connect(out)
    assert [r[1] for r in db.execute("PRAGMA table_info(BIL51)")] == ["column_1", "column_2", "_2025M01", "_2025M02"]
    assert db.execute("SELECT * FROM BIL51").fetchall() == [
        ("All", "Petrol", 10, 12), ("All", "Electric", 30, None),
        ("Households", "Petrol", 4, 5), ("Households", "Electric", 20, 21)]
    assert "skipped 2 lines above the header: 'New cars by owner, fuel and month'; 'Unit: number'" in notes[1]
    assert any("repeated down its group" in n for n in notes)


def test_title_line_in_a_csv_and_ordinary_blanks_stay_blank(tmp_path):
    db, notes = load(tmp_path, "sales.csv", "Sales 2025\n\nregion,city,amount\nNorth,Aalborg,5\n,Aarhus,7\n")
    assert db.execute("SELECT * FROM sales").fetchall() == [("North", "Aalborg", 5), (None, "Aarhus", 7)]
    assert "skipped 1 line above the header: 'Sales 2025'" in notes[1]


def test_one_column_file_keeps_its_header(tmp_path):
    db, _ = load(tmp_path, "names.csv", "name\nAda\nGrace\n")
    assert db.execute("SELECT name FROM names").fetchall() == [("Ada",), ("Grace",)]
