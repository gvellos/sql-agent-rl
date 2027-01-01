"""Suggested notes: facts the data shows, and no false alarms where the numbers don't back them up."""

import sqlite3

from sql_agent.executor import LocalExecutor
from sql_agent.profile import suggest_notes


def notes_for(tmp_path, script, from_import=None):
    db = tmp_path / "t.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(script)
    conn.commit()
    conn.close()
    return suggest_notes(LocalExecutor(db), from_import).splitlines()


def test_totals_groups_and_text_numbers(tmp_path):
    rows = [("Hele landet", "I alt", "Alder i alt", 100), ("Region Nord", "I alt", "Alder i alt", 60),
            ("Region Syd", "I alt", "Alder i alt", 40), ("Aalborg", "I alt", "Alder i alt", 35),
            ("Odense", "I alt", "Alder i alt", 25), ("Esbjerg", "I alt", "Alder i alt", 15),
            *[(f"Town {i}", "I alt", "Alder i alt", 1) for i in range(4)],
            ("Aalborg", "Mænd", "0 år", 10), ("Aalborg", "Kvinder", "1 år", 12), ("Odense", "Mænd", "2 år", 9)]
    values = ", ".join(f"('{a}', '{b}', '{c}', {n}, '2026K1')" for a, b, c, n in rows)
    lines = notes_for(tmp_path, "CREATE TABLE pop (area TEXT, sex TEXT, age TEXT, people INTEGER, period TEXT);"
                                f"INSERT INTO pop VALUES {values};")
    text = "\n".join(lines)
    assert "pop.area: 'Hele landet' holds the total" in text
    assert "the 2 values starting with 'Region'" in text
    assert "pop.sex: 'I alt' holds the total" in text
    assert "CAST(age AS INTEGER) reads the number; text such as 'Alder i alt' gives 0" in text
    assert "pop.period holds quarters as text, such as 2026K1" in text


def test_a_total_needs_the_numbers_to_back_it_up(tmp_path):
    lines = notes_for(tmp_path, "CREATE TABLE genre (GenreId INTEGER PRIMARY KEY, Name TEXT);"
                                "INSERT INTO genre (Name) VALUES ('Rock'), ('World'), ('Jazz'), ('All Stars');"
                                "CREATE TABLE plants (name TEXT, capacity_mw REAL);"
                                "INSERT INTO plants VALUES ('Total', 5), ('Big Dam', 900), ('Small', 1);")
    assert not any("total" in line for line in lines)


def test_empty_codes_mark_groups(tmp_path):
    rows = [("World", None, 1000), ("Europe", None, 400), ("Denmark", "DNK", 30), ("France", "FRA", 300),
            ("Chile", "CHL", 90), ("Kenya", "KEN", 20), ("Japan", "JPN", 350), ("Peru", "PER", 50),
            *[(f"Country {i}", f"C{i:02d}", 10 + i) for i in range(12)]]
    values = ", ".join(f"('{c}', {repr(i) if i else 'NULL'}, {y}, {v})" for c, i, v in rows for y in (2022, 2023))
    text = "\n".join(notes_for(tmp_path, "CREATE TABLE co2 (country TEXT, iso_code TEXT, year INTEGER, co2 REAL);"
                                         f"INSERT INTO co2 VALUES {values};"))
    assert "co2.country: 'World' holds the total" in text
    assert "co2.iso_code is empty for 2 values of country, such as World, Europe" in text


def test_codes_periods_and_what_the_import_found(tmp_path):
    lines = notes_for(tmp_path,
                      "CREATE TABLE cars (column_1 TEXT, fuel TEXT, survived INTEGER, _2025M01 INTEGER, _2025M02 INTEGER,"
                      " _2025M03 INTEGER, gen_2018 REAL, gen_2019 REAL, gen_2020 REAL);"
                      "INSERT INTO cars VALUES " + ", ".join(
                          f"('{o}', '{f}', {i % 2}, 1, 2, 3, NULL, NULL, 1.0)"
                          for i, (o, f) in enumerate([(o, f) for o in ("A", "B") for f in ("Petrol", "El", "Diesel")] * 2)),
                      from_import=["cars: skipped 1 line above the header: 'New cars by fuel'."])
    assert lines[0] == "cars: skipped 1 line above the header: 'New cars by fuel'."
    text = "\n".join(lines)
    assert "cars: _2025M01 … _2025M03 are one column per month (3 columns; _2025M01 is January 2025)" in text
    assert "cars: gen_2018 … gen_2020 are one column per year." in text
    assert "cars.fuel is one of: Petrol, El, Diesel." in text
    assert "cars.survived is 0 or 1." in text


def test_notes_stay_within_the_limit(tmp_path):
    cols = ", ".join(f"c{i} TEXT" for i in range(60))
    vals = ", ".join(f"'v{i % 3}'" for i in range(60))
    lines = notes_for(tmp_path, f"CREATE TABLE wide ({cols});" + "".join(f"INSERT INTO wide VALUES ({vals});" for _ in range(9)))
    assert sum(len(line) + 1 for line in lines) <= 1801
