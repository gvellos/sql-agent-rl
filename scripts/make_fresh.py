"""Build a fresh real-world test set, written before the suggested notes or any model had seen its files.

    python scripts/make_fresh.py              # downloads ~1.2 MB, writes data/fresh/databases/ and questions*.json
    python scripts/make_fresh.py --files DIR  # or use files already downloaded (the names in SOURCES)

The 97 real-world questions (make_realworld.py) were used to build the suggested notes (sql_agent/profile.py)
and to measure saved queries (sql_agent/saved.py), so they flatter both. Here, four new files from four new
publishers, and in this order: questions and reference answers, the owner's notes (NOTES) and the saved queries
(SAVED, a user's own earlier questions, not the test questions) were all written first; then the suggested notes
were made, with profile.py unchanged, and the models run.

Sources (all allow reuse with attribution):
  doedsfald   Statistics Denmark, DODA1: deaths by cause, age and sex, 2020-2024 (CSV as exported, Danish labels)
  turisme     Eurostat, tour_occ_nim: nights spent in tourist accommodation per month since 2019, eight countries and
              the EU (TSV as downloaded: five codes in one column, flags such as ' e' after a value) (CC BY 4.0)
  jordskaelv  USGS earthquake catalogue: magnitude 5 or more, 2025 (public domain)
  nobel       Nobel Prize laureates, api.nobelprize.org laureate.csv (CC0)
Statistics Denmark's API does not answer from every network; download its file elsewhere and use --files.

Question files, the same 38 questions: questions.json (no hints), questions_notes.json (the owner's notes),
questions_autonotes.json (suggested notes), questions_bothnotes.json (both), and with saved queries as the app
shows them: questions_saved.json, questions_autosaved.json, questions_bothsaved.json.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sql_agent.executor import LocalExecutor
from sql_agent.importer import import_file
from sql_agent.profile import suggest_notes
from sql_agent.saved import compose_hint, similar
from sql_agent.workspace import FOUND

OUT = ROOT / "data/fresh"
EUROSTAT = ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/TOUR_OCC_NIM/"
            "M.TOTAL+FOR+DOM.NR.I551-I553.DK+SE+NO+DE+NL+FR+ES+IT+EU27_2020/?format=TSV&compressed=true"
            "&startPeriod=2019-01")
SOURCES = {   # database: (url, file name as a user would have it)
    "doedsfald": (("https://api.statbank.dk/v1/data/DODA1/CSV?lang=da&%C3%85RSAG=*&ALDER=*&K%C3%98N=*"
                  "&Tid=2020,2021,2022,2023,2024"), "DODA1 doede.csv"),
    "turisme": (EUROSTAT, "estat_tour_occ_nim.tsv"),   # gzip from the API, saved unpacked as the browser does
    "jordskaelv": (("https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2025-01-01"
                   "&endtime=2026-01-01&minmagnitude=5"), "earthquakes 2025.csv"),
    "nobel": ("https://api.nobelprize.org/v1/laureate.csv", "laureate.csv"),
}

# What the owner of each file would write in the notes box, from the sources' documentation.
NOTES = {
    "doedsfald": ("Deaths in Denmark by underlying cause, age and sex, 2020-2024, from Statistics Denmark (table "
                  "DODA1). ÅRSAG 'I ALT' is all causes together; the 'A-..' values are the causes and add up to it "
                  "(A-23x is Covid-19). ALDER 'Alder i alt' is all ages together. KØN: 'I alt' both sexes, 'Mænd' "
                  "men, 'Kvinder' women. TID is the year, INDHOLD the number of deaths."),
    "turisme": ("Nights spent in hotels, holiday homes, campsites and other short-stay accommodation (Eurostat "
                "tour_occ_nim, NACE I551-I553), per month. The first column joins five codes with commas: "
                "frequency (M = monthly), c_resid (TOTAL all guests, DOM residents of that country, FOR foreign "
                "guests), unit (NR = number of nights), nace_r2, and geo, the country: DK Denmark, SE Sweden, NO "
                "Norway, DE Germany, NL Netherlands, FR France, ES Spain, IT Italy; EU27_2020 is the whole EU. "
                "Every other column is a month: _2025_07 is July 2025. ' e' after a number marks an estimate."),
    "jordskaelv": ("All earthquakes of magnitude 5 or more in 2025, worldwide, from the USGS catalogue. time is UTC, "
                   "as text like 2025-07-29T23:24:52.483Z. mag is the magnitude, depth is in km. place is usually "
                   "'distance direction of town, country'. type is 'earthquake' except for a few other events, "
                   "such as landslides."),
    "nobel": ("All Nobel Prizes up to 2026, one row per laureate and prize: a laureate who won twice has two rows "
              "with the same id. gender is 'org' for organisations. died '0000-00-00' means still alive (or an "
              "organisation); born dates with '-00' have an unknown month or day. share: the laureate got 1/share of "
              "the prize. bornCountry is the country at the time, with today's in brackets ('Prussia (now "
              "Germany)'); bornCountryCode is today's country. name, city and country are the university or "
              "institute the laureate worked at when awarded."),
}

# A user's own earlier questions, saved as correct in the app; not the test questions.
SAVED = {
    "doedsfald": [
        ("Hvor mange døde i alt i 2020?",
         ("SELECT INDHOLD FROM DODA1_doede WHERE ÅRSAG = 'I ALT' AND ALDER = 'Alder i alt' AND KØN = 'I alt' "
         "AND TID = 2020")),
        ("Deaths from heart disease each year",
         ("SELECT TID, INDHOLD FROM DODA1_doede WHERE ÅRSAG = 'A-08 Hjertesygdomme' AND ALDER = 'Alder i alt' "
         "AND KØN = 'I alt' ORDER BY TID")),
        ("How many women died in 2021?",
         ("SELECT INDHOLD FROM DODA1_doede WHERE ÅRSAG = 'I ALT' AND ALDER = 'Alder i alt' AND KØN = 'Kvinder' "
         "AND TID = 2021")),
        ("Deaths by age group in 2022",
         ("SELECT ALDER, INDHOLD FROM DODA1_doede WHERE ÅRSAG = 'I ALT' AND KØN = 'I alt' AND TID = 2022 "
         "AND ALDER <> 'Alder i alt'")),
    ],
    "turisme": [
        ("Nights in Denmark in January 2025, all guests",
         ("SELECT _2025_01 FROM estat_tour_occ_nim WHERE freq_c_resid_unit_nace_r2_geo_TIME_PERIOD = "
         "'M,TOTAL,NR,I551-I553,DK'")),
        ("Nights by foreign guests per country in June 2024, without the EU total",
         ("SELECT substr(freq_c_resid_unit_nace_r2_geo_TIME_PERIOD, 20) AS country, _2024_06 FROM estat_tour_occ_nim "
         "WHERE freq_c_resid_unit_nace_r2_geo_TIME_PERIOD LIKE 'M,FOR,%' "
         "AND freq_c_resid_unit_nace_r2_geo_TIME_PERIOD NOT LIKE '%EU27_2020' ORDER BY _2024_06 DESC")),
        ("Total nights in Sweden in 2023, all guests",
         "SELECT " + " + ".join(f"CAST(_2023_{m:02d} AS INTEGER)" for m in range(1, 13)) + " FROM estat_tour_occ_nim "
         "WHERE freq_c_resid_unit_nace_r2_geo_TIME_PERIOD = 'M,TOTAL,NR,I551-I553,SE'"),
        ("Domestic nights in Norway in the summer months of 2025",
         ("SELECT _2025_06, _2025_07, _2025_08 FROM estat_tour_occ_nim WHERE "
         "freq_c_resid_unit_nace_r2_geo_TIME_PERIOD = 'M,DOM,NR,I551-I553,NO'")),
    ],
    "jordskaelv": [
        ("How many earthquakes of magnitude 6 or more were there?",
         "SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' AND mag >= 6"),
        ("Earthquakes per month",
         ("SELECT substr(time, 1, 7) AS month, COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' "
         "GROUP BY month ORDER BY month")),
        ("The five strongest earthquakes",
         "SELECT time, mag, place FROM earthquakes_2025 WHERE type = 'earthquake' ORDER BY mag DESC LIMIT 5"),
        ("Earthquakes in Chile",
         "SELECT time, mag, place FROM earthquakes_2025 WHERE type = 'earthquake' AND place LIKE '%Chile%'"),
    ],
    "nobel": [
        ("How many different people have won the Nobel Prize in physics?",
         "SELECT COUNT(DISTINCT id) FROM laureate WHERE category = 'physics' AND gender <> 'org'"),
        ("Nobel laureates born in Sweden",
         "SELECT firstname, surname, year, category FROM laureate WHERE bornCountryCode = 'SE'"),
        ("Living Nobel laureates by category",
         ("SELECT category, COUNT(DISTINCT id) FROM laureate WHERE died = '0000-00-00' AND gender <> 'org' "
         "GROUP BY category")),
        ("Age of the 2025 laureates in the year of the prize",
         ("SELECT firstname, surname, year - CAST(substr(born, 1, 4) AS INTEGER) AS age FROM laureate "
         "WHERE year = 2025 AND gender <> 'org'")),
    ],
}

K = "freq_c_resid_unit_nace_r2_geo_TIME_PERIOD"
T = "estat_tour_occ_nim"
D = "DODA1_doede"
TOT = "ÅRSAG = 'I ALT' AND ALDER = 'Alder i alt' AND KØN = 'I alt'"


def months(year: int, first: int = 1, last: int = 12) -> str:
    return " + ".join(f"CAST(_{year}_{m:02d} AS INTEGER)" for m in range(first, last + 1))


Q = [   # database, difficulty, question, reference SQL
    # deaths (Statistics Denmark DODA1)
    ("doedsfald", "simple", "Hvor mange døde i Danmark i 2024?", f"SELECT INDHOLD FROM {D} WHERE {TOT} AND TID = 2024"),
    ("doedsfald", "simple", "How many women died of cancer in 2023?",
     f"SELECT INDHOLD FROM {D} WHERE ÅRSAG = 'A-02 Kræft' AND ALDER = 'Alder i alt' AND KØN = 'Kvinder' AND TID = 2023"),
    ("doedsfald", "simple", "How many people died of Covid-19 in 2022?",
     f"SELECT INDHOLD FROM {D} WHERE ÅRSAG LIKE 'A-23x%' AND ALDER = 'Alder i alt' AND KØN = 'I alt' AND TID = 2022"),
    ("doedsfald", "moderate", "How many men died by suicide in the years 2020 to 2024 together?",
     f"SELECT SUM(INDHOLD) FROM {D} WHERE ÅRSAG LIKE 'A-20 %' AND ALDER = 'Alder i alt' AND KØN = 'Mænd'"),
    ("doedsfald", "moderate", "How many children under 15 died in 2024?",
     (f"SELECT SUM(INDHOLD) FROM {D} WHERE ÅRSAG = 'I ALT' AND KØN = 'I alt' AND TID = 2024 "
     "AND ALDER IN ('0 år', '1-4 år', '5-9 år', '10-14 år')")),
    ("doedsfald", "moderate", "Which cause of death killed the most people aged 85 and over in 2024?",
     (f"SELECT ÅRSAG FROM {D} WHERE ÅRSAG <> 'I ALT' AND ALDER = '85 år og derover' AND KØN = 'I alt' AND TID = 2024 "
     "ORDER BY INDHOLD DESC LIMIT 1")),
    ("doedsfald", "moderate", "What percentage of all deaths in 2024 were from cancer? Round to one decimal.",
     (f"SELECT ROUND(100.0 * SUM(CASE WHEN ÅRSAG = 'A-02 Kræft' THEN INDHOLD END) / SUM(CASE WHEN ÅRSAG = 'I ALT' "
     f"THEN INDHOLD END), 1) FROM {D} WHERE ALDER = 'Alder i alt' AND KØN = 'I alt' AND TID = 2024")),
    ("doedsfald", "moderate", "In which year from 2020 to 2024 did the most people die in accidents?",
     (f"SELECT TID FROM {D} WHERE ÅRSAG = 'A-19 Ulykker' AND ALDER = 'Alder i alt' AND KØN = 'I alt' "
     "ORDER BY INDHOLD DESC LIMIT 1")),
    ("doedsfald", "moderate", "How many more men than women died in 2024?",
     (f"SELECT SUM(CASE WHEN KØN = 'Mænd' THEN INDHOLD ELSE -INDHOLD END) FROM {D} "
     "WHERE ÅRSAG = 'I ALT' AND ALDER = 'Alder i alt' AND KØN IN ('Mænd', 'Kvinder') AND TID = 2024")),
    ("doedsfald", "simple", "Hvor mange kvinder på 85 år og derover døde af hjertesygdomme i 2024?",
     (f"SELECT INDHOLD FROM {D} WHERE ÅRSAG = 'A-08 Hjertesygdomme' AND ALDER = '85 år og derover' "
     "AND KØN = 'Kvinder' AND TID = 2024")),
    # tourism (Eurostat tour_occ_nim, as downloaded: TSV)
    ("turisme", "simple", ("How many nights did foreign guests spend in Danish hotels and other tourist accommodation "
     "in July 2025?"), f"SELECT _2025_07 FROM {T} WHERE {K} = 'M,FOR,NR,I551-I553,DK'"),
    ("turisme", "moderate", ("How many nights did guests spend in tourist accommodation in Denmark in 2024, all "
     "months and all guests together?"), f"SELECT {months(2024)} FROM {T} WHERE {K} = 'M,TOTAL,NR,I551-I553,DK'"),
    ("turisme", "moderate", ("Which country, not counting the EU total, had the most nights spent by all guests in "
     "August 2025? Give its country code."),
     (f"SELECT substr({K}, instr({K}, 'I553,') + 5) FROM {T} WHERE {K} LIKE 'M,TOTAL,%' AND {K} NOT LIKE '%EU27_2020' "
     "ORDER BY _2025_08 DESC LIMIT 1")),
    ("turisme", "challenging", ("In Sweden, what percentage of the nights in 2025 were spent by foreign guests? "
     "Round to one decimal."),
     (f"SELECT ROUND(100.0 * SUM(CASE WHEN {K} LIKE 'M,FOR,%' THEN {months(2025)} END) / SUM(CASE WHEN {K} LIKE "
     f"'M,TOTAL,%' THEN {months(2025)} END), 1) FROM {T} WHERE {K} LIKE '%,SE'")),
    ("turisme", "simple", "How many nights did all guests spend in tourist accommodation in France in December 2023?",
     f"SELECT CAST(_2023_12 AS INTEGER) FROM {T} WHERE {K} = 'M,TOTAL,NR,I551-I553,FR'"),
    ("turisme", "moderate", "How many more nights did all guests spend in Italy in July 2025 than in July 2019?",
     f"SELECT _2025_07 - _2019_07 FROM {T} WHERE {K} = 'M,TOTAL,NR,I551-I553,IT'"),
    ("turisme", "moderate", ("How many nights did foreign guests spend in July 2026 in the eight countries in the file "
     "together (not the EU total)?"),
     f"SELECT SUM(_2026_07) FROM {T} WHERE {K} LIKE 'M,FOR,%' AND {K} NOT LIKE '%EU27_2020'"),
    ("turisme", "challenging", ("How many more nights did all guests spend in Denmark in June to August 2026 than in "
     "June to August 2025?"),
     f"SELECT ({months(2026, 6, 8)}) - ({months(2025, 6, 8)}) FROM {T} WHERE {K} = 'M,TOTAL,NR,I551-I553,DK'"),
    ("turisme", "simple", "How many nights did Norwegians spend in tourist accommodation in Norway in December 2025?",
     f"SELECT _2025_12 FROM {T} WHERE {K} = 'M,DOM,NR,I551-I553,NO'"),
    # earthquakes (USGS, magnitude 5 or more, 2025)
    ("jordskaelv", "simple", "How many earthquakes of magnitude 7 or more were there in 2025?",
     "SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' AND mag >= 7"),
    ("jordskaelv", "simple", "How many earthquakes were there in July 2025?",
     "SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' AND time LIKE '2025-07%'"),
    ("jordskaelv", "simple", "What was the magnitude of the strongest earthquake in Japan in 2025?",
     "SELECT MAX(mag) FROM earthquakes_2025 WHERE type = 'earthquake' AND place LIKE '%Japan%'"),
    ("jordskaelv", "simple", "How many earthquakes were deeper than 300 km?",
     "SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' AND depth > 300"),
    ("jordskaelv", "moderate", "What was the average magnitude of the earthquakes in the file? Round to two decimals.",
     "SELECT ROUND(AVG(mag), 2) FROM earthquakes_2025 WHERE type = 'earthquake'"),
    ("jordskaelv", "challenging", ("How many earthquakes happened in the 24 hours after the magnitude 8.8 earthquake "
     "in Kamchatka, not counting that one?"),
     ("SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' AND julianday(time) > (SELECT julianday(time) "
     "FROM earthquakes_2025 WHERE mag = 8.8) AND julianday(time) <= (SELECT julianday(time) + 1 FROM earthquakes_2025 "
     "WHERE mag = 8.8)")),
    ("jordskaelv", "challenging", "How many earthquakes happened on 1 January 2025, Danish time?",
     ("SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' AND time >= '2024-12-31T23:00' "
     "AND time < '2025-01-01T23:00'")),
    ("jordskaelv", "simple", "How many earthquakes of magnitude 6 or more were there in Indonesia?",
     "SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' AND mag >= 6 AND place LIKE '%Indonesia%'"),
    ("jordskaelv", "moderate", "What is the largest number of earthquakes on a single day (UTC) in 2025?",
     ("SELECT COUNT(*) FROM earthquakes_2025 WHERE type = 'earthquake' GROUP BY substr(time, 1, 10) "
     "ORDER BY 1 DESC LIMIT 1")),
    # Nobel Prizes (api.nobelprize.org, laureate.csv)
    ("nobel", "simple", "How many women have won a Nobel Prize?",
     "SELECT COUNT(DISTINCT id) FROM laureate WHERE gender = 'female'"),
    ("nobel", "simple", "How many different organisations have won the Nobel Peace Prize?",
     "SELECT COUNT(DISTINCT id) FROM laureate WHERE gender = 'org' AND category = 'peace'"),
    ("nobel", "moderate", "How many laureates have won the Nobel Prize more than once?",
     "SELECT COUNT(*) FROM (SELECT id FROM laureate GROUP BY id HAVING COUNT(*) > 1)"),
    ("nobel", "moderate", "How many of the people who have won a Nobel Prize are still alive?",
     "SELECT COUNT(DISTINCT id) FROM laureate WHERE gender <> 'org' AND died = '0000-00-00'"),
    ("nobel", "simple", "How many Nobel Prizes have gone to people born in what is now Denmark?",
     "SELECT COUNT(*) FROM laureate WHERE bornCountryCode = 'DK'"),
    ("nobel", "moderate", "How old was the youngest Nobel laureate in the year of the prize?",
     "SELECT MIN(year - CAST(substr(born, 1, 4) AS INTEGER)) FROM laureate WHERE gender <> 'org'"),
    ("nobel", "moderate", "In how many years was the Nobel Prize in chemistry shared by exactly three laureates?",
     "SELECT COUNT(*) FROM (SELECT year FROM laureate WHERE category = 'chemistry' GROUP BY year HAVING COUNT(*) = 3)"),
    ("nobel", "challenging", "In how many years from 1901 to 2026 was no Nobel Peace Prize awarded?",
     ("WITH RECURSIVE y(n) AS (SELECT 1901 UNION ALL SELECT n + 1 FROM y WHERE n < 2026) SELECT COUNT(*) FROM y "
     "WHERE n NOT IN (SELECT year FROM laureate WHERE category = 'peace')")),
    ("nobel", "simple", "How many Nobel Prizes in economics have gone to women?",
     "SELECT COUNT(*) FROM laureate WHERE category = 'economics' AND gender = 'female'"),
    ("nobel", "moderate", "Which university or institute was the affiliation for the most Nobel Prizes in physics?",
     ("SELECT name FROM laureate WHERE category = 'physics' AND name IS NOT NULL GROUP BY name "
     "ORDER BY COUNT(*) DESC LIMIT 1")),
]

ANSWERS = [   # the reference answers when the questions were written, in the order of Q
    '[(57071,)]', '[(7533,)]', '[(1634,)]', '[(2042,)]', '[(319,)]', "[('A-02 Kræft',)]",
    '[(28.7,)]', '[(2022,)]', '[(1619,)]', '[(1913,)]', '[(3009918,)]', '[(39872271,)]',
    "[('IT',)]", '[(26.6,)]', '[(20511169,)]', '[(13206372,)]', '[(148108275,)]', '[(399621,)]',
    '[(1307487,)]', '[(16,)]', '[(413,)]', '[(7.6,)]', '[(55,)]', '[(5.31,)]',
    '[(165,)]', '[(7,)]', '[(9,)]', '[(143,)]', '[(69,)]', '[(28,)]',
    '[(7,)]', '[(301,)]', '[(13,)]', '[(17,)]', '[(29,)]', '[(19,)]',
    '[(3,)]', "[('University of California',)]",
]


def download(db: str, folder: Path) -> Path:
    url, name = SOURCES[db]
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "sql-agent-rl"}), timeout=300) as r:
        data = r.read()
    path = folder / name
    path.write_bytes(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    return path


def write(name: str, items: list[dict]) -> None:
    (OUT / f"questions{name}.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", type=Path, help="folder with the source files, instead of downloading them")
    args = ap.parse_args()
    found = {}
    with tempfile.TemporaryDirectory() as tmp:
        for db, (_, name) in SOURCES.items():
            src = args.files / name if args.files else download(db, Path(tmp))
            target = OUT / "databases" / db / f"{db}.sqlite"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            notes = import_file(src, target, src.name)
            found[db] = [n for n in notes if FOUND.search(n)]
            print(db, notes[0])
    items, changed = [], 0
    for i, ((db, difficulty, question, sql), answer) in enumerate(zip(Q, ANSWERS, strict=True)):
        rows = sqlite3.connect(OUT / "databases" / db / f"{db}.sqlite").execute(sql).fetchall()
        if repr(rows) != answer:
            changed += 1
            print(f"  warning: answer to #{i} changed upstream: {repr(rows)[:80]} (was {answer[:80]})")
        items.append({"question_id": i, "db_id": db, "question": question, "evidence": "", "SQL": sql,
                      "difficulty": difficulty})
    auto = {db: suggest_notes(LocalExecutor(OUT / "databases" / db / f"{db}.sqlite"), found.get(db)) for db in SOURCES}
    both = {db: NOTES[db] + "\n" + auto[db] for db in SOURCES}
    saved = {db: [{"question": q, "sql": s} for q, s in SAVED[db]] for db in SOURCES}
    for name, notes in (("", None), ("_notes", NOTES), ("_autonotes", auto), ("_bothnotes", both)):
        write(name, [{**it, "evidence": notes[it["db_id"]] if notes else ""} for it in items])
    for name, notes in (("_saved", dict.fromkeys(SOURCES, "")), ("_autosaved", auto), ("_bothsaved", both)):
        write(name, [{**it, "evidence": compose_hint(notes[it["db_id"]], "", similar(it["question"], saved[it["db_id"]]))}
                     for it in items])
    print(f"{len(items)} questions, {changed} with a changed answer -> {OUT}")


if __name__ == "__main__":
    main()
