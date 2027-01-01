"""Build the real-world test set: public data imported exactly like a user's own files, questions with no hints.

    python scripts/make_realworld.py        # downloads ~17 MB, writes data/realworld/databases/ and questions.json
    python scripts/make_realworld.py --files DIR   # or use files already downloaded (the names in SOURCES)

Sources (all allow reuse with attribution):
  co2          Our World in Data, CO2 and greenhouse gas emissions (CC BY 4.0), github.com/owid/co2-data
  music_store  Chinook sample database (MIT), github.com/lerocha/chinook-database
  electricity  Energinet, Energi Data Service: Elspotprices, DK1 and DK2, 2024 (CC BY 4.0), energidataservice.dk

Every reference answer was checked by hand (and for ties) when the questions were written. The data can
change upstream; the script warns if a reference answer no longer matches the one recorded here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sql_agent.importer import import_file

OUT = ROOT / "data/realworld"
ELSPOT = ("https://api.energidataservice.dk/dataset/Elspotprices?start=2024-01-01&end=2025-01-01"
          "&filter=%7B%22PriceArea%22%3A%5B%22DK1%22%2C%22DK2%22%5D%7D&limit=20000")
SOURCES = {   # database: (url, file name as a user would have it)
    "co2": ("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv", "owid-co2-data.csv"),
    "music_store": ("https://github.com/lerocha/chinook-database/releases/latest/download/Chinook_Sqlite.sqlite",
                    "Chinook_Sqlite.sqlite"),
    "electricity": (ELSPOT, "Elspotpriser 2024.csv"),   # JSON from the API, saved as the CSV a user would download
}

# What the owner of each file would write in the app's notes box: facts from the sources' documentation,
# not hints for particular questions. questions_notes.json gives them as the hint (--data realworld-notes),
# as the app does with its notes.
NOTES = {
    "co2": ("One row per country or region and year. Rows with an empty iso_code are regions and groups "
            "(World, continents, income groups, international transport), not countries. co2 and the other "
            "*_co2 columns are in million tonnes, *_per_capita columns in tonnes per person, share_global_* "
            "in percent of the world total."),
    "music_store": ("A sample online music shop. Prices and Invoice.Total are in US dollars. "
                    "Customer.SupportRepId is the EmployeeId of the customer's support rep; "
                    "Employee.ReportsTo is the EmployeeId of the employee's manager."),
    "electricity": ("Hourly day-ahead electricity prices for 2024. DK1 is West Denmark, DK2 is East Denmark. "
                    "SpotPriceDKK is DKK per MWh, SpotPriceEUR is EUR per MWh. HourDK (Danish time) and HourUTC "
                    "are the start of the hour, as text like 2024-12-12T17:00:00."),
}

# (database, difficulty, question, reference SQL, its answer when written)
Q = [
    ('co2', 'simple',
     'How much CO2 did Denmark emit in 2023?',
     "SELECT co2 FROM owid_co2_data WHERE country = 'Denmark' AND year = 2023",
     '[(27.446,)]'),
    ('co2', 'simple',
     "What were Denmark's CO2 emissions per person in the year 2000?",
     "SELECT co2_per_capita FROM owid_co2_data WHERE country = 'Denmark' AND year = 2000",
     '[(10.17,)]'),
    ('co2', 'simple',
     "What share of the world's CO2 emissions came from China in 2023?",
     "SELECT share_global_co2 FROM owid_co2_data WHERE country = 'China' AND year = 2023",
     '[(32.259,)]'),
    ('co2', 'simple',
     'What was the population of the world in 2020?',
     "SELECT population FROM owid_co2_data WHERE country = 'World' AND year = 2020",
     '[(7887001289,)]'),
    ('co2', 'moderate',
     'Which country emitted the most CO2 in 2023?',
     "SELECT country FROM owid_co2_data WHERE iso_code IS NOT NULL AND iso_code <> '' AND year = 2023 ORDER BY co2 DESC LIMIT 1",
     "[('China',)]"),
    ('co2', 'moderate',
     'Which country had the largest population in 2023?',
     "SELECT country FROM owid_co2_data WHERE iso_code IS NOT NULL AND iso_code <> '' AND year = 2023 ORDER BY population DESC LIMIT 1",
     "[('India',)]"),
    ('co2', 'moderate',
     'List the five countries with the highest CO2 emissions per person in 2023.',
     "SELECT country FROM owid_co2_data WHERE iso_code IS NOT NULL AND iso_code <> '' AND year = 2023 AND co2_per_capita IS NOT NULL ORDER BY co2_per_capita DESC LIMIT 5",
     "[('Qatar',), ('Bahrain',), ('Brunei',), ('Kuwait',), ('Trinidad and Tobago',)]"),
    ('co2', 'moderate',
     "In which year were Denmark's CO2 emissions highest?",
     "SELECT year FROM owid_co2_data WHERE country = 'Denmark' ORDER BY co2 DESC LIMIT 1",
     '[(1996,)]'),
    ('co2', 'moderate',
     'How much CO2 did the world emit from coal in 2023?',
     "SELECT coal_co2 FROM owid_co2_data WHERE country = 'World' AND year = 2023",
     '[(15570.182,)]'),
    ('co2', 'challenging',
     'In which year did global CO2 emissions first go above 30 billion tonnes?',
     "SELECT MIN(year) FROM owid_co2_data WHERE country = 'World' AND co2 > 30000",
     '[(2006,)]'),
    ('co2', 'challenging',
     'How many countries emitted more CO2 per person than Denmark in 2023?',
     "SELECT COUNT(*) FROM owid_co2_data WHERE iso_code IS NOT NULL AND iso_code <> '' AND year = 2023 AND co2_per_capita > (SELECT co2_per_capita FROM owid_co2_data WHERE country = 'Denmark' AND year = 2023)",
     '[(74,)]'),
    ('co2', 'challenging',
     "By how many percent did Denmark's CO2 emissions fall from 1990 to 2023? Round to one decimal.",
     "SELECT ROUND(100.0 * (a.co2 - b.co2) / a.co2, 1) FROM owid_co2_data a, owid_co2_data b WHERE a.country = 'Denmark' AND a.year = 1990 AND b.country = 'Denmark' AND b.year = 2023",
     '[(48.7,)]'),
    ('music_store', 'simple',
     'How many customers do we have in Brazil?',
     "SELECT COUNT(*) FROM Customer WHERE Country = 'Brazil'",
     '[(5,)]'),
    ('music_store', 'simple',
     'How many tracks are longer than 10 minutes?',
     'SELECT COUNT(*) FROM Track WHERE Milliseconds > 600000',
     '[(260,)]'),
    ('music_store', 'simple',
     'How many invoices were sent to customers in Germany?',
     "SELECT COUNT(*) FROM Invoice WHERE BillingCountry = 'Germany'",
     '[(28,)]'),
    ('music_store', 'moderate',
     'Which country has the most customers?',
     'SELECT Country FROM Customer GROUP BY Country ORDER BY COUNT(*) DESC LIMIT 1',
     "[('USA',)]"),
    ('music_store', 'moderate',
     'What was our total revenue in 2011?',
     "SELECT SUM(Total) FROM Invoice WHERE strftime('%Y', InvoiceDate) = '2011'",
     '[(469.58,)]'),
    ('music_store', 'moderate',
     'Which genre has the most tracks?',
     'SELECT g.Name FROM Track t JOIN Genre g ON g.GenreId = t.GenreId GROUP BY g.GenreId ORDER BY COUNT(*) DESC LIMIT 1',
     "[('Rock',)]"),
    ('music_store', 'moderate',
     'Which artist has the most albums?',
     'SELECT ar.Name FROM Album al JOIN Artist ar ON ar.ArtistId = al.ArtistId GROUP BY ar.ArtistId ORDER BY COUNT(*) DESC LIMIT 1',
     "[('Iron Maiden',)]"),
    ('music_store', 'moderate',
     'What is the email address of the customer who has spent the most money?',
     'SELECT c.Email FROM Customer c JOIN Invoice i ON i.CustomerId = c.CustomerId GROUP BY c.CustomerId ORDER BY SUM(i.Total) DESC LIMIT 1',
     "[('hholy@gmail.com',)]"),
    ('music_store', 'challenging',
     'What is the last name of the support rep whose customers have spent the most in total?',
     'SELECT e.LastName FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId JOIN Invoice i ON i.CustomerId = c.CustomerId GROUP BY e.EmployeeId ORDER BY SUM(i.Total) DESC LIMIT 1',
     "[('Peacock',)]"),
    ('music_store', 'challenging',
     'How much revenue did Rock tracks bring in?',
     "SELECT SUM(il.UnitPrice * il.Quantity) FROM InvoiceLine il JOIN Track t ON t.TrackId = il.TrackId JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Rock'",
     '[(826.65,)]'),
    ('music_store', 'challenging',
     'Which customers have never bought a Jazz track? Give their customer ids.',
     "SELECT CustomerId FROM Customer WHERE CustomerId NOT IN (SELECT i.CustomerId FROM Invoice i JOIN InvoiceLine il ON il.InvoiceId = i.InvoiceId JOIN Track t ON t.TrackId = il.TrackId JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name = 'Jazz')",
     '[(1,), (12,), (15,), (24,), (29,), (33,), (45,), (52,), (4,), (8,), (9,), (10,), (13,), (26,), (27,), (34,), (55,), (2,), (6,), (11,), (25,), (28,), (36,), (41,), (47,), (48,), (57,)]'),
    ('music_store', 'challenging',
     'How many employees report to the general manager?',
     "SELECT COUNT(*) FROM Employee WHERE ReportsTo = (SELECT EmployeeId FROM Employee WHERE Title = 'General Manager')",
     '[(2,)]'),
    ('electricity', 'simple',
     'How many hours in 2024 had a negative electricity price in DK1?',
     "SELECT COUNT(*) FROM Elspotpriser_2024 WHERE PriceArea = 'DK1' AND SpotPriceDKK < 0",
     '[(375,)]'),
    ('electricity', 'simple',
     'What was the highest electricity price in DK2 in 2024, in DKK?',
     "SELECT MAX(SpotPriceDKK) FROM Elspotpriser_2024 WHERE PriceArea = 'DK2'",
     '[(6982.640137,)]'),
    ('electricity', 'simple',
     'What was the lowest price in euros in DK2?',
     "SELECT MIN(SpotPriceEUR) FROM Elspotpriser_2024 WHERE PriceArea = 'DK2'",
     '[(-59.959999,)]'),
    ('electricity', 'simple',
     'In how many hours was the price in DK1 exactly zero?',
     "SELECT COUNT(*) FROM Elspotpriser_2024 WHERE PriceArea = 'DK1' AND SpotPriceDKK = 0",
     '[(49,)]'),
    ('electricity', 'moderate',
     'At what time, Danish time, was the electricity price in DK1 highest?',
     "SELECT HourDK FROM Elspotpriser_2024 WHERE PriceArea = 'DK1' ORDER BY SpotPriceDKK DESC LIMIT 1",
     "[('2024-12-12T17:00:00',)]"),
    ('electricity', 'moderate',
     'What was the average price in DK1 in 2024, in DKK? Round to two decimals.',
     "SELECT ROUND(AVG(SpotPriceDKK), 2) FROM Elspotpriser_2024 WHERE PriceArea = 'DK1'",
     '[(526.93,)]'),
    ('electricity', 'moderate',
     'What was the average price in euros in DK2 in December 2024? Round to two decimals.',
     "SELECT ROUND(AVG(SpotPriceEUR), 2) FROM Elspotpriser_2024 WHERE PriceArea = 'DK2' AND HourDK LIKE '2024-12-%'",
     '[(92.73,)]'),
    ('electricity', 'challenging',
     'In how many hours was electricity more expensive in DK2 than in DK1?',
     "SELECT COUNT(*) FROM Elspotpriser_2024 a JOIN Elspotpriser_2024 b ON a.HourUTC = b.HourUTC WHERE a.PriceArea = 'DK2' AND b.PriceArea = 'DK1' AND a.SpotPriceDKK > b.SpotPriceDKK",
     '[(1793,)]'),
    ('electricity', 'challenging',
     'On which date was the average price in DK1 lowest? Answer as YYYY-MM-DD.',
     "SELECT substr(HourDK, 1, 10) FROM Elspotpriser_2024 WHERE PriceArea = 'DK1' GROUP BY substr(HourDK, 1, 10) ORDER BY AVG(SpotPriceDKK) LIMIT 1",
     "[('2024-11-24',)]"),
    ('electricity', 'challenging',
     'What was the average DK1 price between 17:00 and 20:00 Danish time (the hours starting at 17, 18 and 19), in DKK? Round to two decimals.',
     "SELECT ROUND(AVG(SpotPriceDKK), 2) FROM Elspotpriser_2024 WHERE PriceArea = 'DK1' AND CAST(substr(HourDK, 12, 2) AS INTEGER) BETWEEN 17 AND 19",
     '[(719.4,)]'),
]


def download(db: str, folder: Path) -> Path:
    url, name = SOURCES[db]
    path = folder / name
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "sql-agent-rl"}),
                                        timeout=300) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:   # Energi Data Service limits requests per few minutes
            if e.code != 429 or attempt == 3:
                raise
            print(f"  {db}: rate limited, waiting 4 minutes")
            time.sleep(240)
    if db == "electricity":
        records = sorted(json.loads(data)["records"], key=lambda x: (x["HourUTC"], x["PriceArea"]))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    else:
        path.write_bytes(data)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", type=Path, help="folder with the source files, instead of downloading them")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for db, (_, name) in SOURCES.items():
            src = args.files / name if args.files else download(db, Path(tmp))
            target = OUT / "databases" / db / f"{db}.sqlite"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            print(db, import_file(src, target, src.name)[0])
    items, changed = [], 0
    for i, (db, difficulty, question, sql, answer) in enumerate(Q):
        rows = sqlite3.connect(OUT / "databases" / db / f"{db}.sqlite").execute(sql).fetchall()
        if repr(rows) != answer:
            changed += 1
            print(f"  warning: answer to #{i} changed upstream: {repr(rows)[:80]} (was {answer[:80]})")
        items.append({"question_id": i, "db_id": db, "question": question, "evidence": "", "SQL": sql,
                      "difficulty": difficulty})
    (OUT / "questions.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")
    with_notes = [{**it, "evidence": NOTES[it["db_id"]]} for it in items]
    (OUT / "questions_notes.json").write_text(json.dumps(with_notes, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(items)} questions, {changed} with a changed answer -> {OUT / 'questions.json'}")


if __name__ == "__main__":
    main()
