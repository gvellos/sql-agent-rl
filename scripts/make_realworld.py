"""Build the real-world test set: public data imported exactly like a user's own files, questions with no hints.

    python scripts/make_realworld.py        # downloads ~33 MB, writes data/realworld/databases/ and questions*.json
    python scripts/make_realworld.py --files DIR   # or use files already downloaded (the names in SOURCES)

Sources (all allow reuse with attribution):
  co2           Our World in Data, CO2 and greenhouse gas emissions (CC BY 4.0), github.com/owid/co2-data
  music_store   Chinook sample database (MIT), github.com/lerocha/chinook-database
  electricity   Energinet, Energi Data Service: Elspotprices, DK1 and DK2, 2024 (CC BY 4.0), energidataservice.dk
  befolkning    Statistics Denmark, FOLK1A: population by area, sex and age, 2016, 2021 and 2026 (CSV as exported,
                Danish labels), statistikbanken.dk; free reuse with source
  nye_biler     Statistics Denmark, BIL51: new passenger cars by owner and fuel, per month (Excel as exported:
                title lines, labels written once per group, one column per month)
  titanic       Titanic passenger list, titanic3 (Vanderbilt Biostatistics, hbiostat.org/data)
  power_plants  WRI Global Power Plant Database 1.3 (CC BY 4.0), github.com/wri/global-power-plant-database
Statistics Denmark's API does not answer from every network; download its two files elsewhere and use --files.

Four question files, the same questions: questions.json without hints, questions_notes.json with the notes
the owner of each file would write (NOTES), questions_autonotes.json with the notes the app suggests from the
data alone (sql_agent/profile.py), questions_bothnotes.json with both.
Three more show saved queries as the app does (sql_agent/saved.py), as if the user had saved the right SQL for
every other question on the same database: questions_saved.json (no notes), questions_autosaved.json (with the
suggested notes) and questions_bothsaved.json (with both kinds of notes).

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
from sql_agent.executor import LocalExecutor
from sql_agent.importer import import_file
from sql_agent.profile import suggest_notes
from sql_agent.saved import compose_hint, similar
from sql_agent.workspace import FOUND

OUT = ROOT / "data/realworld"
ELSPOT = ("https://api.energidataservice.dk/dataset/Elspotprices?start=2024-01-01&end=2025-01-01"
          "&filter=%7B%22PriceArea%22%3A%5B%22DK1%22%2C%22DK2%22%5D%7D&limit=20000")
STATBANK = "https://api.statbank.dk/v1/data"
WRI = "https://raw.githubusercontent.com/wri/global-power-plant-database/master/output_database"
SOURCES = {   # database: (url, file name as a user would have it)
    "co2": ("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv", "owid-co2-data.csv"),
    "music_store": ("https://github.com/lerocha/chinook-database/releases/latest/download/Chinook_Sqlite.sqlite",
                    "Chinook_Sqlite.sqlite"),
    "electricity": (ELSPOT, "Elspotpriser 2024.csv"),   # JSON from the API, saved as the CSV a user would download
    "befolkning": (f"{STATBANK}/FOLK1A/CSV?lang=da&OMR%C3%85DE=*&K%C3%98N=*&ALDER=*&Tid=2016K1,2021K1,2026K1",
                   "FOLK1A befolkning.csv"),
    "nye_biler": (f"{STATBANK}/BIL51/XLSX?lang=da&EJER=*&DRIV=*&Tid=*", "Nyregistrerede personbiler BIL51.xlsx"),
    "titanic": ("https://hbiostat.org/data/repo/titanic3.csv", "titanic3.csv"),
    "power_plants": (f"{WRI}/global_power_plant_database.csv", "global_power_plant_database.csv"),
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
    # written before any model was run on these four
    "befolkning": ("Population on the first day of each quarter, from Statistics Denmark (table FOLK1A): TID "
                   "2026K1 is 1 January 2026. OMRÅDE mixes three levels: 'Hele landet' is all of Denmark, the five "
                   "'Region ...' values are regions, the others are municipalities (København is Copenhagen; "
                   "Christiansø is listed on its own). KØN: 'I alt' both sexes, 'Mænd' men, 'Kvinder' women. ALDER "
                   "is text such as '45 år' (45 years); 'Alder i alt' is all ages together. INDHOLD is the number "
                   "of people."),
    "nye_biler": ("New passenger cars registered in Denmark each month, from Statistics Denmark (table BIL51). "
                  "column_1 is the owner: 'I alt' all owners, 'Husholdningerne' households, 'Erhvervene' businesses. "
                  "column_2 is the fuel: 'Drivmidler i alt' all fuels together, Benzin petrol, Diesel, El electric, "
                  "Benzinhybrid petrol hybrid, Dieselhybrid diesel hybrid, Brint hydrogen, N-gas natural gas, F-gas "
                  "LPG, Petroleum kerosene, Metanol methanol, Ætanol ethanol. Every other column is one month: "
                  "_2025M03 is March 2025. Empty cells are values not available."),
    "titanic": ("Passenger list of the Titanic (1912): 1,309 passengers, no crew. survived: 1 survived, 0 died. "
                "pclass: ticket class, 1 (first) to 3 (third). embarked: where the passenger boarded, C = Cherbourg, "
                "Q = Queenstown, S = Southampton. sibsp: number of siblings and spouses on board; parch: number of "
                "parents and children on board. fare in British pounds. age in years, with fractions for babies, "
                "empty when unknown. boat: the lifeboat, for those who got into one; body: body identification "
                "number, for victims whose body was recovered."),
    "power_plants": ("Global Power Plant Database (World Resources Institute, version 1.3): one row per power plant, "
                     "data up to 2019. country is the ISO 3-letter code (e.g. FIN for Finland), country_long the "
                     "name. capacity_mw is in megawatts (1 GW = 1,000 MW). primary_fuel is the main fuel. "
                     "generation_gwh_2013 ... generation_gwh_2019 are reported yearly generation in gigawatt-hours, "
                     "empty when not reported; estimated_generation_gwh_* are model estimates. commissioning_year "
                     "is the year the plant started operating, with decimals for plants built in stages, and empty "
                     "for about half of them."),
}

# Helpers for the questions on befolkning and nye_biler (there a month is a column, so a year adds 12 of them)
POP = "FOLK1A_befolkning"
AGES = "ALDER <> 'Alder i alt'"                                          # single ages, not the total
TOT = "KØN = 'I alt' AND ALDER = 'Alder i alt'"                          # everyone
MUN = "OMRÅDE <> 'Hele landet' AND OMRÅDE NOT LIKE 'Region %'"           # municipalities only
MUN_A = "a.OMRÅDE <> 'Hele landet' AND a.OMRÅDE NOT LIKE 'Region %'"
EL = "column_1 = 'I alt' AND column_2 = 'El'"
PETROL = "column_1 = 'I alt' AND column_2 = 'Benzin'"
ALL_MONTHS = [f"_{y}M{m:02d}" for y in range(2011, 2027) for m in range(1, 13) if (y, m) <= (2026, 11)]


def months(year: int, n: int = 12) -> list[str]:
    return [f"_{year}M{m:02d}" for m in range(1, n + 1)]


def total(cols: list[str]) -> str:
    return " + ".join(cols)


def unpivot(where: str, cols: list[str]) -> str:
    """One row per month column: (month, n)."""
    return " UNION ALL ".join(f"SELECT '{c[1:]}' AS month, {c} AS n FROM BIL51 WHERE {where}" for c in cols)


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
    # added with four more databases; the first 34 keep their numbers
    ('befolkning', 'simple',
     'How many people lived in Denmark on 1 January 2026?',
     f"SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Hele landet' AND {TOT} AND TID = '2026K1'",
     '[(6025603,)]'),
    ('befolkning', 'simple',
     'What was the population of Aarhus at the start of 2026?',
     f"SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Aarhus' AND {TOT} AND TID = '2026K1'",
     '[(378361,)]'),
    ('befolkning', 'simple',
     'How many women lived in Copenhagen municipality at the start of 2021?',
     f"SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'København' AND KØN = 'Kvinder' AND ALDER = 'Alder i alt' AND TID = '2021K1'",
     '[(323333,)]'),
    ('befolkning', 'simple',
     'Hvor mange mænd boede i Odense i starten af 2016?',
     f"SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Odense' AND KØN = 'Mænd' AND ALDER = 'Alder i alt' AND TID = '2016K1'",
     '[(98019,)]'),
    ('befolkning', 'simple',
     'How many 100-year-olds lived in Denmark at the start of 2026?',
     f"SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Hele landet' AND KØN = 'I alt' AND ALDER = '100 år' AND TID = '2026K1'",
     '[(499,)]'),
    ('befolkning', 'moderate',
     'Which region had the most inhabitants at the start of 2026?',
     f"SELECT OMRÅDE FROM {POP} WHERE OMRÅDE LIKE 'Region %' AND {TOT} AND TID = '2026K1' ORDER BY INDHOLD DESC LIMIT 1",
     "[('Region Hovedstaden',)]"),
    ('befolkning', 'moderate',
     'Which municipality had the largest population at the start of 2026?',
     f"SELECT OMRÅDE FROM {POP} WHERE {MUN} AND {TOT} AND TID = '2026K1' ORDER BY INDHOLD DESC LIMIT 1",
     "[('København',)]"),
    ('befolkning', 'moderate',
     "By how many people did Denmark's population grow from the start of 2016 to the start of 2026?",
     f"SELECT (SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Hele landet' AND {TOT} AND TID = '2026K1') - (SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Hele landet' AND {TOT} AND TID = '2016K1')",
     '[(318352,)]'),
    ('befolkning', 'moderate',
     'How many children under 18 lived in Denmark at the start of 2026?',
     f"SELECT SUM(INDHOLD) FROM {POP} WHERE OMRÅDE = 'Hele landet' AND KØN = 'I alt' AND {AGES} AND CAST(ALDER AS INTEGER) < 18 AND TID = '2026K1'",
     '[(1135912,)]'),
    ('befolkning', 'moderate',
     "What percentage of Denmark's population were women at the start of 2026? Round to one decimal.",
     f"SELECT ROUND(100.0 * (SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Hele landet' AND KØN = 'Kvinder' AND ALDER = 'Alder i alt' AND TID = '2026K1') / (SELECT INDHOLD FROM {POP} WHERE OMRÅDE = 'Hele landet' AND {TOT} AND TID = '2026K1'), 1)",
     '[(50.3,)]'),
    ('befolkning', 'moderate',
     'Hvor mange personer på 65 år eller derover boede i Region Nordjylland i starten af 2026?',
     f"SELECT SUM(INDHOLD) FROM {POP} WHERE OMRÅDE = 'Region Nordjylland' AND KØN = 'I alt' AND {AGES} AND CAST(ALDER AS INTEGER) >= 65 AND TID = '2026K1'",
     '[(139886,)]'),
    ('befolkning', 'challenging',
     'Which municipality grew the most in percent from the start of 2016 to the start of 2026?',
     f"SELECT a.OMRÅDE FROM {POP} a JOIN {POP} b ON a.OMRÅDE = b.OMRÅDE AND b.KØN = 'I alt' AND b.ALDER = 'Alder i alt' AND b.TID = '2016K1' WHERE {MUN_A} AND a.KØN = 'I alt' AND a.ALDER = 'Alder i alt' AND a.TID = '2026K1' ORDER BY 1.0 * a.INDHOLD / b.INDHOLD DESC LIMIT 1",
     "[('Vallensbæk',)]"),
    ('befolkning', 'challenging',
     'What was the average age of the population of Denmark at the start of 2026, counting each person by their age in whole years? Round to one decimal.',
     f"SELECT ROUND(1.0 * SUM(CAST(ALDER AS INTEGER) * INDHOLD) / SUM(INDHOLD), 1) FROM {POP} WHERE OMRÅDE = 'Hele landet' AND KØN = 'I alt' AND {AGES} AND TID = '2026K1'",
     '[(42.2,)]'),
    ('befolkning', 'challenging',
     'Hvilken region havde flest indbyggere på 80 år eller derover i starten af 2026?',
     f"SELECT OMRÅDE FROM {POP} WHERE OMRÅDE LIKE 'Region %' AND KØN = 'I alt' AND {AGES} AND CAST(ALDER AS INTEGER) >= 80 AND TID = '2026K1' GROUP BY OMRÅDE ORDER BY SUM(INDHOLD) DESC LIMIT 1",
     "[('Region Hovedstaden',)]"),
    ('befolkning', 'challenging',
     'How many more men than women aged 20 to 29 lived in Denmark at the start of 2026?',
     f"SELECT SUM(CASE WHEN KØN = 'Mænd' THEN INDHOLD ELSE -INDHOLD END) FROM {POP} WHERE OMRÅDE = 'Hele landet' AND KØN IN ('Mænd', 'Kvinder') AND {AGES} AND CAST(ALDER AS INTEGER) BETWEEN 20 AND 29 AND TID = '2026K1'",
     '[(15115,)]'),
    ('befolkning', 'challenging',
     'In Region Hovedstaden, how many more people were there aged 0 to 17 in 2026 than in 2016?',
     f"SELECT SUM(CASE WHEN TID = '2026K1' THEN INDHOLD ELSE -INDHOLD END) FROM {POP} WHERE OMRÅDE = 'Region Hovedstaden' AND KØN = 'I alt' AND {AGES} AND CAST(ALDER AS INTEGER) < 18 AND TID IN ('2016K1', '2026K1')",
     '[(6515,)]'),
    ('nye_biler', 'simple',
     'How many new electric cars were registered in Denmark in March 2025?',
     "SELECT _2025M03 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'El'",
     '[(9828,)]'),
    ('nye_biler', 'simple',
     'How many new cars were registered in total in November 2026?',
     "SELECT _2026M11 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'Drivmidler i alt'",
     '[(21756,)]'),
    ('nye_biler', 'simple',
     'How many new diesel cars did households register in January 2020?',
     "SELECT _2020M01 FROM BIL51 WHERE column_1 = 'Husholdningerne' AND column_2 = 'Diesel'",
     '[(2078,)]'),
    ('nye_biler', 'simple',
     'Hvor mange nye benzinbiler blev indregistreret i december 2024?',
     "SELECT _2024M12 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'Benzin'",
     '[(5002,)]'),
    ('nye_biler', 'simple',
     'How many new petrol hybrid cars were registered in January 2022?',
     "SELECT _2022M01 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'Benzinhybrid'",
     '[(1194,)]'),
    ('nye_biler', 'moderate',
     'How many new electric cars were registered in 2024 in total?',
     f"SELECT {total(months(2024))} FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'El'",
     '[(89037,)]'),
    ('nye_biler', 'moderate',
     'What share of the new cars registered in October 2026 were electric, in percent? Round to one decimal.',
     "SELECT ROUND(100.0 * (SELECT _2026M10 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'El') / (SELECT _2026M10 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'Drivmidler i alt'), 1)",
     '[(88.2,)]'),
    ('nye_biler', 'moderate',
     'Did households or businesses register more new electric cars in June 2026?',
     "SELECT column_1 FROM BIL51 WHERE column_1 IN ('Husholdningerne', 'Erhvervene') AND column_2 = 'El' ORDER BY _2026M06 DESC LIMIT 1",
     "[('Husholdningerne',)]"),
    ('nye_biler', 'moderate',
     'Which fuel type, other than electric, had the most new registrations in November 2026?',
     "SELECT column_2 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 NOT IN ('Drivmidler i alt', 'El') ORDER BY _2026M11 DESC LIMIT 1",
     "[('Benzin',)]"),
    ('nye_biler', 'moderate',
     'How many new cars did businesses register in 2011 in total?',
     f"SELECT {total(months(2011))} FROM BIL51 WHERE column_1 = 'Erhvervene' AND column_2 = 'Drivmidler i alt'",
     '[(86448,)]'),
    ('nye_biler', 'moderate',
     'How many new petrol hybrid cars did households register from January to November 2026?',
     f"SELECT {total(months(2026, 11))} FROM BIL51 WHERE column_1 = 'Husholdningerne' AND column_2 = 'Benzinhybrid'",
     '[(393,)]'),
    ('nye_biler', 'challenging',
     'In which month of 2025 were the most new electric cars registered? Answer like 2025M03.',
     f"SELECT month FROM ({unpivot(EL, months(2025))}) ORDER BY n DESC LIMIT 1",
     "[('2025M12',)]"),
    ('nye_biler', 'challenging',
     'How many more new electric cars were registered in 2025 than in 2024?',
     f"SELECT ({total(months(2025))}) - ({total(months(2024))}) FROM BIL51 WHERE column_1 = 'I alt' AND column_2 = 'El'",
     '[(37372,)]'),
    ('nye_biler', 'challenging',
     'In 2015, were more new petrol cars or diesel cars registered?',
     f"SELECT column_2 FROM BIL51 WHERE column_1 = 'I alt' AND column_2 IN ('Benzin', 'Diesel') ORDER BY {total(months(2015))} DESC LIMIT 1",
     "[('Benzin',)]"),
    ('nye_biler', 'challenging',
     'In which month were more new electric cars than petrol cars registered for the first time? Answer like 2025M03.',
     f"SELECT e.month FROM ({unpivot(EL, ALL_MONTHS)}) e JOIN ({unpivot(PETROL, ALL_MONTHS)}) b ON b.month = e.month WHERE e.n > b.n ORDER BY e.month LIMIT 1",
     "[('2022M12',)]"),
    ('titanic', 'simple',
     'How many passengers survived?',
     "SELECT COUNT(*) FROM titanic3 WHERE survived = 1",
     '[(500,)]'),
    ('titanic', 'simple',
     'How many passengers boarded in Queenstown?',
     "SELECT COUNT(*) FROM titanic3 WHERE embarked = 'Q'",
     '[(123,)]'),
    ('titanic', 'simple',
     'How many first-class passengers were there?',
     "SELECT COUNT(*) FROM titanic3 WHERE pclass = 1",
     '[(323,)]'),
    ('titanic', 'simple',
     'What was the highest fare paid?',
     "SELECT MAX(fare) FROM titanic3",
     '[(512.3292,)]'),
    ('titanic', 'simple',
     'For how many passengers is the age unknown?',
     "SELECT COUNT(*) FROM titanic3 WHERE age IS NULL",
     '[(263,)]'),
    ('titanic', 'moderate',
     'What percentage of female passengers survived? Round to one decimal.',
     "SELECT ROUND(100.0 * SUM(survived) / COUNT(*), 1) FROM titanic3 WHERE sex = 'female'",
     '[(72.7,)]'),
    ('titanic', 'moderate',
     'How many children under 10 survived?',
     "SELECT COUNT(*) FROM titanic3 WHERE age < 10 AND survived = 1",
     '[(50,)]'),
    ('titanic', 'moderate',
     'How many passengers travelled without any siblings, spouse, parents or children on board?',
     "SELECT COUNT(*) FROM titanic3 WHERE sibsp = 0 AND parch = 0",
     '[(790,)]'),
    ('titanic', 'moderate',
     'What was the survival rate in third class, in percent? Round to one decimal.',
     "SELECT ROUND(100.0 * SUM(survived) / COUNT(*), 1) FROM titanic3 WHERE pclass = 3",
     '[(25.5,)]'),
    ('titanic', 'moderate',
     'What was the average fare in second class? Round to two decimals.',
     "SELECT ROUND(AVG(fare), 2) FROM titanic3 WHERE pclass = 2",
     '[(21.18,)]'),
    ('titanic', 'moderate',
     'For how many victims was the body recovered?',
     "SELECT COUNT(*) FROM titanic3 WHERE body IS NOT NULL",
     '[(121,)]'),
    ('titanic', 'moderate',
     'How many passengers had at least three parents or children on board with them?',
     "SELECT COUNT(*) FROM titanic3 WHERE parch >= 3",
     '[(24,)]'),
    ('titanic', 'challenging',
     'Among male passengers, which class had the highest survival rate?',
     "SELECT pclass FROM titanic3 WHERE sex = 'male' GROUP BY pclass ORDER BY AVG(survived) DESC LIMIT 1",
     '[(1,)]'),
    ('titanic', 'challenging',
     'What share of the passengers who boarded in Cherbourg survived, in percent? Round to one decimal.',
     "SELECT ROUND(100.0 * SUM(survived) / COUNT(*), 1) FROM titanic3 WHERE embarked = 'C'",
     '[(55.6,)]'),
    ('titanic', 'challenging',
     'How much older, on average, were the passengers who died than those who survived, counting only passengers with a known age? Round to two decimals.',
     "SELECT ROUND((SELECT AVG(age) FROM titanic3 WHERE survived = 0) - (SELECT AVG(age) FROM titanic3 WHERE survived = 1), 2)",
     '[(1.63,)]'),
    ('titanic', 'challenging',
     'What was the survival rate of third-class children under 12, in percent? Round to one decimal.',
     "SELECT ROUND(100.0 * SUM(survived) / COUNT(*), 1) FROM titanic3 WHERE pclass = 3 AND age < 12",
     '[(39.1,)]'),
    ('power_plants', 'simple',
     'How many power plants in Denmark are in the database?',
     "SELECT COUNT(*) FROM global_power_plant_database WHERE country = 'DNK'",
     '[(47,)]'),
    ('power_plants', 'simple',
     'What is the largest power plant in the world by capacity?',
     "SELECT name FROM global_power_plant_database ORDER BY capacity_mw DESC LIMIT 1",
     "[('Three Gorges Dam',)]"),
    ('power_plants', 'simple',
     'What is the total capacity of nuclear power plants in France, in MW?',
     "SELECT SUM(capacity_mw) FROM global_power_plant_database WHERE country = 'FRA' AND primary_fuel = 'Nuclear'",
     '[(63130.0,)]'),
    ('power_plants', 'simple',
     'How many solar power plants in Germany are listed?',
     "SELECT COUNT(*) FROM global_power_plant_database WHERE country = 'DEU' AND primary_fuel = 'Solar'",
     '[(735,)]'),
    ('power_plants', 'simple',
     'How many nuclear power plants are there in the United States?',
     "SELECT COUNT(*) FROM global_power_plant_database WHERE country = 'USA' AND primary_fuel = 'Nuclear'",
     '[(58,)]'),
    ('power_plants', 'moderate',
     'Which country has the most wind power capacity?',
     "SELECT country_long FROM global_power_plant_database WHERE primary_fuel = 'Wind' GROUP BY country_long ORDER BY SUM(capacity_mw) DESC LIMIT 1",
     "[('United States of America',)]"),
    ('power_plants', 'moderate',
     'What is the total capacity of all coal power plants in the world, in gigawatts? Round to one decimal.',
     "SELECT ROUND(SUM(capacity_mw) / 1000, 1) FROM global_power_plant_database WHERE primary_fuel = 'Coal'",
     '[(1965.5,)]'),
    ('power_plants', 'moderate',
     'How many power plants were commissioned in 2015 or later?',
     "SELECT COUNT(*) FROM global_power_plant_database WHERE commissioning_year >= 2015",
     '[(3826,)]'),
    ('power_plants', 'moderate',
     'What percentage of the total capacity in the database is hydro? Round to one decimal.',
     "SELECT ROUND(100.0 * SUM(CASE WHEN primary_fuel = 'Hydro' THEN capacity_mw ELSE 0 END) / SUM(capacity_mw), 1) FROM global_power_plant_database",
     '[(18.5,)]'),
    ('power_plants', 'moderate',
     'What is the average capacity of wind farms in the United Kingdom, in MW? Round to one decimal.',
     "SELECT ROUND(AVG(capacity_mw), 1) FROM global_power_plant_database WHERE country = 'GBR' AND primary_fuel = 'Wind'",
     '[(29.7,)]'),
    ('power_plants', 'moderate',
     'What is the capacity of the largest power plant in Denmark, in MW?',
     "SELECT MAX(capacity_mw) FROM global_power_plant_database WHERE country = 'DNK'",
     '[(815.0,)]'),
    ('power_plants', 'challenging',
     'Which country has the most power plants of 1,000 MW or more?',
     "SELECT country_long FROM global_power_plant_database WHERE capacity_mw >= 1000 GROUP BY country_long ORDER BY COUNT(*) DESC LIMIT 1",
     "[('China',)]"),
    ('power_plants', 'challenging',
     'Among countries with at least 10,000 MW of capacity in total, which has the highest share of wind and solar capacity?',
     "SELECT country_long FROM global_power_plant_database GROUP BY country_long HAVING SUM(capacity_mw) >= 10000 ORDER BY SUM(CASE WHEN primary_fuel IN ('Wind', 'Solar') THEN capacity_mw ELSE 0 END) / SUM(capacity_mw) DESC LIMIT 1",
     "[('Portugal',)]"),
    ('power_plants', 'challenging',
     'How much electricity did all US nuclear power plants generate in 2019, in GWh? Round to the nearest whole number.',
     "SELECT ROUND(SUM(generation_gwh_2019)) FROM global_power_plant_database WHERE country = 'USA' AND primary_fuel = 'Nuclear'",
     '[(807146.0,)]'),
    ('power_plants', 'challenging',
     'Which fuel has the largest total capacity among plants commissioned in 2010 or later?',
     "SELECT primary_fuel FROM global_power_plant_database WHERE commissioning_year >= 2010 GROUP BY primary_fuel ORDER BY SUM(capacity_mw) DESC LIMIT 1",
     "[('Coal',)]"),
    ('power_plants', 'challenging',
     'What is the total capacity of gas power plants in India, in GW? Round to one decimal.',
     "SELECT ROUND(SUM(capacity_mw) / 1000, 1) FROM global_power_plant_database WHERE country = 'IND' AND primary_fuel = 'Gas'",
     '[(24.9,)]'),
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
    found = {}   # what importing found that the data no longer shows (title lines), as the app keeps it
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
    auto = {db: suggest_notes(LocalExecutor(OUT / "databases" / db / f"{db}.sqlite"), found.get(db)) for db in SOURCES}
    with_auto = [{**it, "evidence": auto[it["db_id"]]} for it in items]
    (OUT / "questions_autonotes.json").write_text(json.dumps(with_auto, indent=1, ensure_ascii=False) + "\n")
    # as in the app after the user accepted the suggestions and added their own: both
    with_both = [{**it, "evidence": NOTES[it["db_id"]] + "\n" + auto[it["db_id"]]} for it in items]
    (OUT / "questions_bothnotes.json").write_text(json.dumps(with_both, indent=1, ensure_ascii=False) + "\n")
    # saved queries: the right SQL of every other question on the same database, chosen as in the app
    notes = {"saved": dict.fromkeys(SOURCES, ""), "autosaved": auto,
             "bothsaved": {db: NOTES[db] + "\n" + auto[db] for db in SOURCES}}
    for name, by_db in notes.items():
        rows = [{**it, "evidence": compose_hint(by_db[it["db_id"]], "", similar(it["question"], [
            {"question": o["question"], "sql": o["SQL"]} for o in items if o["db_id"] == it["db_id"] and o is not it]))}
            for it in items]
        (OUT / f"questions_{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(items)} questions, {changed} with a changed answer -> {OUT / 'questions.json'}")


if __name__ == "__main__":
    main()
