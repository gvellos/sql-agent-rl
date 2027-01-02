"""The total-rows check: an answer that counts total rows ('I alt') with the rows they add up is sent back once,
and only when the total rows change its result."""

import sqlite3

import pytest

from sql_agent.env import (
    TOTALS_SENT_BACK,
    SQLEnv,
    counts_totals,
    unfiltered_totals,
    without_totals,
)
from sql_agent.executor import LocalExecutor
from sql_agent.profile import total_rows


@pytest.fixture
def pop_db(tmp_path):
    """Population by area and sex, with a national total, two regions and 'I alt' (both sexes) rows."""
    people = {"Aalborg": (10, 12), "Odense": (9, 11), "Esbjerg": (5, 6), "Vejle": (4, 4)}
    region = {"Aalborg": "Region Nord", "Odense": "Region Syd", "Esbjerg": "Region Syd", "Vejle": "Region Syd"}
    rows = []
    for town, (m, k) in people.items():
        rows += [(town, "Mænd", m), (town, "Kvinder", k), (town, "I alt", m + k)]
    for r in sorted(set(region.values())):
        towns = [t for t in people if region[t] == r]
        m, k = sum(people[t][0] for t in towns), sum(people[t][1] for t in towns)
        rows += [(r, "Mænd", m), (r, "Kvinder", k), (r, "I alt", m + k)]
    m, k = sum(v[0] for v in people.values()), sum(v[1] for v in people.values())
    rows += [("Hele landet", "Mænd", m), ("Hele landet", "Kvinder", k), ("Hele landet", "I alt", m + k)]
    db = tmp_path / "pop.sqlite"
    conn = sqlite3.connect(db)
    conn.execute('CREATE TABLE pop ("OMRÅDE" TEXT, "KØN" TEXT, people INTEGER)')
    conn.executemany("INSERT INTO pop VALUES (?, ?, ?)", rows)
    conn.commit()
    conn.close()
    return db


def test_finds_the_total_rows_the_notes_find(pop_db):
    found = total_rows(LocalExecutor(pop_db))
    assert found == {"pop": {"OMRÅDE": ["Hele landet", "Region Nord", "Region Syd"], "KØN": ["I alt"]}}


def test_only_queries_that_add_up_and_never_name_the_column(pop_db):
    totals = total_rows(LocalExecutor(pop_db))
    assert [c for _, c, _ in unfiltered_totals("SELECT SUM(people) FROM pop WHERE OMRÅDE = 'Odense'", totals)] \
        == ["KØN"]
    assert unfiltered_totals("SELECT SUM(people) FROM pop WHERE KØN = 'I alt' AND OMRÅDE = 'Odense'", totals) == []
    assert unfiltered_totals('SELECT sum(people) FROM pop WHERE "kØn" = \'Mænd\' AND OMRÅDE = \'Odense\'',
                             totals) == []
    assert unfiltered_totals("SELECT DISTINCT OMRÅDE FROM pop", totals) == []       # adds nothing up
    assert unfiltered_totals("SELECT SUM(people) FROM other", totals) == []          # another table


def test_hiding_the_totals_keeps_an_existing_with(pop_db):
    found = [("pop", "KØN", ["I alt"])]
    sql = without_totals("WITH x AS (SELECT 1 AS one) SELECT SUM(people) FROM pop, x WHERE OMRÅDE = 'Odense'", found)
    assert sql.startswith('WITH "pop" AS (SELECT * FROM main."pop" WHERE COALESCE("KØN" NOT IN (\'I alt\'), 1)), x AS')
    assert LocalExecutor(pop_db).query(sql).rows == [(20,)]


def test_sent_back_only_when_the_totals_change_the_answer(pop_db):
    ex, totals = LocalExecutor(pop_db), total_rows(LocalExecutor(pop_db))
    # counts Odense twice: men + women + 'I alt'
    assert counts_totals(ex, "SELECT SUM(people) FROM pop WHERE OMRÅDE = 'Odense'", totals)
    # the ranking doesn't change when every town is counted twice: no reason to send it back
    assert not counts_totals(ex, "SELECT OMRÅDE FROM pop WHERE OMRÅDE NOT LIKE 'Region%' AND OMRÅDE <> 'Hele landet' "
                                 "GROUP BY OMRÅDE ORDER BY SUM(people) DESC LIMIT 1", totals)
    # a query that fails once rewritten is never sent back
    assert not counts_totals(ex, "SELECT SUM(people) FROM pop WHERE OMRÅDE = 'Odense' AND", totals)


def test_the_environment_sends_it_back_once(pop_db):
    env = SQLEnv(pop_db, check_totals=total_rows(LocalExecutor(pop_db)))
    wrong = "SELECT SUM(people) FROM pop WHERE OMRÅDE = 'Odense'"
    first = env.call("submit_answer", {"query": wrong})
    assert first.is_error and not first.done and first.content.startswith(TOTALS_SENT_BACK)
    assert "KØN ('I alt' holds the total of its other rows)" in first.content and env.submitted_sql is None
    second = env.call("submit_answer", {"query": wrong})   # once only: the model may know better
    assert second.done and env.submitted_sql == wrong and env.totals_sent_back


def test_off_by_default(pop_db):
    env = SQLEnv(pop_db)
    assert env.call("submit_answer", {"query": "SELECT SUM(people) FROM pop WHERE OMRÅDE = 'Odense'"}).done


def test_run_sql_warns_without_using_a_turn(pop_db):
    env = SQLEnv(pop_db, warn_totals=total_rows(LocalExecutor(pop_db)))
    r = env.call("run_sql", {"query": "SELECT SUM(people) FROM pop WHERE OMRÅDE = 'Odense'"})
    assert not r.is_error and r.content.startswith("SUM(people)\n40") and "Warning: this query adds up" in r.content
    fine = env.call("run_sql", {"query": "SELECT SUM(people) FROM pop WHERE OMRÅDE = 'Odense' AND KØN = 'I alt'"})
    assert "Warning" not in fine.content
