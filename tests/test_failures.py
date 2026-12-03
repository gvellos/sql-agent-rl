"""Failure classification: each wrong answer gets the right outcome, on the toy database."""

from collections import Counter

from eval.failures import breakdown, classify

GOLD = "SELECT name FROM customers WHERE country = 'Denmark'"


def rec(sql, correct=False, stop="submitted", db_id="shop"):
    return {"gold_sql": GOLD, "submitted_sql": sql, "correct": correct, "stop": stop, "db_id": db_id}


def test_outcomes(toy_db):
    assert classify(rec(GOLD, correct=True), toy_db) == "correct"
    assert classify(rec(None, stop="no_tool_calls"), toy_db) == "text"
    assert classify(rec(None, stop="max_turns"), toy_db) == "max_turns"
    assert classify(rec("SELECT name, country FROM customers WHERE country = 'Denmark'"), toy_db) == "extra_columns"
    assert classify(rec("SELECT country FROM customers WHERE country = 'Denmark'"), toy_db) in {"columns", "values", "rows"}
    assert classify(rec("SELECT name, id FROM customers"), toy_db) == "columns"
    assert classify(rec("SELECT name FROM customers"), toy_db) == "rows"
    assert classify(rec("SELECT nope FROM customers"), toy_db) == "failed"
    assert classify({**rec(GOLD), "gold_error": "boom"}, toy_db) is None


def test_breakdown_counts(toy_db):
    root = toy_db.parent.parent
    c = breakdown([rec(GOLD, correct=True), rec("SELECT name FROM customers")], root)
    assert c == Counter({"correct": 1, "rows": 1})
