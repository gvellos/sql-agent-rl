"""Choosing saved queries for a question, and the hint they make."""

from sql_agent.saved import HEADER, as_hint, compose_hint, key, similar

SAVED = [
    {"question": "How many people lived in Aarhus in 2026?", "sql": "SELECT 1"},
    {"question": "How many cars were registered in 2025?", "sql": "SELECT 2"},
    {"question": "Hvor mange boede i Aarhus i 2021?", "sql": "SELECT 3"},
    {"question": "Which fuel type is most common?", "sql": "SELECT 4"},
]


def test_rare_shared_words_count_most():
    got = [x["sql"] for x in similar("How many people lived in Odense in 2026?", SAVED)]
    assert got[0] == "SELECT 1"                      # people, lived, 2026
    assert "SELECT 4" not in got                     # shares no word that isn't a stop word
    assert [x["sql"] for x in similar("Hvor mange boede i Aarhus?", SAVED, k=1)] == ["SELECT 3"]
    assert similar("What is the weather?", SAVED) == []
    assert similar("anything", []) == []


def test_a_later_save_wins_a_tie():
    same = [{"question": "Total sales?", "sql": "old"}, {"question": "Total sales!", "sql": "new"}]
    assert similar("total sales", same, k=1)[0]["sql"] == "new"


def test_hint_text_and_limit():
    hint = as_hint(SAVED[:2])
    assert hint.startswith(HEADER) and "Question: How many cars were registered in 2025?\nSQL: SELECT 2" in hint
    long = [{"question": "q1", "sql": "x" * 5000}, {"question": "q2", "sql": "SELECT 2"}]
    assert "q1" not in as_hint(long) and "q2" in as_hint(long)        # too long to show
    assert as_hint([]) == "" and compose_hint(" notes ", "", []) == "notes"
    assert compose_hint("notes", "this question", SAVED[:1]).split("\n")[:3] == ["notes", "this question", HEADER]


def test_same_question_key():
    assert key("How many cars?") == key("how  many cars") != key("How many vans?")
