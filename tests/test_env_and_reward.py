from conftest import TOY_QUESTIONS

from sql_agent.data import load_examples
from sql_agent.env import SQLEnv
from sql_agent.reward import execution_match, shaped_reward


def test_tools_explore_schema(toy_db):
    env = SQLEnv(toy_db)
    assert env.call("list_tables", {}).content.split("\n") == ["customers", "order_items", "orders", "products"]
    desc = env.call("describe_table", {"table": "orders"}).content
    assert "customer_id INTEGER -> customers.id" in desc
    assert env.call("describe_table", {"table": "nope"}).is_error


def test_writes_and_multiple_statements_are_blocked(toy_db):
    env = SQLEnv(toy_db)
    for q in ["DELETE FROM customers", "DROP TABLE orders", "SELECT 1; DELETE FROM customers",
              "WITH x AS (SELECT 1) DELETE FROM customers"]:
        assert env.call("run_sql", {"query": q}).is_error, q
    assert "12" in env.call("run_sql", {"query": "SELECT COUNT(*) FROM customers"}).content


def test_run_sql_truncates_rows(toy_db):
    res = SQLEnv(toy_db).call("run_sql", {"query": "SELECT * FROM order_items"})
    assert "showing first 20" in res.content


def test_submit_answer_ends_episode(toy_db):
    env = SQLEnv(toy_db)
    assert env.call("submit_answer", {"query": "SELECT nonsense FROM nowhere"}).is_error
    res = env.call("submit_answer", {"query": "SELECT COUNT(*) FROM customers"})
    assert res.done and env.submitted_sql == "SELECT COUNT(*) FROM customers"


def test_execution_match_ignores_order_and_alias(toy_db):
    gold = "SELECT name FROM products WHERE category = 'Electronics'"
    assert execution_match("SELECT p.name AS n FROM products p WHERE p.category='Electronics' ORDER BY n DESC",
                           gold, toy_db)
    assert not execution_match("SELECT name FROM products", gold, toy_db)
    assert not execution_match("SELECT broken", gold, toy_db)
    assert not execution_match(None, gold, toy_db)


def test_all_gold_queries_run():
    examples = load_examples(TOY_QUESTIONS, TOY_QUESTIONS.parent / "databases")
    assert len(examples) == 12
    for ex in examples:
        assert execution_match(ex.gold_sql, ex.gold_sql, ex.db_path), ex.question


def test_shaped_reward_prefers_correct_and_short():
    assert shaped_reward(True, True, 3, False) > shaped_reward(True, True, 8, False)
    assert shaped_reward(True, True, 8, False) > shaped_reward(False, True, 2, False)


def test_broken_gold_query_raises_gold_error(toy_db):
    import pytest

    from sql_agent.reward import GoldError

    with pytest.raises(GoldError):
        execution_match("SELECT 1", "SELECT nonsense FROM nowhere", toy_db)
