"""Build a small, deterministic 'shop' database + 12 questions in BIRD format.

Used for unit tests and quick local smoke runs without downloading BIRD.
    python scripts/make_toy_db.py
"""

from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

ROOT = Path("data/toy")
DB = ROOT / "databases" / "shop" / "shop.sqlite"

QUESTIONS = [
    ("How many customers are there?", "", "SELECT COUNT(*) FROM customers", "simple"),
    ("How many customers live in Denmark?", "", "SELECT COUNT(*) FROM customers WHERE country = 'Denmark'", "simple"),
    ("List the names of products in the 'Electronics' category.", "",
     "SELECT name FROM products WHERE category = 'Electronics'", "simple"),
    ("What is the most expensive product? Give its name.", "",
     "SELECT name FROM products ORDER BY price DESC LIMIT 1", "simple"),
    ("How many orders were placed in 2025?", "Order dates are stored as 'YYYY-MM-DD'.",
     "SELECT COUNT(*) FROM orders WHERE strftime('%Y', order_date) = '2025'", "moderate"),
    ("What is the total revenue of all orders?", "Revenue = quantity * unit_price over order items.",
     "SELECT SUM(quantity * unit_price) FROM order_items", "moderate"),
    ("Which country's customers placed the most orders? If several countries are tied, list all of them.", "",
     ("WITH counts AS (SELECT c.country, COUNT(*) AS n FROM orders o JOIN customers c ON o.customer_id = c.id "
      "GROUP BY c.country) SELECT country FROM counts WHERE n = (SELECT MAX(n) FROM counts)"), "moderate"),
    ("What is the average price of products in each category? Return category and average price.", "",
     "SELECT category, AVG(price) FROM products GROUP BY category", "moderate"),
    ("Name the customer who spent the most money in total.", "Spending = quantity * unit_price over order items.",
     ("SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id "
      "JOIN order_items oi ON oi.order_id = o.id GROUP BY c.id ORDER BY SUM(oi.quantity * oi.unit_price) DESC LIMIT 1"),
     "challenging"),
    ("Which products have never been ordered? List their names.", "",
     "SELECT name FROM products WHERE id NOT IN (SELECT product_id FROM order_items)", "challenging"),
    ("How many customers placed at least 3 orders?", "",
     "SELECT COUNT(*) FROM (SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*) >= 3)", "challenging"),
    ("What was the total revenue from the 'Books' category in 2024?",
     "Revenue = quantity * unit_price; dates are 'YYYY-MM-DD'.",
     ("SELECT SUM(oi.quantity * oi.unit_price) FROM order_items oi JOIN products p ON oi.product_id = p.id "
      "JOIN orders o ON oi.order_id = o.id WHERE p.category = 'Books' AND strftime('%Y', o.order_date) = '2024'"),
     "challenging"),
]


def build() -> None:
    rng = random.Random(0)
    DB.parent.mkdir(parents=True, exist_ok=True)
    DB.unlink(missing_ok=True)
    conn = sqlite3.connect(DB)
    conn.executescript("""
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT, signup_date TEXT);
        CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), order_date TEXT);
        CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(id),
                                  product_id INTEGER REFERENCES products(id), quantity INTEGER, unit_price REAL);
    """)
    countries = ["Denmark", "Greece", "Germany", "Sweden", "France"]
    first = ["Anna", "Lars", "Maria", "Nikos", "Sofie", "Jonas", "Elena", "Mads", "Ida", "Kostas", "Emma", "Felix"]
    for i, n in enumerate(first, 1):
        conn.execute("INSERT INTO customers VALUES (?,?,?,?)",
                     (i, f"{n} {chr(65 + i)}.", rng.choice(countries), f"2023-{rng.randint(1, 12):02d}-01"))
    products = [("Laptop", "Electronics", 999.0), ("Headphones", "Electronics", 149.0), ("Phone", "Electronics", 699.0),
                ("Novel", "Books", 15.0), ("Cookbook", "Books", 25.0), ("Textbook", "Books", 80.0),
                ("Desk", "Furniture", 250.0), ("Chair", "Furniture", 120.0), ("Lamp", "Furniture", 45.0),
                ("Monitor", "Electronics", 299.0)]
    for i, (name, cat, price) in enumerate(products, 1):
        conn.execute("INSERT INTO products VALUES (?,?,?,?)", (i, name, cat, price))
    item_id = 1
    for oid in range(1, 41):
        conn.execute("INSERT INTO orders VALUES (?,?,?)",
                     (oid, rng.randint(1, len(first)), f"{rng.choice([2024, 2025])}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"))
        for pid in rng.sample(range(1, 9), rng.randint(1, 3)):  # products 9-10 never ordered
            conn.execute("INSERT INTO order_items VALUES (?,?,?,?,?)",
                         (item_id, oid, pid, rng.randint(1, 3), products[pid - 1][2]))
            item_id += 1
    conn.commit()
    conn.close()

    items = [{"question_id": i, "db_id": "shop", "question": q, "evidence": e, "SQL": s, "difficulty": d}
             for i, (q, e, s, d) in enumerate(QUESTIONS)]
    (ROOT / "questions.json").write_text(json.dumps(items, indent=2))
    print(f"Wrote {DB} and {len(items)} questions to {ROOT / 'questions.json'}")


if __name__ == "__main__":
    build()
