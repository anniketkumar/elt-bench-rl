"""Generate the tiny ELT-Bench-shaped benchmark used by the local tests.

It has the same layout as uiuc-kang-lab/ELT-Bench (elt-bench/<destination>/<task>,
elt-bench/schemas, evaluation/table.json, evaluation/sort_key.json, and ground
truth in a separate folder), with one task, ``shop``, whose sources are CSV
files and whose destination is DuckDB.

Run from the repository root:  python tests/fixtures/make_mini_bench.py
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from datetime import date, timedelta
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).parent / "mini_bench"
TASK = "shop"
CITIES = ["Champaign", "Urbana", "Chicago", "Peoria", "Springfield"]
STATUSES = ["completed", "completed", "completed", "returned", "cancelled"]

DATA_MODEL = {
    "models": [
        {
            "name": "customer_summary",
            "description": "Each record represents a customer.",
            "columns": [
                {"name": "customer_id", "description": "Unique identifier of the customer."},
                {"name": "customer_name", "description": "Full name of the customer."},
                {
                    "name": "num_orders",
                    "description": "Number of orders the customer placed, of any status. 0 if none.",
                },
                {
                    "name": "total_spent",
                    "description": "Sum of the amounts of the customer's completed orders, rounded to 2 decimals. 0 if none.",
                },
                {
                    "name": "largest_order_id",
                    "description": "Id of the customer's completed order with the highest amount, ties broken by the smaller order id. NULL if no completed order.",
                },
                {
                    "name": "is_repeat_customer",
                    "description": "1 if the customer has at least 2 completed orders, otherwise 0.",
                },
            ],
        },
        {
            "name": "city_stats",
            "description": "Each record represents a city with at least one customer.",
            "columns": [
                {"name": "city", "description": "Name of the city."},
                {"name": "num_customers", "description": "Number of customers living in the city."},
                {
                    "name": "avg_completed_amount",
                    "description": "Average amount of completed orders placed by customers of the city, rounded to 2 decimals. NULL if none.",
                },
                {
                    "name": "top_customer_id",
                    "description": "Customer of the city with the highest total completed amount, ties broken by the smaller customer id.",
                },
            ],
        },
    ]
}

SCHEMAS = {
    "customers": [
        ("customer_id", "unique id of the customer"),
        ("first_name", "first name of the customer"),
        ("last_name", "last name of the customer"),
        ("city", "city the customer lives in"),
        ("signup_date", "date the customer signed up"),
    ],
    "orders": [
        ("order_id", "unique id of the order"),
        ("customer_id", "id of the customer who placed the order"),
        ("order_date", "date of the order"),
        ("amount", "order amount in USD"),
        ("status", "order status: completed, returned or cancelled"),
    ],
}

GOLD_SQL = {
    "customer_summary": """
WITH completed AS (
    SELECT * FROM {s}.orders WHERE status = 'completed'
), ranked AS (
    SELECT customer_id, order_id,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC, order_id ASC) AS rn
    FROM completed
)
SELECT c.customer_id,
       c.first_name || ' ' || c.last_name AS customer_name,
       (SELECT COUNT(*) FROM {s}.orders o WHERE o.customer_id = c.customer_id) AS num_orders,
       COALESCE((SELECT ROUND(SUM(amount), 2) FROM completed o WHERE o.customer_id = c.customer_id), 0) AS total_spent,
       r.order_id AS largest_order_id,
       CASE WHEN (SELECT COUNT(*) FROM completed o WHERE o.customer_id = c.customer_id) >= 2 THEN 1 ELSE 0 END AS is_repeat_customer
FROM {s}.customers c
LEFT JOIN ranked r ON r.customer_id = c.customer_id AND r.rn = 1
ORDER BY c.customer_id
""",
    "city_stats": """
WITH spend AS (
    SELECT c.city, c.customer_id, COALESCE(SUM(o.amount), 0) AS spent
    FROM {s}.customers c
    LEFT JOIN {s}.orders o ON o.customer_id = c.customer_id AND o.status = 'completed'
    GROUP BY c.city, c.customer_id
), top AS (
    SELECT city, customer_id,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY spent DESC, customer_id ASC) AS rn
    FROM spend
)
SELECT c.city,
       COUNT(DISTINCT c.customer_id) AS num_customers,
       ROUND(AVG(o.amount), 2) AS avg_completed_amount,
       MAX(t.customer_id) AS top_customer_id
FROM {s}.customers c
LEFT JOIN {s}.orders o ON o.customer_id = c.customer_id AND o.status = 'completed'
JOIN top t ON t.city = c.city AND t.rn = 1
GROUP BY c.city
ORDER BY c.city
""",
}


def main() -> None:
    rng = random.Random(7)
    if ROOT.exists():
        shutil.rmtree(ROOT)
    task_dir = ROOT / "elt-bench" / "duckdb" / TASK
    (task_dir / "sources").mkdir(parents=True)

    first = ["Ada", "Ben", "Chen", "Dana", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jia"]
    last = ["Smith", "Patel", "Garcia", "Kim", "Nguyen", "Okafor", "Rossi", "Silva"]
    customers = []
    for cid in range(1, 41):
        signup = date(2023, 1, 1) + timedelta(days=rng.randrange(365))
        customers.append([cid, rng.choice(first), rng.choice(last), rng.choice(CITIES), signup.isoformat()])
    orders = []
    for oid in range(1001, 1201):
        # Skew orders toward the first customers so that a few customers have none.
        cid = rng.randrange(1, 46)
        if cid > 40:
            cid = rng.randrange(1, 36)
        day = date(2024, 1, 1) + timedelta(days=rng.randrange(300))
        amount = round(rng.choice([19.99, 5.5, 120.0]) * rng.randrange(1, 6), 2)
        orders.append([oid, cid, day.isoformat(), f"{amount:.2f}", rng.choice(STATUSES)])

    for name, rows in (("customers", customers), ("orders", orders)):
        with open(task_dir / "sources" / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([c for c, _ in SCHEMAS[name]])
            w.writerows(rows)

    config = {
        "flat_files": [
            {"format": "csv", "path": f"sources/{t}.csv", "sync_mode": "full_refresh_append", "table": t}
            for t in ("customers", "orders")
        ],
        "duckdb": {"config": {}},
    }
    (task_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (task_dir / "data_model.yaml").write_text(yaml.safe_dump(DATA_MODEL, sort_keys=False))

    schema_dir = ROOT / "elt-bench" / "schemas" / TASK
    schema_dir.mkdir(parents=True)
    for table, cols in SCHEMAS.items():
        with open(schema_dir / f"{table}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["column_name", "column_description"])
            w.writerows(cols)

    eval_dir = ROOT / "evaluation"
    eval_dir.mkdir()
    (eval_dir / "table.json").write_text(
        json.dumps({TASK: {"customers": len(customers), "orders": len(orders)}}, indent=2)
    )
    (eval_dir / "sort_key.json").write_text(
        json.dumps({TASK: {"customer_summary": ["customer_id"], "city_stats": ["city"]}}, indent=2)
    )

    # Ground truth and the reference dbt models (used only by the tests' scripted agent).
    gt_dir = ROOT / "ground_truth" / TASK
    gt_dir.mkdir(parents=True)
    sol_dir = ROOT / "reference_solution" / TASK
    sol_dir.mkdir(parents=True)
    con = duckdb.connect()
    con.execute(f"CREATE SCHEMA {TASK}")
    for t in ("customers", "orders"):
        con.execute(
            f"CREATE TABLE {TASK}.{t} AS SELECT * FROM read_csv_auto('{task_dir / 'sources' / t}.csv', header=true)"
        )
    for model, sql in GOLD_SQL.items():
        con.execute(sql.format(s=TASK)).df().to_csv(gt_dir / f"{model}.csv", index=False)
        (sol_dir / f"{model}.sql").write_text(sql.format(s=TASK).strip() + "\n")
    print(f"Wrote {ROOT}")


if __name__ == "__main__":
    main()
