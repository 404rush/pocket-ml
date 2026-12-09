# SQL for Data Science Cheat Sheet

> Filter, join and aggregate in SQL, then hand clean tables to pandas. Every example runs on SQLite with no server.

---

## Setup

```python
import sqlite3
import pandas as pd

customers = pd.DataFrame({
    "customer_id": [1, 2, 3, 4],
    "name": ["Alice", "Bob", "Cara", "Dev"],
    "city": ["Delhi", "Mumbai", None, "Delhi"],
    "signup_date": ["2023-11-02", "2024-01-15", "2024-02-01", "2024-03-10"],
})
orders = pd.DataFrame({
    "order_id": [101, 102, 103, 104, 105, 106],
    "customer_id": [1, 1, 2, 3, 1, 2],
    "amount": [250.0, 100.0, 400.0, 150.0, 300.0, 50.0],
    "order_date": ["2024-01-05", "2024-02-10", "2024-01-20", "2024-03-01", "2024-03-12", "2024-03-15"],
})

conn = sqlite3.connect(":memory:")
customers.to_sql("customers", conn, index=False)
orders.to_sql("orders", conn, index=False)

def q(sql, **params):
    return pd.read_sql(sql, conn, params=params or None)
```

---

## Written Order vs Execution Order

You **write**: `SELECT → FROM → WHERE → GROUP BY → HAVING → ORDER BY → LIMIT`

The database **runs**: `FROM / JOIN → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT`

That is why a column alias from `SELECT` can't be used in `WHERE`, but can be used in `ORDER BY`.

---

## Select & Filter

```python
q("SELECT order_id, amount FROM orders")
q("SELECT DISTINCT customer_id FROM orders")
q("SELECT order_id, amount * 1.18 AS amount_with_tax FROM orders")
q("SELECT * FROM orders WHERE amount > 100 AND customer_id IN (1, 2)")
q("SELECT * FROM orders WHERE amount BETWEEN 100 AND 300")       # inclusive
q("SELECT * FROM orders WHERE order_date >= '2024-03-01'")       # ISO strings sort correctly
q("SELECT * FROM customers WHERE name LIKE 'A%'")                 # % any text, _ one character
q("SELECT * FROM customers WHERE city IS NULL")                   # never "= NULL"
q("SELECT * FROM orders ORDER BY amount DESC LIMIT 3")
q("SELECT * FROM orders ORDER BY amount DESC LIMIT 2 OFFSET 2")   # rows 3-4 (paging)
```

---

## Aggregation

```python
q("""
    SELECT customer_id,
           COUNT(*)            AS n_orders,
           SUM(amount)         AS revenue,
           ROUND(AVG(amount), 1) AS avg_order,
           MIN(order_date)     AS first_order,
           MAX(order_date)     AS last_order
    FROM orders
    GROUP BY customer_id
    HAVING SUM(amount) > 200
    ORDER BY revenue DESC
""")

q("SELECT COUNT(*) AS all_rows, COUNT(city) AS non_null_city, COUNT(DISTINCT city) AS cities FROM customers")
```

`WHERE` filters rows before grouping. `HAVING` filters groups after.

---

## Joins

```python
# INNER: only rows with a match on both sides
q("""
    SELECT o.order_id, c.name, o.amount
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
""")

# LEFT: every customer, with or without orders
q("""
    SELECT c.name, COUNT(o.order_id) AS n_orders, COALESCE(SUM(o.amount), 0) AS revenue
    FROM customers c
    LEFT JOIN orders o ON c.customer_id = o.customer_id
    GROUP BY c.customer_id, c.name
""")

# Anti-join: customers with NO orders
q("""
    SELECT c.*
    FROM customers c
    LEFT JOIN orders o ON c.customer_id = o.customer_id
    WHERE o.order_id IS NULL
""")

# Self-join: pairs of customers in the same city
q("""
    SELECT a.name AS customer, b.name AS neighbour
    FROM customers a
    JOIN customers b ON a.city = b.city AND a.customer_id < b.customer_id
""")
```

| Join | Keeps |
|------|-------|
| `INNER JOIN` | Matching rows only |
| `LEFT JOIN` | All left rows, NULLs where the right has no match |
| `RIGHT JOIN` | All right rows (SQLite 3.39+) |
| `FULL OUTER JOIN` | All rows from both sides (SQLite 3.39+) |
| `CROSS JOIN` | Every combination |

A filter on the right table inside `WHERE` turns a `LEFT JOIN` into an inner join. Put it in the `ON` clause instead.

---

## CASE WHEN, NULLs & Conditional Aggregation

```python
q("""
    SELECT order_id, amount,
           CASE WHEN amount >= 300 THEN 'large'
                WHEN amount >= 100 THEN 'medium'
                ELSE 'small' END AS size
    FROM orders
""")

q("SELECT name, COALESCE(city, 'Unknown') AS city FROM customers")     # first non-NULL value
q("SELECT NULLIF(0, 0) AS x")                                          # NULL when equal (avoids divide by zero)

# Pivot with conditional aggregation
q("""
    SELECT customer_id,
           SUM(CASE WHEN order_date LIKE '2024-01%' THEN amount ELSE 0 END) AS jan,
           SUM(CASE WHEN order_date LIKE '2024-02%' THEN amount ELSE 0 END) AS feb,
           SUM(CASE WHEN order_date LIKE '2024-03%' THEN amount ELSE 0 END) AS mar
    FROM orders
    GROUP BY customer_id
""")
```

---

## Subqueries & CTEs

```python
# Subquery in WHERE
q("SELECT * FROM orders WHERE amount > (SELECT AVG(amount) FROM orders)")

# EXISTS
q("""
    SELECT name FROM customers c
    WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND o.amount > 300)
""")

# CTEs: name each step, read top to bottom
q("""
    WITH totals AS (
        SELECT customer_id, SUM(amount) AS revenue
        FROM orders
        GROUP BY customer_id
    ),
    ranked AS (
        SELECT *, revenue * 1.0 / (SELECT SUM(revenue) FROM totals) AS share
        FROM totals
    )
    SELECT c.name, r.revenue, ROUND(r.share, 3) AS share
    FROM ranked r JOIN customers c USING (customer_id)
    ORDER BY revenue DESC
""")
```

---

## Window Functions

Compute across related rows without collapsing them.

```python
q("""
    SELECT customer_id, order_date, amount,
           SUM(amount)  OVER (PARTITION BY customer_id ORDER BY order_date) AS running_total,
           AVG(amount)  OVER (PARTITION BY customer_id)                     AS customer_avg,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date) AS order_number,
           LAG(amount)  OVER (PARTITION BY customer_id ORDER BY order_date) AS prev_amount,
           LEAD(order_date) OVER (PARTITION BY customer_id ORDER BY order_date) AS next_date
    FROM orders
""")

# Ranking: ties behave differently
q("""
    SELECT order_id, amount,
           ROW_NUMBER() OVER (ORDER BY amount DESC) AS row_num,    -- ties: 1,2,3,4 (order arbitrary)
           RANK()       OVER (ORDER BY amount DESC) AS rnk,        -- ties: 1,2,2,4
           DENSE_RANK() OVER (ORDER BY amount DESC) AS dense_rnk,  -- ties: 1,2,2,3
           NTILE(3)     OVER (ORDER BY amount DESC) AS tercile
    FROM orders
""")

# Top-N per group
q("""
    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC) AS rn
        FROM orders
    ) WHERE rn = 1
""")

# Moving average over the current row and the 2 before it
q("""
    SELECT order_date, amount,
           AVG(amount) OVER (ORDER BY order_date ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS ma3
    FROM orders
""")
```

---

## Dates & Strings (SQLite)

```python
q("""
    SELECT order_id,
           strftime('%Y-%m', order_date)                    AS month,
           strftime('%w', order_date)                       AS weekday,   -- 0 = Sunday
           julianday('2024-04-01') - julianday(order_date)  AS days_ago,
           date(order_date, '+30 days')                     AS due_date
    FROM orders
""")

q("SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) AS revenue FROM orders GROUP BY month")

q("SELECT UPPER(name), LENGTH(name), SUBSTR(name, 1, 3), name || ' (' || COALESCE(city, '?') || ')' FROM customers")
```

Date functions differ between databases. PostgreSQL uses `DATE_TRUNC('month', d)`, `EXTRACT(DOW FROM d)` and `d + INTERVAL '30 days'`.

---

## Set Operations

```python
q("SELECT customer_id FROM orders WHERE amount > 200 UNION SELECT customer_id FROM customers WHERE city = 'Delhi'")
q("SELECT customer_id FROM customers EXCEPT SELECT customer_id FROM orders")
q("SELECT customer_id FROM customers INTERSECT SELECT customer_id FROM orders")
```

`UNION` removes duplicates. `UNION ALL` keeps them and is faster.

---

## Common Analytics Queries

```python
# Month-over-month revenue growth
q("""
    WITH monthly AS (
        SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) AS revenue
        FROM orders GROUP BY month
    )
    SELECT month, revenue,
           ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
                 / LAG(revenue) OVER (ORDER BY month), 1) AS growth_pct
    FROM monthly
""")

# Customer features for a model (RFM: recency, frequency, monetary)
q("""
    SELECT customer_id,
           julianday('2024-04-01') - julianday(MAX(order_date)) AS recency_days,
           COUNT(*)    AS frequency,
           SUM(amount) AS monetary
    FROM orders
    GROUP BY customer_id
""")

# Duplicate check
q("SELECT customer_id, order_date, COUNT(*) AS n FROM orders GROUP BY 1, 2 HAVING COUNT(*) > 1")
```

---

## Parameters

```python
q("SELECT * FROM orders WHERE amount > :min_amount", min_amount=100)
pd.read_sql("SELECT * FROM orders WHERE customer_id = ?", conn, params=(1,))
```

Never build SQL with f-strings from user input. That is how SQL injection happens.

---

## Writing Back & Indexes

```python
summary = q("SELECT customer_id, SUM(amount) AS revenue FROM orders GROUP BY customer_id")
summary.to_sql("customer_revenue", conn, index=False, if_exists="replace")

conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id)")
q("EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer_id = 1")
```

---

## pandas ↔ SQL

| SQL | pandas |
|-----|--------|
| `SELECT a, b` | `df[["a", "b"]]` |
| `WHERE a > 5` | `df[df["a"] > 5]` or `df.query("a > 5")` |
| `ORDER BY a DESC` | `df.sort_values("a", ascending=False)` |
| `LIMIT 10` | `df.head(10)` |
| `DISTINCT` | `df.drop_duplicates()` |
| `GROUP BY k` + `SUM(v)` | `df.groupby("k")["v"].sum()` |
| `HAVING SUM(v) > 10` | `.groupby("k").filter(lambda g: g["v"].sum() > 10)` |
| `LEFT JOIN ... USING (k)` | `df1.merge(df2, on="k", how="left")` |
| `UNION ALL` | `pd.concat([df1, df2])` |
| `COALESCE(a, 0)` | `df["a"].fillna(0)` |
| `CASE WHEN` | `np.where` / `np.select` |
| `ROW_NUMBER() OVER (PARTITION BY k ORDER BY t)` | `df.sort_values("t").groupby("k").cumcount() + 1` |
| `SUM(v) OVER (PARTITION BY k ORDER BY t)` | `df.sort_values("t").groupby("k")["v"].cumsum()` |
| `LAG(v) OVER (PARTITION BY k ORDER BY t)` | `df.sort_values("t").groupby("k")["v"].shift(1)` |

---

## Real Databases

<!-- norun -->
```python
from sqlalchemy import create_engine, text

engine = create_engine("postgresql+psycopg://user:password@host:5432/dbname")   # pip install "psycopg[binary]"
df = pd.read_sql(text("SELECT * FROM orders WHERE amount > :m"), engine, params={"m": 100})
df.to_sql("orders_copy", engine, index=False, if_exists="append", chunksize=10_000)
```

Keep credentials in environment variables, not in code.

### DuckDB: SQL directly on DataFrames and files

<!-- norun -->
```python
import duckdb   # pip install duckdb
duckdb.sql("SELECT customer_id, SUM(amount) FROM orders GROUP BY 1").df()   # 'orders' is the pandas DataFrame
duckdb.sql("SELECT * FROM 'data/*.parquet' WHERE amount > 100").df()
```

---

## Common Mistakes

- `WHERE col = NULL` returns nothing. Use `IS NULL`.
- Joining on a non-unique key duplicates rows and inflates `SUM` and `COUNT`.
- `COUNT(*)` counts rows. `COUNT(col)` skips NULLs. `COUNT(DISTINCT col)` counts unique values.
- Integer division: in SQLite and PostgreSQL `1 / 2 = 0`. Multiply by `1.0` first.
- Selecting columns that are neither grouped nor aggregated. Most databases reject it; SQLite silently picks a value.
- Filtering the right table of a `LEFT JOIN` in `WHERE` instead of `ON`.
