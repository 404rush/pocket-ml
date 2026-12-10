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

**How it works**

- `sqlite3` ships with Python, so every example runs without installing or starting a database server.
- Two small tables, `customers` and `orders`, are built in pandas and written into an in-memory database with `to_sql`. Customer 4 has no orders and customer 3 has no city, so joins and NULL handling have something to show.
- `q` is a tiny helper: it runs a query with `pd.read_sql` and returns a DataFrame. `**params` passes values into the query safely (see Parameters below).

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

**How it works**

- `SELECT` lists the columns you want and `FROM` names the table. `DISTINCT` removes duplicate rows from the result.
- `amount * 1.18 AS amount_with_tax` computes a new column and names it.
- `WHERE` filters rows: `AND`, `IN (...)` for a list, `BETWEEN` for a range including both ends, and comparisons on dates stored as ISO text (which sort correctly as strings).
- `LIKE 'A%'` matches text starting with A: `%` is any text and `_` is one character.
- Missing values are `NULL` and must be tested with `IS NULL`.
- `ORDER BY ... DESC` sorts largest first, `LIMIT` keeps the first rows and `OFFSET` skips some, which is how paging works.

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

**How it works**

- `GROUP BY customer_id` makes one result row per customer, and the aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`) summarise each group.
- `HAVING` filters **groups** after aggregation (customers with revenue over 200), while `WHERE` filters rows before grouping.
- The second query shows the three ways to count: all rows, non-NULL values in a column, and distinct values.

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

**How it works**

- `JOIN ... ON` matches rows from two tables by key. The short aliases `o` and `c` keep column references readable.
- An **inner join** keeps only orders whose customer exists. A **LEFT JOIN** keeps every customer, filling order columns with NULL when there's no match, so customer 4 appears with 0 orders. `COALESCE(SUM(...), 0)` turns that NULL sum into 0.
- The **anti-join** finds customers with no orders: left join, then keep rows where the order side is NULL.
- The **self-join** joins a table to itself to pair customers in the same city; `a.customer_id < b.customer_id` avoids listing each pair twice or pairing someone with themselves.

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

**How it works**

- `CASE WHEN ... THEN ... ELSE ... END` is SQL's if/else, here labelling orders by size.
- `COALESCE` returns the first non-NULL value, a simple fill for missing data. `NULLIF(a, b)` returns NULL when the two are equal, commonly used to avoid dividing by zero.
- **Conditional aggregation** puts a `CASE` inside `SUM`, adding only the rows that match. One query then produces a column per month, a pivot table in pure SQL.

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

**How it works**

- A **subquery** is a query inside another. Here the inner query computes the average amount once, and the outer query keeps orders above it.
- `EXISTS` checks whether the inner query returns any row for each customer, an efficient way to ask "has this customer ever placed an order over 300?".
- A **CTE** (`WITH name AS (...)`) names an intermediate result. Writing the steps top to bottom (`totals`, then `ranked`, then the final select) makes long queries readable and easy to debug one step at a time.
- `JOIN ... USING (customer_id)` is shorthand when the key has the same name in both tables.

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

**How it works**

- **Window functions** compute across related rows but, unlike `GROUP BY`, keep every row.
- `PARTITION BY customer_id` restarts the calculation per customer, and `ORDER BY order_date` sets the order inside each partition. `SUM ... OVER` is then a running total, `ROW_NUMBER` numbers each customer's orders, `LAG` fetches the previous order's amount and `LEAD` the next date.
- `ROW_NUMBER`, `RANK` and `DENSE_RANK` differ only in how they treat ties; `NTILE(3)` splits rows into three equal groups.
- The **top-N per group** pattern numbers rows per customer by amount in a subquery, then keeps `rn = 1`.
- `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` defines a moving window, here a 3-order moving average.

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

**How it works**

- SQLite stores dates as text and works on them with functions: `strftime` formats them (month, weekday), `julianday` turns them into day numbers so you can subtract, and `date(..., '+30 days')` adds time.
- Grouping by a formatted month gives monthly totals.
- String functions (`UPPER`, `LENGTH`, `SUBSTR`) and `||` (concatenation) work as in most databases, but date functions vary, so the note lists the PostgreSQL versions.

Date functions differ between databases. PostgreSQL uses `DATE_TRUNC('month', d)`, `EXTRACT(DOW FROM d)` and `d + INTERVAL '30 days'`.

---

## Set Operations

```python
q("SELECT customer_id FROM orders WHERE amount > 200 UNION SELECT customer_id FROM customers WHERE city = 'Delhi'")
q("SELECT customer_id FROM customers EXCEPT SELECT customer_id FROM orders")
q("SELECT customer_id FROM customers INTERSECT SELECT customer_id FROM orders")
```

**How it works**

- `UNION` combines the results of two queries and removes duplicates; `UNION ALL` keeps duplicates and is faster.
- `EXCEPT` returns rows in the first result but not the second (customers who never ordered), and `INTERSECT` returns rows in both.
- The queries must return the same number of columns with compatible types.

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

**How it works**

- **Month-over-month growth**: a CTE totals revenue per month, then `LAG` fetches the previous month so each row can compute its percentage change.
- **RFM features**: per customer, days since the last order (recency), number of orders (frequency) and total spend (monetary). These three are classic inputs for churn and segmentation models, and computing them in SQL is common in real jobs.
- The **duplicate check** groups by the columns that should be unique and keeps groups with more than one row; `GROUP BY 1, 2` refers to the first two selected columns.

---

## Parameters

```python
q("SELECT * FROM orders WHERE amount > :min_amount", min_amount=100)
pd.read_sql("SELECT * FROM orders WHERE customer_id = ?", conn, params=(1,))
```

**How it works**

- **Parameters** keep values out of the SQL text: `:min_amount` (named) or `?` (positional) are placeholders, and the database driver inserts the values safely.
- Never build queries with f-strings from user input. A value like `1; DROP TABLE orders` would run as SQL, which is called SQL injection.

Never build SQL with f-strings from user input. That is how SQL injection happens.

---

## Writing Back & Indexes

```python
summary = q("SELECT customer_id, SUM(amount) AS revenue FROM orders GROUP BY customer_id")
summary.to_sql("customer_revenue", conn, index=False, if_exists="replace")

conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id)")
q("EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer_id = 1")
```

**How it works**

- `to_sql(..., if_exists="replace")` writes a pandas result back as a new table, handy for saving intermediate results.
- `CREATE INDEX` builds an index on `customer_id`, so lookups and joins on that column no longer scan the whole table.
- `EXPLAIN QUERY PLAN` shows how the database will run a query; after the index exists it reports an index search instead of a full scan.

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

**How it works**

- SQLAlchemy connects pandas to real databases. The connection URL names the database type, driver, user, password, host and database.
- `text(...)` with `:m` and `params` sends parameters safely, just like with SQLite.
- `to_sql` with `chunksize` uploads large DataFrames in batches. Keep credentials in environment variables rather than in the URL in your code.

Keep credentials in environment variables, not in code.

### DuckDB: SQL directly on DataFrames and files

<!-- norun -->
```python
import duckdb   # pip install duckdb
duckdb.sql("SELECT customer_id, SUM(amount) FROM orders GROUP BY 1").df()   # 'orders' is the pandas DataFrame
duckdb.sql("SELECT * FROM 'data/*.parquet' WHERE amount > 100").df()
```

**How it works**

- DuckDB runs SQL directly on pandas DataFrames by their variable name, and on Parquet files by path (including wildcards), with no loading step.
- It's built for analytics and is often much faster than pandas on large group-bys. The Big Data sheet covers it in more depth.

---

## Common Mistakes

- `WHERE col = NULL` returns nothing. Use `IS NULL`.
- Joining on a non-unique key duplicates rows and inflates `SUM` and `COUNT`.
- `COUNT(*)` counts rows. `COUNT(col)` skips NULLs. `COUNT(DISTINCT col)` counts unique values.
- Integer division: in SQLite and PostgreSQL `1 / 2 = 0`. Multiply by `1.0` first.
- Selecting columns that are neither grouped nor aggregated. Most databases reject it; SQLite silently picks a value.
- Filtering the right table of a `LEFT JOIN` in `WHERE` instead of `ON`.

---

## Exercises

Write each query yourself before opening the solution, then run the check block under the exercise: it prints ✓ if your result is right. Run this block first. It creates a small shop database for the exercises.

```python
import sqlite3
import pandas as pd

ex_conn = sqlite3.connect(":memory:")
pd.DataFrame({
    "customer_id": [1, 2, 3, 4, 5],
    "name": ["Asha", "Ben", "Cara", "Dev", "Esha"],
}).to_sql("customers", ex_conn, index=False)
pd.DataFrame({
    "order_id": range(1, 11),
    "customer_id": [1, 2, 1, 3, 2, 1, 4, 3, 2, 1],
    "amount": [120.0, 80.0, 45.0, 300.0, 60.0, 75.0, 20.0, 150.0, 90.0, 30.0],
    "order_date": ["2024-01-04", "2024-01-09", "2024-01-20", "2024-02-02", "2024-02-14",
                   "2024-02-25", "2024-03-03", "2024-03-10", "2024-03-18", "2024-03-29"],
}).to_sql("orders", ex_conn, index=False)

def ex_q(sql):
    return pd.read_sql(sql, ex_conn)
```

**How it works**

- Two tables in an in-memory SQLite database: five customers and ten orders. Esha (customer 5) has no orders, on purpose.
- `ex_q` runs a query and returns a DataFrame, so you can write SQL and inspect the result like any other table.

### 1. Spend per customer, including customers who never ordered

Write a query that returns every customer's `name` and `total_spend`, with `0` for customers with no orders, sorted by `total_spend` descending. Store the result in `spend`.

<details>
<summary>Solution</summary>

```python
spend = ex_q("""
    SELECT c.name, COALESCE(SUM(o.amount), 0) AS total_spend
    FROM customers AS c
    LEFT JOIN orders AS o ON o.customer_id = c.customer_id
    GROUP BY c.customer_id, c.name
    ORDER BY total_spend DESC
""")
spend
```

**How it works**

- `LEFT JOIN` keeps every customer, even those with no matching order. For Esha, every order column is `NULL`.
- `SUM` over only `NULL`s is `NULL`, and `COALESCE(..., 0)` turns that into 0.
- Group by the key (`customer_id`) as well as the name, so two customers who share a name aren't merged.

</details>

```python
# Check your answer
assert len(spend) == 5, "Keep all five customers, including the one with no orders"
assert spend.iloc[0]["name"] == "Cara" and spend.iloc[0]["total_spend"] == 450.0, "Cara spent the most: 300 + 150"
assert spend.set_index("name").loc["Esha", "total_spend"] == 0, "Customers with no orders should show 0"
print("✓ Correct")
```

### 2. Customers above the average

Return the `name` and `total` of customers whose total spend is above the average total spend of customers who ordered. Store it in `big_spenders`, sorted by name.

<details>
<summary>Solution</summary>

```python
big_spenders = ex_q("""
    WITH totals AS (
        SELECT customer_id, SUM(amount) AS total
        FROM orders
        GROUP BY customer_id
    )
    SELECT c.name, t.total
    FROM totals AS t
    JOIN customers AS c USING (customer_id)
    WHERE t.total > (SELECT AVG(total) FROM totals)
    ORDER BY c.name
""")
big_spenders
```

**How it works**

- The `WITH totals AS (...)` common table expression gives a name to an intermediate result, so the main query reads top to bottom.
- The subquery `(SELECT AVG(total) FROM totals)` returns one number, which `WHERE` compares against each row.
- `WHERE` can't use an aggregate directly (`WHERE SUM(amount) > ...` is an error). Computing totals first and filtering after is how you get around that.

</details>

```python
# Check your answer
assert list(big_spenders["name"]) == ["Asha", "Cara"], f"Average total is 242.5, so Asha (270) and Cara (450). Got {list(big_spenders['name'])}"
print("✓ Correct")
```

### 3. Each customer's first order

Use a window function to return each customer's first order: `customer_id`, `order_id` and `order_date`. Store it in `first_orders`, sorted by `customer_id`.

<details>
<summary>Solution</summary>

```python
first_orders = ex_q("""
    SELECT customer_id, order_id, order_date
    FROM (
        SELECT *,
               ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date) AS rn
        FROM orders
    )
    WHERE rn = 1
    ORDER BY customer_id
""")
first_orders
```

**How it works**

- `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date)` numbers each customer's orders 1, 2, 3 by date, starting again for every customer.
- Window functions run after `WHERE`, so you can't filter on `rn` in the same query. Wrapping it in a subquery (or a CTE) lets you keep `rn = 1`.
- Change `ORDER BY order_date` to `order_date DESC` and the same query gives each customer's latest order.

</details>

```python
# Check your answer
assert list(first_orders["order_id"]) == [1, 2, 4, 7], f"Got {list(first_orders['order_id'])}"
print("✓ Correct")
```

### 4. Running revenue

Return every order's `order_date`, `amount` and a `running_total` of revenue up to and including that order, in date order. Store it in `running`.

<details>
<summary>Solution</summary>

```python
running = ex_q("""
    SELECT order_date, amount,
           SUM(amount) OVER (ORDER BY order_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total
    FROM orders
    ORDER BY order_date
""")
running.tail(3)
```

**How it works**

- `SUM(...) OVER (ORDER BY ...)` adds up all rows from the first one to the current one, without collapsing rows the way `GROUP BY` would.
- `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` spells out the frame. Without it, rows that tie on the date would be summed together.
- In pandas the same thing is `df.sort_values("order_date")["amount"].cumsum()`.

</details>

```python
# Check your answer
assert len(running) == 10, "One row per order"
assert running["running_total"].iloc[-1] == 970.0, "The last running total is all revenue: 970"
assert running["running_total"].is_monotonic_increasing
print("✓ Correct")
```

### 5. Month-over-month change

Return one row per month (`"2024-01"` format) with `revenue` and `change`, the difference from the previous month (`NULL` for the first month). Store it in `mom`.

<details>
<summary>Solution</summary>

```python
mom = ex_q("""
    WITH monthly AS (
        SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) AS revenue
        FROM orders
        GROUP BY month
    )
    SELECT month, revenue,
           revenue - LAG(revenue) OVER (ORDER BY month) AS change
    FROM monthly
    ORDER BY month
""")
mom
```

**How it works**

- `strftime('%Y-%m', ...)` turns each date into its month in SQLite. PostgreSQL uses `to_char(order_date, 'YYYY-MM')` or `date_trunc('month', ...)`.
- `LAG(revenue)` reads the value from the previous row in the window order, so subtracting it gives the change. The first month has no previous row, so its change is `NULL`.
- Revenue by period plus the change from the last period is the most common analytics query there is.

</details>

```python
# Check your answer
assert list(mom["month"]) == ["2024-01", "2024-02", "2024-03"]
assert list(mom["revenue"]) == [245.0, 435.0, 290.0], f"Got {list(mom['revenue'])}"
assert pd.isna(mom["change"].iloc[0]) and mom["change"].iloc[2] == -145.0
print("✓ Correct")
```
