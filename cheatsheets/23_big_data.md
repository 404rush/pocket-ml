# Big Data: Polars, DuckDB & Spark Cheat Sheet

> What to reach for when pandas gets slow or the data won't fit in memory: Polars for fast DataFrames, DuckDB for SQL on files, and Spark for clusters.

---

## Setup

```python
# pip install polars duckdb pyspark   (Spark also needs Java 17+)
import numpy as np
import pandas as pd
import polars as pl
import duckdb
from pathlib import Path

rng = np.random.default_rng(0)
n = 200_000
orders = pd.DataFrame({
    "order_id": np.arange(n),
    "customer_id": rng.integers(1, 5_000, n),
    "city": rng.choice(["Delhi", "Mumbai", "Pune", "Jaipur"], n),
    "amount": rng.gamma(2, 400, n).round(2),
    "order_date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
})
Path("lake").mkdir(exist_ok=True)
orders.to_parquet("lake/orders.parquet", index=False)
orders.to_csv("lake/orders.csv", index=False)
```

**How it works**

- We create 200,000 fake orders and save them twice: as **Parquet** (a compressed, column-based file format) and as CSV, so the tools below can read real files.
- Parquet stores each column together with its type. Tools can read just the columns they need and skip the rest, which makes it far faster and smaller than CSV for analytics. Make it your default storage format.
- The `lake/` folder stands in for a "data lake", usually a cloud bucket full of Parquet files.

---

## Which Tool?

| Data size and setup | Use |
|---------------------|-----|
| Fits comfortably in memory (under ~1 to 2 GB) | pandas |
| Up to tens of GB on one machine, want speed | Polars |
| SQL fan, files on disk or in the cloud, one machine | DuckDB |
| Hundreds of GB or more, or a company cluster already exists | Spark (Databricks, EMR, Dataproc) |

One laptop with Polars or DuckDB handles far more data than most people expect. Reach for Spark when the data truly outgrows one machine.

---

## Polars Basics

```python
df = pl.read_parquet("lake/orders.parquet")
df.shape, df.schema["amount"]                    # ((200000, 5), Float64)

(df
 .filter(pl.col("amount") > 1000)
 .with_columns(
     (pl.col("amount") * 1.18).round(2).alias("amount_with_tax"),
     pl.col("order_date").dt.month().alias("month"),
     pl.when(pl.col("amount") > 2000).then(pl.lit("large")).otherwise(pl.lit("normal")).alias("size"),
 )
 .select("order_id", "city", "amount", "amount_with_tax", "month", "size")
 .sort("amount", descending=True)
 .head(3))
```

**How it works**

- Polars looks like pandas but is written in Rust, uses all CPU cores, and is often 5x to 20x faster.
- Instead of `df["col"]`, Polars uses **expressions**: `pl.col("amount") > 1000` describes a computation that Polars runs efficiently in parallel.
- `filter` keeps rows, `with_columns` adds or replaces columns, `select` picks columns and `sort` orders rows. Each returns a new DataFrame, so steps chain cleanly.
- `.alias("name")` names a new column, and `pl.when(...).then(...).otherwise(...)` is the Polars version of `np.where`.
- There's no row index in Polars, which removes a whole class of pandas confusion (no `reset_index`, no index alignment surprises).

---

## Polars Group By, Joins & Windows

```python
by_city = (df.group_by("city")
             .agg(orders=pl.len(),
                  revenue=pl.col("amount").sum().round(0),
                  avg_order=pl.col("amount").mean().round(1),
                  customers=pl.col("customer_id").n_unique())
             .sort("revenue", descending=True))

customers = pl.DataFrame({"customer_id": range(1, 5_000),
                          "segment": rng.choice(["new", "loyal"], 4_999).tolist()})
joined = df.join(customers, on="customer_id", how="left")

ranked = df.with_columns(
    pl.col("amount").rank(descending=True).over("city").alias("rank_in_city"),
    (pl.col("amount") / pl.col("amount").sum().over("city")).alias("share_of_city"),
)
top_per_city = ranked.filter(pl.col("rank_in_city") <= 1)
```

**How it works**

- `group_by(...).agg(...)` works like pandas' named aggregation: each keyword becomes an output column. `pl.len()` counts rows and `n_unique()` counts distinct values.
- `join` merges two DataFrames on a key, with the same `how` options as pandas (`"left"`, `"inner"`, `"full"`...).
- `.over("city")` is a **window function**: it computes per city but keeps every row, like SQL's `OVER (PARTITION BY city)` or pandas' `groupby().transform()`. Here it ranks each order within its city and computes its share of the city's revenue.
- Filtering on that rank gives the top order per city, a very common pattern.

---

## Polars Lazy Mode

```python
lazy = (pl.scan_parquet("lake/orders.parquet")          # nothing is read yet
          .filter(pl.col("city") == "Pune")
          .group_by(pl.col("order_date").dt.month().alias("month"))
          .agg(pl.col("amount").sum().alias("revenue"))
          .sort("month"))

print(lazy.explain()[:300])                             # the optimised plan
monthly = lazy.collect()                                # now it runs
monthly.height                                          # 12 months

pandas_df = monthly.to_pandas()                         # hand off to pandas or sklearn
back = pl.from_pandas(pandas_df)
```

**How it works**

- `scan_parquet` (or `scan_csv`) doesn't load the file. It starts a **lazy query**: a plan of what you want.
- Polars optimises the whole plan before running it. It reads only the columns used (`city`, `order_date`, `amount`) and applies the city filter while reading, so far less data is loaded. This is how Polars handles files bigger than memory.
- `.explain()` prints that plan, and `.collect()` actually executes it.
- `to_pandas()` and `pl.from_pandas()` convert between the two, so you can do heavy data prep in Polars and modelling in scikit-learn.

---

## DuckDB: SQL on Files and DataFrames

```python
con = duckdb.connect()                                   # in-memory database

con.sql("""
    SELECT city, COUNT(*) AS orders, ROUND(SUM(amount)) AS revenue
    FROM 'lake/orders.parquet'
    GROUP BY city
    ORDER BY revenue DESC
""").df()

big_spenders = con.sql("""
    SELECT customer_id, SUM(amount) AS total
    FROM orders                                          -- the pandas DataFrame above
    GROUP BY customer_id
    HAVING SUM(amount) > 15000
""").pl()                                                # result as Polars

con.execute("SELECT COUNT(*) FROM read_csv('lake/orders.csv')").fetchone()[0]  # 200000
con.execute("COPY (SELECT * FROM orders WHERE city = 'Delhi') TO 'lake/delhi.parquet' (FORMAT parquet)")
```

**How it works**

- DuckDB is a database that runs **inside** your Python process: no server, no setup. It's built for analytics and is extremely fast on Parquet.
- You can query a Parquet or CSV file directly by putting its path in `FROM`, including wildcards like `'lake/*.parquet'` and, with an extension, files in cloud storage.
- It can also query a pandas or Polars DataFrame by its **variable name** (`FROM orders`), with no import step.
- `con.sql(...)` builds a query you can turn into pandas with `.df()` or Polars with `.pl()`. `con.execute(...)` runs a statement right away; use it for single values (`.fetchone()` returns one row as a tuple) and for commands like `COPY`.
- `COPY ... TO ... (FORMAT parquet)` writes a query result to a new file, a quick way to build cleaned datasets. See the SQL sheet for the query language itself.

---

## Spark (PySpark)

```python
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

spark = (SparkSession.builder
         .master("local[2]")                             # 2 local cores; a cluster URL in production
         .appName("pocket-ml")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

sdf = spark.read.parquet("lake/orders.parquet")
sdf.printSchema()

city_stats = (sdf.groupBy("city")
                 .agg(F.count("*").alias("orders"), F.round(F.sum("amount")).alias("revenue"))
                 .orderBy(F.desc("revenue")))
city_stats.show()

w = Window.partitionBy("city").orderBy(F.desc("amount"))
top3 = sdf.withColumn("rank", F.row_number().over(w)).filter("rank <= 3")
top3.count()                                             # 12: three per city

sdf.createOrReplaceTempView("orders_view")
spark.sql("SELECT city, AVG(amount) AS avg_amount FROM orders_view GROUP BY city").toPandas()

(sdf.withColumn("month", F.month("order_date"))
    .write.mode("overwrite").partitionBy("month").parquet("lake/orders_by_month"))
spark.stop()
```

**How it works**

- A `SparkSession` is your connection to Spark. `master("local[2]")` runs it on this machine with 2 cores, which is perfect for learning; on a real cluster (Databricks, EMR) the session is created for you and the same code runs on many machines.
- Spark DataFrames are **lazy** like Polars' lazy mode: `groupBy`, `withColumn` and `filter` only build a plan. Actions such as `show()`, `count()`, `toPandas()` and `write` actually run it.
- `F` holds Spark's column functions (`F.sum`, `F.month`, `F.desc`). A `Window` with `partitionBy` and `orderBy` plus `row_number()` gives the top rows per group, just like SQL.
- `createOrReplaceTempView` lets you query a DataFrame with `spark.sql`.
- `partitionBy("month")` writes one folder per month. Later queries that filter on month read only the folders they need, which is how large datasets stay fast.
- Only call `toPandas()` on small results: it pulls everything onto one machine.

---

## Performance Habits

```python
pd.read_parquet("lake/orders.parquet", columns=["city", "amount"]).shape      # read only 2 columns

for chunk in pd.read_csv("lake/orders.csv", chunksize=50_000, usecols=["amount"]):
    pass                                                                      # stream a big CSV

small = orders.astype({"city": "category"})
orders.memory_usage(deep=True).sum() > small.memory_usage(deep=True).sum()    # True: category saves memory
```

**How it works**

- Read only the columns you need. With Parquet this skips the other columns on disk entirely.
- `chunksize` streams a CSV in pieces when it doesn't fit in memory: compute partial results per chunk and combine them.
- Converting repeated strings to `category` stores each unique value once, often cutting memory by 5x or more.
- The biggest wins usually come from the format (Parquet), filtering early, and avoiding Python loops, before switching tools at all.

---

## pandas → Polars → SQL → Spark

| Task | pandas | Polars | SQL / DuckDB | PySpark |
|------|--------|--------|--------------|---------|
| Filter | `df[df.a > 5]` | `df.filter(pl.col("a") > 5)` | `WHERE a > 5` | `sdf.filter(F.col("a") > 5)` |
| New column | `df.assign(b=df.a * 2)` | `df.with_columns((pl.col("a") * 2).alias("b"))` | `SELECT a * 2 AS b` | `sdf.withColumn("b", F.col("a") * 2)` |
| Group | `df.groupby("k")["a"].sum()` | `df.group_by("k").agg(pl.col("a").sum())` | `GROUP BY k` | `sdf.groupBy("k").agg(F.sum("a"))` |
| Join | `df.merge(o, on="k")` | `df.join(o, on="k")` | `JOIN o USING (k)` | `sdf.join(o, "k")` |
| Window | `groupby().transform()` | `.over("k")` | `OVER (PARTITION BY k)` | `.over(Window.partitionBy("k"))` |
| Sort | `df.sort_values("a")` | `df.sort("a")` | `ORDER BY a` | `sdf.orderBy("a")` |

---

## Common Mistakes

- Storing big data as CSV. Convert to Parquet once and everything downstream gets faster.
- Calling `.collect()`, `.toPandas()` or `.to_pandas()` on huge results, pulling everything into one machine's memory.
- Python loops or `apply` over rows in Polars or Spark, which throws away the speed. Use built-in expressions.
- Reaching for Spark for a few GB of data. A cluster adds cost and complexity that Polars or DuckDB avoid.
- Forgetting that Spark and Polars lazy queries do nothing until an action runs, then being surprised where the time goes.
- Writing thousands of tiny Parquet files (one per row group or partition). Aim for files of roughly 100 MB to 1 GB.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import pandas as pd
import polars as pl
import duckdb
import tempfile
from pathlib import Path

ex_rng = np.random.default_rng(4)
k = 5_000
ex_pd = pd.DataFrame({
    "order_id": np.arange(k),
    "customer_id": ex_rng.integers(1, 300, k),
    "city": ex_rng.choice(["Delhi", "Mumbai", "Pune"], k, p=[0.5, 0.3, 0.2]),
    "amount": ex_rng.gamma(2, 60, k).round(2),
    "order_date": pd.Timestamp("2025-01-01") + pd.to_timedelta(ex_rng.integers(0, 181, k), unit="D"),
})
ex_pl = pl.from_pandas(ex_pd)
ex_dir = Path(tempfile.mkdtemp())
ex_pd.to_parquet(ex_dir / "orders.parquet", index=False)
```

**How it works**

- The same 5,000 orders exist as a pandas DataFrame (`ex_pd`), a Polars DataFrame (`ex_pl`) and a Parquet file in a temporary folder, so you can compare the tools on identical data.
- The dates cover January to June 2025.

### 1. Revenue per city in Polars

Create `pl_city`: a Polars DataFrame with `city` and `revenue` (sum of `amount`), sorted by revenue from highest to lowest.

<details>
<summary>Solution</summary>

```python
pl_city = (ex_pl
           .group_by("city")
           .agg(pl.col("amount").sum().alias("revenue"))
           .sort("revenue", descending=True))
pl_city
```

**How it works**

- Polars writes transformations as expressions: `pl.col("amount").sum().alias("revenue")` describes a column calculation that `agg` runs for each group.
- `group_by` doesn't keep any particular order, so sort explicitly when the order matters.
- The code reads like the pandas version, but Polars runs it on all CPU cores.

</details>

```python
# Check your answer
assert pl_city["city"].to_list() == ["Delhi", "Mumbai", "Pune"], "Sort from highest revenue to lowest"
assert np.isclose(pl_city.filter(pl.col("city") == "Pune")["revenue"].item(), ex_pd.loc[ex_pd.city == "Pune", "amount"].sum())
print("✓ Correct")
```

### 2. A lazy monthly report

Using `ex_pl.lazy()`, keep orders over 100, then compute per month (`"2025-01"` format) the number of orders `n` and the average amount `avg_amount`, sorted by month. Collect the result into `pl_monthly`.

<details>
<summary>Solution</summary>

```python
pl_monthly = (ex_pl.lazy()
              .filter(pl.col("amount") > 100)
              .with_columns(pl.col("order_date").dt.strftime("%Y-%m").alias("month"))
              .group_by("month")
              .agg(pl.len().alias("n"), pl.col("amount").mean().alias("avg_amount"))
              .sort("month")
              .collect())
pl_monthly
```

**How it works**

- `.lazy()` records the steps instead of running them. `collect()` hands the whole plan to Polars' optimiser, which can push the filter down and skip unneeded columns.
- With `pl.scan_parquet(path)` instead of a DataFrame, Polars reads only the rows and columns the query needs, which is how it handles files bigger than memory.
- `pl.len()` counts rows in each group, like `COUNT(*)` in SQL.

</details>

```python
# Check your answer
assert pl_monthly.height == 6 and pl_monthly["month"].to_list()[0] == "2025-01", "One row per month, January to June"
assert pl_monthly["n"].sum() == int((ex_pd["amount"] > 100).sum()), "Filter before counting"
print("✓ Correct")
```

### 3. Each order's share of its customer's spend

Add a column `share` to `ex_pl`, stored as `with_share`: each order's amount divided by that customer's total amount. Use a window expression, not a join.

<details>
<summary>Solution</summary>

```python
with_share = ex_pl.with_columns(
    (pl.col("amount") / pl.col("amount").sum().over("customer_id")).alias("share")
)
with_share.select("customer_id", "amount", "share").head()
```

**How it works**

- `.over("customer_id")` computes the sum within each customer and broadcasts it back to that customer's rows, like `groupby(...).transform("sum")` in pandas or `SUM(...) OVER (PARTITION BY ...)` in SQL.
- The result keeps one row per order, so you can use it as a feature right away.

</details>

```python
# Check your answer
sums = with_share.group_by("customer_id").agg(pl.col("share").sum())
assert np.allclose(sums["share"].to_numpy(), 1.0), "Each customer's shares should add up to 1"
assert with_share.height == ex_pl.height
print("✓ Correct")
```

### 4. SQL on a pandas DataFrame

Use DuckDB to query `ex_pd` directly and return the top 3 customers by total spend, with columns `customer_id` and `total`. Store the result as a pandas DataFrame `top_customers`.

<details>
<summary>Solution</summary>

```python
top_customers = duckdb.sql("""
    SELECT customer_id, SUM(amount) AS total
    FROM ex_pd
    GROUP BY customer_id
    ORDER BY total DESC
    LIMIT 3
""").df()
top_customers
```

**How it works**

- DuckDB can read a pandas DataFrame by its variable name, with no copying or loading step.
- `.df()` returns the result as pandas. Use `.pl()` for Polars.
- This lets you write SQL where SQL is clearer and stay in Python for the rest.

</details>

```python
# Check your answer
expected = ex_pd.groupby("customer_id")["amount"].sum().nlargest(3)
assert top_customers["customer_id"].tolist() == expected.index.tolist(), "Order by total spend, highest first"
assert np.allclose(top_customers["total"], expected.values)
print("✓ Correct")
```

### 5. Query a Parquet file without loading it

Use DuckDB to read `orders.parquet` from `ex_dir` and count orders per city. Store a pandas DataFrame `city_counts` with columns `city` and `n`, sorted by city.

<details>
<summary>Solution</summary>

```python
parquet_path = (ex_dir / "orders.parquet").as_posix()
city_counts = duckdb.sql(f"""
    SELECT city, COUNT(*) AS n
    FROM read_parquet('{parquet_path}')
    GROUP BY city
    ORDER BY city
""").df()
city_counts
```

**How it works**

- `read_parquet` streams the file through the query. DuckDB reads only the `city` column because that's all the query uses.
- The same query works on a folder of files with a wildcard, `read_parquet('lake/*.parquet')`, and on files in cloud storage.
- Parquet stores each column separately and compressed, which is why it's much faster than CSV for this kind of query.

</details>

```python
# Check your answer
assert city_counts["city"].tolist() == ["Delhi", "Mumbai", "Pune"]
assert city_counts["n"].tolist() == ex_pd["city"].value_counts().sort_index().tolist()
print("✓ Correct")
```
