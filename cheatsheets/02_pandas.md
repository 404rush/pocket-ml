# Pandas Cheat Sheet

> Load, clean, reshape and summarize tabular data. Written for pandas 2.x and 3.x.

---

## Setup

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
df = pd.DataFrame({
    "name":  ["Alice", "Bob", "Cara", "Dev", "Esha", "Farid"],
    "city":  ["Delhi", "Mumbai", "Delhi", "Pune", "Mumbai", "Delhi"],
    "age":   [25, 32, np.nan, 41, 29, 35],
    "score": [88.5, 92.1, 79.0, np.nan, 95.2, 70.4],
    "date":  pd.to_datetime(["2024-01-05", "2024-02-10", "2024-02-20",
                             "2024-03-01", "2024-03-15", "2024-04-02"]),
})
sales = pd.DataFrame({
    "city":  ["Delhi", "Delhi", "Mumbai", "Mumbai", "Pune", "Pune"],
    "month": ["Jan", "Feb", "Jan", "Feb", "Jan", "Feb"],
    "sales": [100, 150, 200, 120, 80, 90],
})
```

**How it works**

- A **DataFrame** is a table: named columns, each with its own type, plus a row index. We build one from a dictionary where each key is a column name and each list holds that column's values.
- `np.nan` marks missing values, so later sections have something to clean.
- `pd.to_datetime` converts date strings into real dates, which unlocks date maths and the `.dt` accessor.
- `sales` is a second, "long" table (one row per city and month) used for the reshaping and groupby examples.

---

## Reading & Writing Files

```python
df.to_csv("data.csv", index=False)
pd.read_csv("data.csv")
pd.read_csv("data.csv", usecols=["name", "age", "date"], parse_dates=["date"])
pd.read_csv("data.csv", dtype={"city": "category"}, na_values=["?", "NA"])
pd.read_csv("data.csv", nrows=3)                  # peek at a big file
for chunk in pd.read_csv("data.csv", chunksize=2):   # stream a huge file
    pass

df.to_parquet("data.parquet")                     # fast, typed, compressed. Prefer for big data
pd.read_parquet("data.parquet")
df.to_json("data.json", orient="records", date_format="iso")
pd.read_json("data.json", orient="records")
df.to_excel("data.xlsx", sheet_name="Sheet1", index=False)
pd.read_excel("data.xlsx", sheet_name="Sheet1")
```

**How it works**

- `to_csv(..., index=False)` saves the table without the row numbers as an extra column. Then `read_csv` loads it back.
- `usecols` loads only the columns you name and `parse_dates` converts date columns while reading, both of which save time and memory on large files.
- `dtype={"city": "category"}` sets types up front, and `na_values` lists extra strings that should count as missing.
- `nrows=3` peeks at the top of a huge file, and `chunksize` reads it in pieces you can loop over.
- **Parquet** keeps column types, is compressed and is much faster than CSV, so prefer it for anything you save and reload. JSON with `orient="records"` writes one object per row, the format web APIs use. Excel needs the `openpyxl` package.

---

## Creating Objects

```python
pd.DataFrame({"a": [1, 2], "b": [3, 4]})                 # from dict of columns
pd.DataFrame([{"a": 1, "b": 3}, {"a": 2, "b": 4}])       # from list of rows
pd.DataFrame(np.zeros((2, 3)), columns=["x", "y", "z"])  # from array
pd.Series([1, 2, 3], index=["a", "b", "c"], name="values")
pd.date_range("2024-01-01", periods=5, freq="D")
```

**How it works**

- A DataFrame can be built from a dictionary of columns, a list of row dictionaries, or a NumPy array plus column names. Pick whichever matches how your data arrives.
- A **Series** is a single column: values plus an index. Here the index is the labels `a`, `b`, `c` instead of 0, 1, 2.
- `pd.date_range` generates evenly spaced dates, useful for building time series or filling gaps.

---

## Inspecting

```python
df.shape                # (rows, cols)
df.dtypes
df.info()               # dtypes + non-null counts + memory
df.describe()                      # numeric summary
df.describe(include="all")         # every column
df.head(), df.tail(3), df.sample(2, random_state=0)
df.columns.tolist()
df.nunique()
df["city"].value_counts()
df["city"].value_counts(normalize=True)   # proportions
df.isna().sum()                           # missing per column
df.duplicated().sum()
```

**How it works**

- These are the first commands to run on any new dataset.
- `shape` gives (rows, columns); `dtypes` and `info()` show each column's type and how many values are present, which reveals missing data and numbers stored as text.
- `describe()` summarises numeric columns (count, mean, std, quartiles); `include="all"` adds text columns too.
- `head`, `tail` and `sample` show actual rows. Looking at real values catches problems summaries hide.
- `value_counts()` counts each category, and `normalize=True` turns counts into shares.
- `isna().sum()` counts missing values per column and `duplicated().sum()` counts repeated rows.

---

## Selecting Data

```python
df["age"]                     # one column -> Series
df[["name", "age"]]           # list of columns -> DataFrame

# .loc is label-based, slices INCLUDE the end
df.loc[0]                     # row with index label 0
df.loc[0:2, "name":"age"]     # rows 0,1,2 and columns name..age
df.loc[df["age"] > 30, ["name", "age"]]

# .iloc is position-based, slices EXCLUDE the end
df.iloc[0]                    # first row
df.iloc[:, 2]                 # third column
df.iloc[0:2, 1:3]             # rows 0,1 and columns 1,2

df.at[0, "name"]              # fast single value by label
df.iat[0, 0]                  # fast single value by position
```

**How it works**

- `df["age"]` returns one column as a Series, and a list of names returns a smaller DataFrame.
- `.loc[rows, columns]` selects by **label**. Slices with `.loc` include the end, so `df.loc[0:2]` gives rows 0, 1 and 2.
- `.loc` also takes a boolean condition for the rows, the standard way to filter and pick columns at once.
- `.iloc` selects by **position**, like NumPy, so slices exclude the end. Use it when you mean "the first 2 rows", whatever their labels.
- `.at` and `.iat` read a single value quickly.

---

## Filtering

```python
df[df["score"] > 90]
df[(df["age"] > 25) & (df["city"] == "Delhi")]    # & | ~ with parentheses
df[df["city"].isin(["Delhi", "Pune"])]
df[~df["city"].isin(["Delhi"])]
df[df["name"].str.startswith("A")]
df[df["age"].between(25, 35)]
df[df["age"].isna()]
df.query("age > 25 and city == 'Delhi'")
min_age = 30
df.query("age > @min_age")                         # use a Python variable
```

**How it works**

- `df[df["score"] > 90]` keeps rows where the condition is True. The inner part creates a True/False Series.
- Combine conditions with `&`, `|` and `~`, wrapping each in parentheses. Using `and` or `or` raises an error.
- `isin` checks membership in a list, `str.startswith` works on text, `between` checks a range (both ends included) and `isna` finds missing values.
- `query` takes the condition as a string, which reads nicely in long filters. `@min_age` refers to a Python variable.

---

## Adding, Changing & Removing Columns

```python
df["score_pct"] = df["score"] / 100
df["senior"] = np.where(df["age"] >= 35, "yes", "no")
df["band"] = pd.cut(df["age"], bins=[0, 30, 40, 100], labels=["<30", "30s", "40+"])
df = df.assign(age_next_year=lambda d: d["age"] + 1)   # chain-friendly

df = df.rename(columns={"score": "test_score"})
df = df.drop(columns=["score_pct", "age_next_year"])
df.insert(1, "id", range(len(df)))                     # insert at position 1
df = df[["id", "name", "city", "age", "test_score", "date", "senior", "band"]]   # reorder
```

**How it works**

- Assigning to a new column name creates it, computed for every row at once.
- `np.where(condition, "yes", "no")` sets a value based on a condition.
- `pd.cut` puts numbers into labelled ranges (bins), here age bands.
- `assign` adds columns and returns a new DataFrame, which suits method chains. The `lambda d:` refers to the DataFrame at that step.
- `rename` and `drop` return new DataFrames, so assign the result back.
- `insert` adds a column at a specific position, and selecting a list of columns reorders them.

---

## Missing Values

```python
df.isna().mean()                       # share missing per column
df.dropna()                            # drop rows with any NaN
df.dropna(subset=["age"])              # only look at "age"
df.dropna(thresh=7)                    # keep rows with at least 7 non-NaN values

df["age"] = df["age"].fillna(df["age"].median())
df = df.fillna({"test_score": df["test_score"].mean()})   # per-column fills
df.ffill()                             # forward fill (fillna(method=...) is removed)
df.bfill()
df["test_score"].interpolate()         # linear interpolation for ordered data
```

**How it works**

- `isna().mean()` gives the **share** of missing values per column, which is easier to judge than counts.
- `dropna()` removes rows with any missing value. `subset` limits which columns count, and `thresh` keeps rows that have at least that many non-missing values. Dropping is simple but can throw away a lot of data.
- `fillna` replaces missing values. Assign the result back to the column (`df["age"] = ...`), because in pandas 3 `inplace=True` on a single column does nothing.
- Passing a dictionary to `fillna` fills each column with its own value.
- `ffill` copies the previous value forward and `bfill` the next value backward; both suit ordered data like time series. `interpolate` draws a straight line between known values.

---

## Data Types

```python
df["age"] = df["age"].astype(int)
df["city"] = df["city"].astype("category")       # fewer unique values -> less memory
pd.to_numeric(pd.Series(["1", "x", "3"]), errors="coerce")   # bad values -> NaN
pd.to_datetime(pd.Series(["2024-01-05", "bad"]), errors="coerce")
df.select_dtypes("number").columns               # numeric columns
df.select_dtypes(exclude="number").columns       # everything else (strings, categories, dates)
df.convert_dtypes()                              # nullable dtypes (Int64, string, boolean)
```

**How it works**

- `astype(int)` converts a column. It fails if missing values remain, so fill them first.
- Converting low-cardinality text to `category` stores each unique value once and can cut memory several times.
- `pd.to_numeric(..., errors="coerce")` turns unparseable text into `NaN` instead of crashing, and `to_datetime` does the same for dates. Count the new missing values afterwards to see how much was bad.
- `select_dtypes("number")` picks numeric columns and `exclude="number"` picks everything else. In pandas 3 text has its own `str` type, so `select_dtypes("object")` misses it.
- `convert_dtypes` switches to nullable types that can hold missing values without becoming floats.

---

## Sorting & Ranking

```python
df.sort_values("test_score", ascending=False)
df.sort_values(["city", "age"], ascending=[True, False])
df.sort_index()
df.nlargest(3, "test_score")
df.nsmallest(2, "age")
df["test_score"].rank(ascending=False)
df.reset_index(drop=True)
```

**How it works**

- `sort_values` orders rows by one or more columns; pass a list to `ascending` to choose a direction per column.
- `sort_index` sorts by the row labels.
- `nlargest` and `nsmallest` get the top or bottom rows by a column, faster than sorting everything.
- `rank` numbers each value by its position, with ties handled sensibly.
- `reset_index(drop=True)` renumbers rows from 0 after filtering or sorting.

---

## GroupBy

Split, apply, combine. `as_index=False` (or `.reset_index()`) gives a flat table back.

```python
df.groupby("city", observed=True)["test_score"].mean()
df.groupby("city", observed=True).size()                    # rows per group

# Named aggregations: clean column names
df.groupby("city", observed=True).agg(
    n=("name", "count"),
    avg_score=("test_score", "mean"),
    oldest=("age", "max"),
).reset_index()

# Several functions on one column
sales.groupby("city")["sales"].agg(["sum", "mean", "min", "max"])

# transform: returns a result aligned to the original rows
df["city_avg"] = df.groupby("city", observed=True)["test_score"].transform("mean")
df["score_vs_city"] = df["test_score"] - df["city_avg"]

# filter: keep whole groups that pass a test
sales.groupby("city").filter(lambda g: g["sales"].sum() > 200)

# Top row per group
df.sort_values("test_score", ascending=False).groupby("city", observed=True).head(1)
```

**How it works**

- `groupby` splits the table into groups, applies a calculation to each, and combines the results. `observed=True` only shows categories that actually appear.
- `size()` counts rows per group.
- **Named aggregation** `agg(n=("name", "count"), ...)` lets you choose output names and functions in one step; `reset_index()` turns the group keys back into ordinary columns.
- `agg(["sum", "mean", ...])` applies several functions to one column.
- `transform("mean")` returns a value for **every original row** (that row's group mean), so you can compare each row to its group, as in `score_vs_city`.
- `filter` keeps or drops whole groups based on a condition.
- Sorting and then `groupby(...).head(1)` gets the top row in each group.

---

## Merging & Concatenating

```python
people = pd.DataFrame({"id": [1, 2, 3], "name": ["A", "B", "C"]})
orders = pd.DataFrame({"user_id": [1, 1, 4], "amount": [10, 20, 30]})

pd.merge(people, orders, left_on="id", right_on="user_id")               # inner
pd.merge(people, orders, left_on="id", right_on="user_id", how="left")   # keep all people
pd.merge(people, orders, left_on="id", right_on="user_id", how="outer", indicator=True)  # _merge column shows the source

# Catch accidental row duplication
pd.merge(people, orders, left_on="id", right_on="user_id", validate="one_to_many")

pd.concat([people, people], ignore_index=True)     # stack rows
pd.concat([people, people], axis=1)                # side by side
```

**How it works**

- `pd.merge` joins two tables on matching keys, like a SQL join. `left_on` and `right_on` are for key columns with different names.
- `how` chooses which rows survive (see the table below). Customer 3 has no orders, so it only appears in a left or outer join.
- `indicator=True` adds a `_merge` column saying whether each row came from the left, the right or both, perfect for checking a join.
- `validate="one_to_many"` raises an error if the keys aren't what you expect, catching accidental row duplication before it corrupts your totals.
- `pd.concat` stacks tables on top of each other (or side by side with `axis=1`); `ignore_index=True` renumbers the rows.

| `how=` | Keeps |
|--------|-------|
| `"inner"` | Keys in both |
| `"left"` | All keys from the left |
| `"right"` | All keys from the right |
| `"outer"` | All keys from both |
| `"cross"` | Every combination |

---

## Reshaping

```python
# Long -> wide
wide = sales.pivot(index="city", columns="month", values="sales")
pd.pivot_table(sales, index="city", columns="month", values="sales",
               aggfunc="sum", fill_value=0, margins=True)   # handles duplicates, adds totals

# Wide -> long
wide.reset_index().melt(id_vars="city", var_name="month", value_name="sales")

# Counts table
pd.crosstab(df["city"], df["senior"])
pd.crosstab(df["city"], df["senior"], normalize="index")   # row percentages

# List column -> one row per item
pd.DataFrame({"id": [1, 2], "tags": [["a", "b"], ["c"]]}).explode("tags")

# Stack / unstack MultiIndex levels
sales.set_index(["city", "month"])["sales"].unstack()
```

**How it works**

- `pivot` turns a long table into a wide one: one row per city, one column per month.
- `pivot_table` does the same but also **aggregates** when there are duplicates, fills gaps with `fill_value`, and can add totals with `margins=True`.
- `melt` does the reverse, turning columns back into rows. Long format is what seaborn and most modelling code expect.
- `crosstab` counts combinations of two categories, and `normalize="index"` turns counts into row percentages.
- `explode` turns a column of lists into one row per item.
- `unstack` moves the inner index level into columns, much like `pivot`.

---

## Strings (`.str`)

```python
s = pd.Series(["  Alice Smith ", "bob JONES", None])

s.str.strip().str.lower()
s.str.title()
s.str.len()
s.str.contains("smith", case=False, na=False)
s.str.replace(r"\s+", " ", regex=True)
s.str.split(" ", expand=True)         # into columns
s.str.split().str[0]                  # first word
s.str.extract(r"(\w+)\s+(\w+)")       # regex groups -> columns
s.str.slice(0, 3)
s.str.zfill(5)
```

**How it works**

- `.str` applies string methods to every value in a text column, skipping missing values.
- `strip`, `lower` and `title` clean up whitespace and capitalisation, the first step in matching messy text.
- `contains(..., case=False, na=False)` searches without caring about case and treats missing values as no match.
- `replace(r"\s+", " ", regex=True)` uses a regular expression to collapse repeated spaces.
- `split(" ", expand=True)` spreads the pieces into separate columns, while `.str[0]` takes the first piece.
- `extract` pulls regex groups into columns. See the Regex sheet for patterns.

See the Regex sheet for more patterns.

---

## Dates (`.dt`)

```python
d = df["date"]

d.dt.year, d.dt.month, d.dt.day
d.dt.day_of_week             # Monday = 0 (dayofweek is deprecated)
d.dt.day_name()
d.dt.quarter
d.dt.is_month_end
d.dt.strftime("%Y-%m")
d.dt.to_period("M")          # monthly period
(d - d.min()).dt.days        # days since first date
d + pd.Timedelta(days=7)
d + pd.offsets.MonthEnd(0)   # roll forward to month end

# Date-indexed data
ts = df.set_index("date")
ts.loc["2024-02"]                         # whole month
ts.loc["2024-02-01":"2024-03-31"]         # range (inclusive)
ts["test_score"].resample("ME").mean()    # monthly ("M" is deprecated, use "ME")
ts["test_score"].rolling(2).mean()        # moving average
ts["test_score"].shift(1)                 # previous row
ts["test_score"].pct_change()
```

**How it works**

- `.dt` gives date parts for every value: year, month, weekday (`day_of_week`, Monday = 0), quarter, month-end flags and formatted strings.
- Subtracting dates gives time differences; `.dt.days` turns them into numbers you can use as features.
- `pd.Timedelta` adds fixed durations, and `pd.offsets.MonthEnd` moves to calendar boundaries.
- Setting dates as the index unlocks easy slicing: `ts.loc["2024-02"]` selects the whole month.
- `resample("ME")` groups by calendar period (here month end) and aggregates. `rolling(2)` computes moving windows, `shift(1)` looks at the previous row and `pct_change` gives growth rates.

---

## Apply & Map

Vectorized operations first. `apply` with `axis=1` is a Python loop in disguise.

```python
df["test_score"].map(lambda x: round(x))                 # element-wise on a Series
df["senior"].map({"yes": 1, "no": 0})                    # recode with a dict
df["name"].replace({"Bob": "Robert"})
df[["age", "test_score"]].map(lambda x: x * 2)           # element-wise on a DataFrame (was applymap)
df.apply(lambda row: f"{row['name']} ({row['city']})", axis=1)   # row-wise
df[["age", "test_score"]].apply(lambda col: col.max() - col.min())  # column-wise
```

**How it works**

- `Series.map(function)` applies a function to every value; `map(dict)` recodes values, and anything not in the dictionary becomes `NaN`.
- `replace` swaps specific values and leaves everything else unchanged.
- `DataFrame.map` applies a function to every cell (it used to be called `applymap`).
- `apply(..., axis=1)` runs a function once per **row**, which is a slow Python loop in disguise. Prefer vectorised column maths when possible.
- `apply` without `axis=1` runs once per **column**, here computing each column's range.

---

## Method Chaining

Readable pipelines with no temporary variables.

```python
summary = (
    df
    .query("age >= 25")
    .assign(score_z=lambda d: (d["test_score"] - d["test_score"].mean()) / d["test_score"].std())
    .groupby("city", observed=True)
    .agg(n=("name", "count"), mean_z=("score_z", "mean"))
    .sort_values("mean_z", ascending=False)
    .reset_index()
)
```

**How it works**

- **Method chaining** writes a whole analysis as one readable pipeline, with each line one step. Wrapping it in parentheses lets you put each method on its own line.
- `query` filters rows, then `assign` adds a standardised score (z-score: distance from the mean in standard deviations).
- `groupby` and `agg` summarise per city, `sort_values` ranks them and `reset_index` returns a flat table.
- Nothing is overwritten along the way, so it's easy to comment out a step while debugging.

---

## Duplicates

```python
df.duplicated(subset=["city"])                     # mask
df.drop_duplicates()
df.drop_duplicates(subset=["city"], keep="last")
```

**How it works**

- `duplicated` marks repeated rows (or repeated values of the `subset` columns) as True, which lets you inspect them before deleting.
- `drop_duplicates` removes them; `keep="last"` keeps the final occurrence instead of the first, useful when later rows are updates.

---

## Window Functions

```python
s = pd.Series([1, 3, 2, 5, 4])

s.cumsum(), s.cummax()
s.rolling(3).mean()                  # moving average over 3 rows
s.rolling(3, min_periods=1).sum()
s.expanding().mean()                 # running mean
s.ewm(span=3).mean()                 # exponentially weighted
s.diff()                             # change from previous row
```

**How it works**

- `cumsum` and `cummax` give running totals and running maximums.
- `rolling(3).mean()` is a moving average over the current and two previous rows. The first two results are `NaN` because the window isn't full yet; `min_periods=1` relaxes that.
- `expanding()` uses all rows up to the current one, a running mean.
- `ewm(span=3)` is an exponentially weighted average: recent values count more, a smooth trend.
- `diff()` is the change from the previous row.

---

## Performance

```python
df.memory_usage(deep=True).sum() / 1e6   # MB
df.info(memory_usage="deep")

# Vectorized (fast)
df["double"] = df["test_score"] * 2

# Row-wise apply (slow, avoid on big data)
df["double"] = df.apply(lambda r: r["test_score"] * 2, axis=1)

# Downcast numbers
pd.to_numeric(df["age"], downcast="integer")
```

**How it works**

- `memory_usage(deep=True)` measures the real memory, including text. Dividing by `1e6` gives megabytes.
- The two `double` lines give the same result, but the vectorised version runs in C and is typically 100x faster than `apply` with `axis=1`.
- `downcast="integer"` picks the smallest integer type that fits.
- Most speed problems in pandas come from row loops, object text columns and CSV files. See the Big Data sheet for Polars and DuckDB when pandas isn't enough.

- Use `category` for low-cardinality strings and Parquet for storage.
- Read only the columns you need (`usecols=`).
- For data bigger than memory, look at Polars or DuckDB.

---

## Display Options

```python
pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", "{:.2f}".format)
pd.reset_option("display.float_format")

with pd.option_context("display.max_rows", 100):   # temporary, inside the block only
    print(df)
```

**How it works**

- `set_option` changes how tables print, for example showing up to 50 columns or formatting floats with 2 decimals. It never changes the data.
- `reset_option` puts a setting back to its default.
- `option_context` applies settings only inside the `with` block, so your global settings stay untouched.

---

## Common Mistakes

- **Chained assignment does nothing in pandas 3.** `df["a"][0] = 1` and `df["a"].fillna(0, inplace=True)` do not change `df`. Write `df.loc[0, "a"] = 1` and `df["a"] = df["a"].fillna(0)`.
- **Strings are not `object` in pandas 3.** `select_dtypes("object")` misses them. Use `select_dtypes(exclude="number")` or `include=["object", "string", "category"]`.
- `df.mean()` on a frame with text columns raises an error. Use `df.mean(numeric_only=True)`.
- `.loc` slices include the end label, `.iloc` slices exclude the end position.
- Merging on a key that repeats on both sides multiplies rows. Pass `validate=` to catch it.
- `groupby` on a categorical column shows empty categories unless `observed=True`.
- You cannot write a new value into a `category` column. Add it first with `.cat.add_categories()`, or convert back with `.astype(str)`.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right and tells you what's wrong if it isn't. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import pandas as pd

ex_orders = pd.DataFrame({
    "order_id":    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "customer_id": [101, 102, 101, 103, 104, 102, 101, 105, 103, 102],
    "category":    ["books", "games", "games", "books", "toys", "books", "toys", "games", "toys", "games"],
    "amount":      [12.5, 60.0, 45.0, 8.0, 22.0, 15.5, 30.0, 55.0, 18.0, 40.0],
    "order_date":  pd.to_datetime(["2024-01-03", "2024-01-15", "2024-02-01", "2024-02-11", "2024-02-20",
                                   "2024-03-02", "2024-03-09", "2024-03-15", "2024-03-21", "2024-03-30"]),
})
ex_customers = pd.DataFrame({
    "customer_id": [101, 102, 103, 104],
    "city":        ["Delhi", "Mumbai", "Delhi", "Pune"],
})
```

**How it works**

- `ex_orders` has ten orders from five customers across three categories and three months.
- `ex_customers` has a city for four of the five customers. Customer 105 is missing on purpose, as happens with real data.

### 1. Revenue per category

Create `category_revenue`: a Series with total `amount` per `category`, sorted from highest to lowest.

<details>
<summary>Solution</summary>

```python
category_revenue = ex_orders.groupby("category")["amount"].sum().sort_values(ascending=False)
category_revenue
```

**How it works**

- `groupby("category")` splits the rows into one group per category, `["amount"]` picks the column, and `.sum()` combines each group into one number.
- The result is a Series indexed by category, and `sort_values(ascending=False)` puts the biggest first.

</details>

```python
# Check your answer
assert list(category_revenue.index) == ["games", "toys", "books"], "Sort from highest to lowest"
assert category_revenue["games"] == 200.0, f"games should total 200, got {category_revenue['games']}"
print("✓ Correct")
```

### 2. One row per customer

Create `customer_summary`, a DataFrame with one row per `customer_id` and three columns: `n_orders`, `total` (sum of amount) and `first_order` (earliest date).

<details>
<summary>Solution</summary>

```python
customer_summary = ex_orders.groupby("customer_id").agg(
    n_orders=("order_id", "count"),
    total=("amount", "sum"),
    first_order=("order_date", "min"),
)
customer_summary
```

**How it works**

- Named aggregation, `new_name=(column, function)`, builds several summaries in one pass and names the columns at the same time.
- `customer_id` becomes the index. Add `.reset_index()` if you want it back as a column.
- A table like this, one row per customer with counts, totals and dates, is the usual starting point for churn and segmentation models.

</details>

```python
# Check your answer
assert set(customer_summary.columns) >= {"n_orders", "total", "first_order"}, "Need n_orders, total and first_order"
row = customer_summary.loc[101]
assert row["n_orders"] == 3 and row["total"] == 87.5, f"Customer 101 has 3 orders totalling 87.5, got {row.to_dict()}"
assert row["first_order"] == pd.Timestamp("2024-01-03")
print("✓ Correct")
```

### 3. Month by category table

Create `monthly`: a table with one row per month (`"2024-01"`, `"2024-02"`, `"2024-03"`), one column per category, total amount in each cell, and `0` where there were no sales.

<details>
<summary>Solution</summary>

```python
monthly = (ex_orders
           .assign(month=ex_orders["order_date"].dt.strftime("%Y-%m"))
           .pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0))
monthly
```

**How it works**

- `.dt.strftime("%Y-%m")` turns each date into a month label such as `"2024-03"`, and `assign` adds it as a column without changing `ex_orders`.
- `pivot_table` groups by `index` and `columns` together and puts the aggregated `values` in the cells.
- `fill_value=0` replaces the gaps. There were no toys sold in January, and that's a real zero, not missing data.

</details>

```python
# Check your answer
assert list(monthly.index) == ["2024-01", "2024-02", "2024-03"], "One row per month, as YYYY-MM"
assert monthly.loc["2024-01", "toys"] == 0, "Use 0 where nothing was sold"
assert monthly.loc["2024-03", "games"] == 95.0, "March games: 55 + 40"
print("✓ Correct")
```

### 4. Add the city, keep every order

Create `with_city`: every row of `ex_orders` with the customer's `city` added. Orders from customers who aren't in `ex_customers` must stay, with `city` set to `"unknown"`. Also store how many orders had an unknown city in `n_unknown`.

<details>
<summary>Solution</summary>

```python
with_city = ex_orders.merge(ex_customers, on="customer_id", how="left", validate="many_to_one")
n_unknown = int(with_city["city"].isna().sum())
with_city["city"] = with_city["city"].fillna("unknown")
with_city[["order_id", "customer_id", "city"]].tail(3), n_unknown
```

**How it works**

- `how="left"` keeps every order, even when no customer matches. An inner join would silently drop customer 105's order.
- `validate="many_to_one"` makes pandas raise an error if a customer appears twice in `ex_customers`, which would duplicate orders.
- Count the missing matches before filling them, so you can report how many rows had no match.

</details>

```python
# Check your answer
assert len(with_city) == len(ex_orders), "A left join on a unique key keeps the row count"
assert n_unknown == 1, f"Expected 1 order without a known city, got {n_unknown}"
assert with_city.loc[with_city["customer_id"] == 105, "city"].iloc[0] == "unknown"
print("✓ Correct")
```

### 5. Orders above the customer's average

Add a column `above_avg` to a copy of `ex_orders` called `flagged`: `True` when the order's amount is greater than that customer's own average order amount.

<details>
<summary>Solution</summary>

```python
flagged = ex_orders.copy()
flagged["cust_avg"] = flagged.groupby("customer_id")["amount"].transform("mean")
flagged["above_avg"] = flagged["amount"] > flagged["cust_avg"]
flagged[["order_id", "customer_id", "amount", "cust_avg", "above_avg"]]
```

**How it works**

- `transform("mean")` calculates each group's mean and puts it back on every row of that group, so the result lines up with the original rows. `agg` would return one row per customer instead.
- Comparing two aligned columns gives a boolean column.
- Comparing a row to its own group is a common feature: "is this purchase unusual for this customer?" often predicts fraud or churn better than the raw amount.

</details>

```python
# Check your answer
assert len(flagged) == 10 and "above_avg" in flagged, "Keep all ten rows and add above_avg"
assert flagged.set_index("order_id").loc[2, "above_avg"] and not flagged.set_index("order_id").loc[6, "above_avg"], \
    "Customer 102 averages 38.5, so order 2 (60) is above and order 6 (15.5) isn't"
assert flagged["above_avg"].sum() == 5
print("✓ Correct")
```
