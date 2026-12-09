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

---

## Creating Objects

```python
pd.DataFrame({"a": [1, 2], "b": [3, 4]})                 # from dict of columns
pd.DataFrame([{"a": 1, "b": 3}, {"a": 2, "b": 4}])       # from list of rows
pd.DataFrame(np.zeros((2, 3)), columns=["x", "y", "z"])  # from array
pd.Series([1, 2, 3], index=["a", "b", "c"], name="values")
pd.date_range("2024-01-01", periods=5, freq="D")
```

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

---

## Duplicates

```python
df.duplicated(subset=["city"])                     # mask
df.drop_duplicates()
df.drop_duplicates(subset=["city"], keep="last")
```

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

---

## Common Mistakes

- **Chained assignment does nothing in pandas 3.** `df["a"][0] = 1` and `df["a"].fillna(0, inplace=True)` do not change `df`. Write `df.loc[0, "a"] = 1` and `df["a"] = df["a"].fillna(0)`.
- **Strings are not `object` in pandas 3.** `select_dtypes("object")` misses them. Use `select_dtypes(exclude="number")` or `include=["object", "string", "category"]`.
- `df.mean()` on a frame with text columns raises an error. Use `df.mean(numeric_only=True)`.
- `.loc` slices include the end label, `.iloc` slices exclude the end position.
- Merging on a key that repeats on both sides multiplies rows. Pass `validate=` to catch it.
- `groupby` on a categorical column shows empty categories unless `observed=True`.
- You cannot write a new value into a `category` column. Add it first with `.cat.add_categories()`, or convert back with `.astype(str)`.
