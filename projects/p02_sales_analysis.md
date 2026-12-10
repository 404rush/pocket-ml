# Project: Sales Data Analysis

> Clean a messy year of online orders, answer the questions a shop owner actually asks, check the key numbers in SQL, and turn the results into charts and a one-page summary. Uses stage 2: pandas, regex, SQL and plotting.

---

## What You'll Build

The owner of a small online shop sends you a year of orders exported from their system and asks:

1. How did revenue move month by month, and which months were best?
2. Which categories and cities bring in the money?
3. What's the average order value, and how many customers come back?
4. Is there a best day of the week to run promotions?

You'll deliver a cleaned dataset, the answers with numbers, three charts and a short written summary. Plan on 5 to 8 hours.

---

## Step 1: Get the Data

The export is generated here so the project runs anywhere. In your own version, swap in a real dataset (the Portfolio section suggests some).

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sqlite3
import tempfile
from pathlib import Path

rng = np.random.default_rng(2)
n = 6000
cities_clean = ["Delhi", "Mumbai", "Bengaluru", "Pune", "Jaipur"]
city_messy = {"Delhi": ["Delhi", "delhi", " New Delhi", "DELHI"], "Mumbai": ["Mumbai", "mumbai ", "Bombay"],
              "Bengaluru": ["Bengaluru", "Bangalore", "bangalore"], "Pune": ["Pune", "pune"], "Jaipur": ["Jaipur"]}
true_city = rng.choice(cities_clean, n, p=[0.32, 0.27, 0.2, 0.13, 0.08])
day = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 366, n), unit="D")
season = 1 + 0.35 * np.isin(day.month, [10, 11, 12]) + 0.15 * (day.day_of_week >= 5)
price = {"electronics": 2400, "fashion": 900, "home": 1300, "books": 350, "beauty": 600}
cat = rng.choice(list(price), n, p=[0.18, 0.3, 0.2, 0.17, 0.15])
qty = rng.integers(1, 4, n)
amount = np.array([price[c] for c in cat]) * qty * rng.uniform(0.7, 1.3, n) * season

raw = pd.DataFrame({
    "order_id": np.arange(100001, 100001 + n),
    "customer_id": rng.integers(1, 2200, n),
    "order_date": day.strftime("%Y-%m-%d"),
    "city": [rng.choice(city_messy[c]) for c in true_city],
    "category": cat,
    "quantity": qty,
    "amount": [f"₹{a:,.2f}" for a in amount],
})
raw.loc[rng.choice(n, 90, replace=False), "quantity"] *= -1                 # returns
raw.loc[rng.choice(n, 60, replace=False), "category"] = None                # missing category
raw = pd.concat([raw, raw.sample(40, random_state=2)], ignore_index=True)   # duplicated rows from a re-export

work = Path(tempfile.mkdtemp())
raw.to_csv(work / "orders_export.csv", index=False)
work / "orders_export.csv"
```

**How it works**

- The generator builds in the problems real exports have: five spellings of Delhi, "Bombay" and "Bangalore" for the cities' old names, amounts stored as text with ₹ and commas, returns recorded as negative quantities, missing categories and 40 duplicated rows.
- It also builds in patterns for you to discover, such as a festive-season peak and busier weekends. Finding them is the analysis.
- From here on, treat the file as if a client sent it: you only know what you can see in it.

---

## Step 2: First Look

```python
orders = pd.read_csv(work / "orders_export.csv")
print(orders.shape)
print(orders.dtypes)
print(orders.isna().sum())
print(orders["city"].value_counts().head(12))
orders.head()
```

**How it works**

- Shape, types, missing values and the value counts of text columns: this five-minute audit finds most problems before they spoil an answer.
- `amount` is stored as text (`object`), so it can't be summed yet. `city` has many more values than there are cities.
- Write down each problem as you find it. That list becomes the "Data cleaning" part of your write-up.

---

## Step 3: Clean It

```python
city_map = {"new delhi": "Delhi", "delhi": "Delhi", "mumbai": "Mumbai", "bombay": "Mumbai",
            "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "pune": "Pune", "jaipur": "Jaipur"}

clean = (orders
         .drop_duplicates()
         .assign(
             order_date=lambda d: pd.to_datetime(d["order_date"], format="%Y-%m-%d"),
             city=lambda d: d["city"].str.strip().str.lower().map(city_map),
             amount=lambda d: d["amount"].str.replace(r"[^\d.]", "", regex=True).astype(float),
             category=lambda d: d["category"].fillna("unknown"),
             is_return=lambda d: d["quantity"] < 0,
         ))
sales = clean[~clean["is_return"]].copy()

print(f"{len(orders) - len(clean)} duplicates removed, {clean['is_return'].sum()} returns set aside")
print("unmapped cities:", clean["city"].isna().sum())
sales.describe(include="all").T[["count", "unique", "mean", "min", "max"]]
```

**How it works**

- `drop_duplicates()` removes rows that are identical in every column, which is what a re-export creates. Check the count makes sense (40 here) rather than trusting it blindly.
- Cities are normalised by trimming and lowercasing first, then mapped. Any spelling not in the map becomes `NaN`, and printing that count tells you whether you missed one.
- Amounts lose the ₹ sign and commas before conversion. Returns are kept in `clean` but excluded from `sales`, because they're a different question ("what's our return rate?").
- Method chaining with `assign` keeps every cleaning rule in one readable block that you can re-run on next month's export.

```python
# Check your answer
assert len(clean) == 6000 and clean["city"].isna().sum() == 0 and clean["city"].nunique() == 5
assert clean["amount"].dtype == float and (sales["quantity"] > 0).all()
print("✓ Correct")
```

---

## Step 4: Answer the Questions

```python
sales["month"] = sales["order_date"].dt.to_period("M").astype(str)
monthly = sales.groupby("month")["amount"].sum().round(0)

by_category = sales.groupby("category")["amount"].agg(revenue="sum", orders="size", avg_order="mean").round(0) \
                   .sort_values("revenue", ascending=False)
by_city = sales.groupby("city")["amount"].sum().sort_values(ascending=False).round(0)

aov = sales["amount"].mean()
orders_per_customer = sales.groupby("customer_id").size()
repeat_share = (orders_per_customer >= 2).mean()

by_weekday = (sales.assign(weekday=sales["order_date"].dt.day_name())
                   .groupby("weekday")["amount"].mean()
                   .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).round(0))

print("Best months:", monthly.nlargest(3).to_dict())
print(f"Average order value: ₹{aov:,.0f}; customers with 2+ orders: {repeat_share:.0%}")
by_category
```

**How it works**

- Each business question maps to one groupby: by month, by category, by city, by customer, by weekday.
- The category table reports revenue, order count and average order value together, because they tell different stories: books sell often but cheaply; electronics sell less often for much more.
- Repeat rate is the share of customers with two or more orders. It's a simple, honest loyalty measure that owners understand.
- `reindex` puts weekdays in calendar order. Alphabetical order (Friday, Monday, ...) makes the chart hard to read.

```python
# Check your answer
assert len(monthly) == 12 and set(monthly.nlargest(3).index) <= {"2024-10", "2024-11", "2024-12"}, "The festive season should top the year"
assert by_weekday[["Saturday", "Sunday"]].mean() > by_weekday[["Monday", "Tuesday", "Wednesday"]].mean()
assert by_category.index[0] == "electronics"
print("✓ Correct")
```

---

## Step 5: Cross-Check in SQL

```python
conn = sqlite3.connect(":memory:")
sales.assign(order_date=sales["order_date"].dt.strftime("%Y-%m-%d")).to_sql("sales", conn, index=False)

sql_monthly = pd.read_sql("""
    SELECT strftime('%Y-%m', order_date) AS month, ROUND(SUM(amount), 0) AS revenue
    FROM sales
    GROUP BY month
    ORDER BY month
""", conn).set_index("month")["revenue"]

top_customers = pd.read_sql("""
    SELECT customer_id, COUNT(*) AS orders, ROUND(SUM(amount), 0) AS spend
    FROM sales
    GROUP BY customer_id
    ORDER BY spend DESC
    LIMIT 5
""", conn)

print("pandas and SQL agree:", np.allclose(sql_monthly.values, monthly.values))
top_customers
```

**How it works**

- Getting the same number two independent ways is the cheapest way to catch a mistake before the client does.
- Many companies keep their data in a SQL database, so you'll often write the query first and use pandas for what comes after.
- `strftime('%Y-%m', ...)` is SQLite's way to get the month. Dates are stored as ISO text, which sorts correctly.

---

## Step 6: Chart the Story

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

(monthly / 1e5).plot(ax=axes[0], marker="o")
axes[0].set(title="Revenue by month", xlabel="", ylabel="₹ lakh")
axes[0].tick_params(axis="x", labelrotation=45)

(by_category["revenue"] / 1e5).sort_values().plot.barh(ax=axes[1], color="tab:blue")
axes[1].set(title="Revenue by category", xlabel="₹ lakh", ylabel="")

by_weekday.plot.bar(ax=axes[2], color=["tab:gray"] * 5 + ["tab:orange"] * 2)
axes[2].set(title="Average order value by weekday", xlabel="", ylabel="₹")
axes[2].tick_params(axis="x", labelrotation=45)

fig.tight_layout()
fig.savefig(work / "sales_summary.png", dpi=150)
plt.show()
```

**How it works**

- Three charts, three questions: a line for change over time, sorted horizontal bars for comparing categories, and bars with the weekend highlighted to make the point without a legend.
- Revenue in lakh (1 lakh = 100,000) keeps the axis numbers short and familiar for an Indian business. Use whatever unit your reader uses.
- Saving at 150 dpi gives a file that stays sharp in slides and documents.

---

## Step 7: Write the Summary

```python
best = monthly.idxmax()
festive_share = monthly[["2024-10", "2024-11", "2024-12"]].sum() / monthly.sum()
weekend_lift = by_weekday[["Saturday", "Sunday"]].mean() / by_weekday.drop(["Saturday", "Sunday"]).mean() - 1
return_rate = clean["is_return"].mean()

summary = f"""Sales review, 2024
- Revenue was ₹{monthly.sum() / 1e7:.2f} crore across {len(sales):,} orders. October to December brought {festive_share:.0%} of it; the best month was {best}.
- {by_category.index[0].title()} earns the most ({by_category['revenue'].iloc[0] / monthly.sum():.0%} of revenue), from {by_category['orders'].iloc[0]:,} orders.
- {by_city.index[0]} is the biggest city at {by_city.iloc[0] / by_city.sum():.0%} of revenue.
- The average order is ₹{aov:,.0f}. {repeat_share:.0%} of customers ordered more than once.
- Weekend orders are {weekend_lift:.0%} larger on average, so weekend promotions are worth testing.
- {return_rate:.1%} of orders were returns; {(clean['category'] == 'unknown').sum()} orders had no category in the export."""
print(summary)
```

**How it works**

- Every number in the summary is computed, so when next month's export arrives you re-run the notebook and the text updates itself.
- Each line starts with the finding, then the evidence. The owner reads the first few words of each line; make those count.
- The last line reports data problems openly. Saying what the data can't tell you builds trust.

---

## Make It Yours

- Add a cohort table: for customers grouped by first-order month, what share ordered again in each later month?
- Calculate revenue per customer by city and see whether the biggest city also has the most valuable customers.
- Turn the notebook into a script that takes the export path as an argument and writes the charts and summary to a folder.

## Put It in Your Portfolio

Redo the analysis on real data, for example the Online Retail dataset from the UCI Machine Learning Repository, or the Brazilian e-commerce dataset by Olist on Kaggle. Lead the README with the summary and the chart, then explain the cleaning decisions. A reader should understand the findings in 30 seconds.
