# Challenge: Demand Forecasting

> Forecast a store's daily sales four weeks ahead, test every method with a proper backtest, and beat the seasonal baseline with a machine learning model that knows about promotions and festivals. Uses stage 5: time series, feature engineering and gradient boosting.

---

## The Brief

A grocery store plans staff and stock four weeks ahead. Today they copy last year's numbers. They give you three years of daily sales, their promotion calendar (past and planned) and the festival dates, and ask for:

1. A forecast for each of the next 28 days, with a range for planning.
2. Evidence that it beats what they do now, measured the way they'll use it: four weeks ahead.

Try each milestone first, then compare with the hidden solution and run the check. Plan on 6 to 8 hours.

---

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
dates = pd.date_range("2022-01-01", "2025-01-28", freq="D")
festivals = pd.to_datetime(["2022-10-24", "2023-11-12", "2024-11-01",          # Diwali
                            "2022-03-18", "2023-03-08", "2024-03-25",          # Holi
                            "2022-12-25", "2023-12-25", "2024-12-25"])
t = np.arange(len(dates))
weekday_effect = np.array([0.92, 0.88, 0.9, 0.95, 1.05, 1.22, 1.18])[dates.day_of_week]
yearly = 1 + 0.08 * np.sin(2 * np.pi * (dates.day_of_year - 80) / 365.25)
days_to_fest = np.min(np.abs((dates.values[:, None] - festivals.values[None, :]).astype("timedelta64[D]").astype(int)), axis=1)
festival_boost = 1 + 0.6 * np.exp(-days_to_fest / 3)
promo = rng.random(len(dates)) < 0.08
sales = (900 + 0.25 * t) * weekday_effect * yearly * festival_boost * np.where(promo, 1.3, 1.0) * rng.lognormal(0, 0.06, len(dates))

store = pd.DataFrame({"sales": sales.round(0), "promo": promo}, index=dates)
history = store.loc[:"2024-12-31"].copy()
future = store.loc["2025-01-01":].copy()       # the 28 days to forecast; only `promo` would be known in advance
history.tail()
```

**How it works**

- Sales rise slowly over three years, peak on Fridays and Saturdays, swing a little with the seasons, jump for a few days around festivals, and rise 30% on promotion days.
- `history` is what you'd be given. `future` holds the next 28 days. You may use its `promo` column (the plan is known in advance) but its `sales` only for the final score.
- The festival list includes past dates only; in production you'd keep a calendar of upcoming ones.

---

## Milestone 1: Look Before You Model

Create `weekly_pattern` (average sales by weekday name, Monday first, as a share of the overall mean) and `festival_lift` (average sales on festival days divided by average sales on the same weekdays in the two weeks before). Plot the last year of daily sales with festival days marked.

<details>
<summary>Solution</summary>

```python
names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekly_pattern = (history.groupby(history.index.day_of_week)["sales"].mean() / history["sales"].mean())
weekly_pattern.index = names

lifts = []
for f in festivals:
    same_weekday = [f - pd.Timedelta(days=7), f - pd.Timedelta(days=14)]
    lifts.append(history.loc[f, "sales"] / history.loc[same_weekday, "sales"].mean())
festival_lift = float(np.mean(lifts))

ax = history.loc["2024", "sales"].plot(figsize=(12, 3.5), lw=0.8, title="Daily sales, 2024")
for f in festivals[festivals.year == 2024]:
    ax.axvline(f, color="tab:orange", ls="--", lw=1)
plt.show()
weekly_pattern.round(2), round(festival_lift, 2)
```

**How it works**

- The weekday shares show the strongest pattern: weekends sell about 20% above average. Any forecast that misses this is useless for staffing.
- Comparing each festival with the same weekday one and two weeks before isolates the festival effect from the weekly pattern.
- Plotting a year with events marked catches things numbers hide, such as a dip from a store closure that should be treated as missing.

</details>

```python
# Check your answer
assert list(weekly_pattern.index) == names and weekly_pattern["Saturday"] > 1.15 > weekly_pattern["Tuesday"]
assert 1.3 < festival_lift < 2.0, f"Festival days should sell clearly more, got {festival_lift:.2f}"
print("✓ Correct")
```

---

## Milestone 2: Build a Backtest

Write `backtest(forecast_fn, data, n_folds=4, horizon=28)`. For each fold, cut the data at an origin, call `forecast_fn(train, future_rows)` (where `future_rows` has the dates and `promo` but no sales) and compare its 28 predictions with the truth. The last fold should end on the last day of `data`, and folds should be 28 days apart. Return a DataFrame with each fold's origin, `mae` and `wape` (sum of absolute errors divided by sum of sales).

<details>
<summary>Solution</summary>

```python
def backtest(forecast_fn, data, n_folds=4, horizon=28):
    rows = []
    for k in range(n_folds, 0, -1):
        cut = len(data) - k * horizon
        train, test = data.iloc[:cut], data.iloc[cut:cut + horizon]
        pred = np.asarray(forecast_fn(train, test.drop(columns="sales")), dtype=float)
        err = np.abs(test["sales"].to_numpy() - pred)
        rows.append({"origin": test.index[0].date(), "mae": err.mean(), "wape": err.sum() / test["sales"].sum()})
    return pd.DataFrame(rows)
```

**How it works**

- A backtest replays history: pretend it's each origin date, forecast the next 28 days with only the data before it, then score against what happened.
- Several folds stop one unusual month (a festival, say) from deciding which method wins.
- WAPE is easy to explain ("we're off by 6% of sales") and, unlike MAPE, doesn't blow up on slow days.
- Every method gets the same function and folds, so the comparison is fair.

</details>

```python
# Check your answer
probe = backtest(lambda tr, fut: np.full(len(fut), tr["sales"].mean()), history)
assert len(probe) == 4 and str(probe["origin"].iloc[-1]) == "2024-12-04"
assert (probe["wape"] > 0).all()
print("✓ Correct")
```

---

## Milestone 3: Baselines

Write two forecast functions and backtest them on `history`: `last_year` (the store's current method: the value from 364 days earlier, which is the same weekday) and `seasonal_naive_4w` (for each future day, the mean of the same weekday over the last four weeks of training data). Store the mean WAPE of each in `scores`.

<details>
<summary>Solution</summary>

```python
def last_year(train, fut):
    return train["sales"].reindex(fut.index - pd.Timedelta(days=364)).to_numpy()

def seasonal_naive_4w(train, fut):
    recent = train["sales"].iloc[-28:]
    by_weekday = recent.groupby(recent.index.day_of_week).mean()
    return by_weekday.reindex(fut.index.day_of_week).to_numpy()

scores = {
    "last year (current method)": backtest(last_year, history)["wape"].mean(),
    "same weekday, last 4 weeks": backtest(seasonal_naive_4w, history)["wape"].mean(),
}
pd.Series(scores).round(4)
```

**How it works**

- 364 days is exactly 52 weeks, so "last year" lines up weekdays. It misses a year of growth and moves with last year's promotions and festivals.
- Averaging the same weekday over the last four weeks keeps the weekly pattern and the current level, which is usually a much stronger baseline.
- Any model you build has to beat both. If it doesn't, ship the baseline: it's simpler and nobody needs to maintain it.

</details>

```python
# Check your answer
assert set(scores) == {"last year (current method)", "same weekday, last 4 weeks"}
assert all(0 < v < 0.3 for v in scores.values())
print("✓ Correct")
```

---

## Milestone 4: Holt-Winters

Add `holt_winters`: fit `ExponentialSmoothing` with additive trend, multiplicative weekly season and a damped trend on the last 365 days of training data, and forecast the horizon. Backtest it and add its WAPE to `scores`.

<details>
<summary>Solution</summary>

```python
import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def holt_winters(train, fut):
    y = train["sales"].iloc[-365:].asfreq("D")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # convergence chatter from the optimiser
        model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=7).fit()
    return model.forecast(len(fut)).to_numpy()

scores["Holt-Winters"] = backtest(holt_winters, history)["wape"].mean()
pd.Series(scores).round(4)
```

**How it works**

- Holt-Winters tracks level, trend and a weekly pattern. `seasonal="mul"` makes weekends a percentage above weekdays, which fits a growing store better than a fixed number.
- A damped trend flattens out over the horizon, which stops a recent upswing being extended forever.
- It knows nothing about promotions or festivals. Here it does worse than both baselines: festival spikes inside its one-year window pull its level and trend around. A more sophisticated method isn't automatically better, which is why every method goes through the same backtest.

</details>

```python
# Check your answer
assert "Holt-Winters" in scores and 0 < scores["Holt-Winters"] < 0.3
print("✓ Correct")
```

---

## Milestone 5: A Model That Knows the Calendar

Write `make_features(dates_index, promo, sales_history)` that builds, for each date: weekday, day of year, month, `promo`, days to the nearest festival (capped at 30), a time index, and lags that are always known 28 days ahead: the same weekday 4 and 5 weeks earlier (`lag_28`, `lag_35`). Then write `gbm` (a `HistGradientBoostingRegressor` trained on the last two years of training data) and backtest it.

<details>
<summary>Hint</summary>

To get `lag_28` for future dates, reindex the full sales series (training history only) at `date - 28 days`. For the 28-day horizon those dates are always inside the training data. Predict the log of sales and convert back, so the model learns percentage effects.

</details>

<details>
<summary>Solution</summary>

```python
from sklearn.ensemble import HistGradientBoostingRegressor

def make_features(idx, promo, sales_history):
    fest_gap = np.min(np.abs((idx.values[:, None] - festivals.values[None, :]).astype("timedelta64[D]").astype(int)), axis=1)
    return pd.DataFrame({
        "weekday": idx.day_of_week,
        "day_of_year": idx.day_of_year,
        "month": idx.month,
        "promo": np.asarray(promo, dtype=int),
        "days_to_festival": np.minimum(fest_gap, 30),
        "t": (idx - pd.Timestamp("2022-01-01")).days,
        "lag_28": sales_history.reindex(idx - pd.Timedelta(days=28)).to_numpy(),
        "lag_35": sales_history.reindex(idx - pd.Timedelta(days=35)).to_numpy(),
    }, index=idx)

def gbm(train, fut):
    tr = train.iloc[-730:]
    X_tr = make_features(tr.index, tr["promo"], train["sales"])
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                          categorical_features=[0], random_state=0)
    model.fit(X_tr, np.log(tr["sales"]))
    X_fut = make_features(fut.index, fut["promo"], train["sales"])
    return np.exp(model.predict(X_fut))

scores["gradient boosting + calendar"] = backtest(gbm, history)["wape"].mean()
comparison = pd.Series(scores).sort_values().round(4)
comparison
```

**How it works**

- Only features known on the forecast day are allowed. Promotions are planned and festivals are on the calendar, so both are fair. Yesterday's sales aren't, for a forecast 28 days out, which is why the shortest lag is 28.
- Predicting `log(sales)` turns multiplicative effects (+30% on a promotion) into additions, which trees fit more easily, and keeps forecasts positive.
- `categorical_features=[0]` treats weekday as a category, so the model doesn't have to learn that Sunday (6) is next to Monday (0).
- Trees can't extrapolate a trend beyond the values they've seen. The lag features carry the current level forward, which handles the slow growth here; a strong trend would need detrending first.

</details>

```python
# Check your answer
assert comparison.index[0] == "gradient boosting + calendar", f"The calendar-aware model should win, got {comparison.index[0]}"
assert comparison.iloc[0] < 0.75 * scores["last year (current method)"]
print("✓ Correct")
```

---

## Milestone 6: The Final Forecast With a Range

Train on all of `history` and forecast `future` with the gradient boosting approach as `forecast`. Add a planning range from two extra models trained with `loss="quantile"` at 0.1 and 0.9 (`low`, `high`). Report the WAPE on `future` and how many of the 28 actual values fell inside the range.

<details>
<summary>Solution</summary>

```python
def gbm_quantile(train, fut, q):
    tr = train.iloc[-730:]
    model = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=400, learning_rate=0.05,
                                          max_leaf_nodes=15, categorical_features=[0], random_state=0)
    model.fit(make_features(tr.index, tr["promo"], train["sales"]), np.log(tr["sales"]))
    return np.exp(model.predict(make_features(fut.index, fut["promo"], train["sales"])))

fut_rows = future.drop(columns="sales")
forecast = pd.DataFrame({
    "forecast": gbm(history, fut_rows),
    "low": gbm_quantile(history, fut_rows, 0.1),
    "high": gbm_quantile(history, fut_rows, 0.9),
}, index=future.index).round(0)
final_wape = (forecast["forecast"] - future["sales"]).abs().sum() / future["sales"].sum()
inside = int(future["sales"].between(forecast["low"], forecast["high"]).sum())

ax = history["sales"].loc["2024-11-15":].plot(figsize=(12, 3.5), label="history", color="tab:gray")
future["sales"].plot(ax=ax, label="actual", color="black")
forecast["forecast"].plot(ax=ax, label="forecast", color="tab:blue")
ax.fill_between(forecast.index, forecast["low"], forecast["high"], alpha=0.25, color="tab:blue", label="10 to 90% range")
ax.legend(); plt.show()
round(final_wape, 4), f"{inside} of 28 days inside the range"
```

**How it works**

- Quantile loss trains a model to predict a percentile instead of the average, so the 0.1 and 0.9 models bracket where 80% of days should fall.
- The range is what planners need: staff for the forecast, keep stock for the high end.
- Check the range. An honest 80% range should contain about 22 of the 28 days. Here only 16 do, so the range is too narrow: quantile models are often overconfident. Say so in the report, and widen it with the backtest errors (see the stretch goals).

</details>

```python
# Check your answer
assert len(forecast) == 28 and (forecast["low"] <= forecast["high"]).all()
assert final_wape < scores["last year (current method)"] and inside >= 15
print("✓ Correct")
```

---

## Stretch Goals

- Calibrate the range with the errors from your backtest folds (split conformal prediction) so that 80% of days really land inside.
- Forecast 50 stores at once with one global model and a `store_id` feature, the approach used in the M5 forecasting competition.
- Add the weather or school holidays as features, and measure what each adds in the backtest.
- Compare with `statsforecast` or `prophet` using the same `backtest` function.

## Put It in Your Portfolio

Use a real dataset such as Rossmann Store Sales or the M5 Forecasting competition data, both on Kaggle. Lead with the backtest table (your model against the current method), then the forecast chart with its range. Explain which features are known in advance and why that matters; it's the mistake most forecasting portfolios make.
