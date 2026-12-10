# Time Series Cheat Sheet

> Explore, decompose and forecast data ordered in time, with pandas, statsmodels and scikit-learn.

---

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", "2024-12-31", freq="D")
t = np.arange(len(idx))
sales = (200 + 0.08 * t                                    # trend
         + 25 * np.sin(2 * np.pi * t / 365.25)             # yearly seasonality
         + 15 * (idx.day_of_week >= 5)                       # weekend bump
         + rng.normal(0, 8, len(idx)))
ts = pd.Series(sales, index=idx, name="sales")
monthly = ts.resample("MS").sum()                          # month-start totals
```

**How it works**

- We build four years of daily sales from known parts: a rising trend, a yearly wave (`sin` with a period of 365.25 days), a weekend bump and random noise. Knowing the ingredients makes it easy to check what each method finds.
- A `Series` with a `DatetimeIndex` is the natural shape for a time series in pandas.
- `resample("MS").sum()` adds up each month and labels it by the month start, giving a monthly series for the classical models.

---

## Time Series Basics in pandas

```python
ts.index.freq, ts.index.min(), ts.index.max()
ts.loc["2024-03"]                          # one month
ts.loc["2024-03-01":"2024-03-15"]          # inclusive range

ts.resample("W").mean()                    # weekly average
ts.resample("ME").sum()                    # month-end totals ("M" is deprecated)
ts.resample("QS").agg(["sum", "mean"])     # quarterly
ts.asfreq("D")                             # make the frequency explicit (gaps become NaN)

ts.shift(1)                                # previous value (lag)
ts.diff()                                  # change from the previous value
ts.diff(7)                                 # change from the same day last week
ts.pct_change(fill_method=None)
ts.rolling(7).mean()                       # 7-day moving average
ts.rolling(30, center=True).mean()         # centred: for plotting only, it uses the future
ts.ewm(span=14).mean()                     # exponentially weighted average
ts.expanding().max()                       # running maximum
```

**How it works**

- With dates as the index, string slicing selects periods: a whole month, or a range with both ends included.
- `resample` changes frequency: weekly means, month-end totals, or several aggregations per quarter. `asfreq` makes the frequency explicit and reveals gaps.
- `shift(1)` lags the series (yesterday's value on today's row), `diff()` gives day-to-day change and `diff(7)` the change from the same weekday last week.
- `rolling(7).mean()` is a 7-day moving average that smooths out the weekly pattern. `center=True` looks forward too, so only use it for plots.
- `ewm` weights recent values more, and `expanding().max()` is the running maximum.

| Alias | Frequency |
|-------|-----------|
| `D` | Calendar day |
| `B` | Business day |
| `W` / `W-MON` | Week (ending Sunday / Monday) |
| `ME` / `MS` | Month end / month start |
| `QE` / `QS` | Quarter end / start |
| `YE` / `YS` | Year end / start |
| `h`, `min`, `s` | Hour, minute, second |

---

## Missing Dates & Values

```python
gappy = ts.drop(ts.sample(30, random_state=1).index)
full = gappy.asfreq("D")                   # re-insert the missing dates as NaN
full.isna().sum()
full.ffill()                               # carry the last value forward
full.interpolate(method="time")            # linear in time
```

**How it works**

- We delete 30 random days, then `asfreq("D")` puts the missing dates back as `NaN` so the gaps are visible.
- `ffill` repeats the last known value, suitable for things like prices or inventory.
- `interpolate(method="time")` draws a straight line between known values and accounts for uneven gaps.

---

## Visual Exploration

```python
fig, axes = plt.subplots(3, 1, figsize=(10, 8))
ts.plot(ax=axes[0], alpha=0.5, title="Daily sales")
ts.rolling(30).mean().plot(ax=axes[0], color="black")
ts.groupby(ts.index.day_of_week).mean().plot(kind="bar", ax=axes[1], title="Average by weekday (0 = Mon)")
ts.groupby(ts.index.month).mean().plot(ax=axes[2], marker="o", title="Average by month")
fig.tight_layout()
```

**How it works**

- The first panel shows daily sales with a 30-day rolling mean on top, revealing the trend and yearly cycle.
- Grouping by weekday (`day_of_week`, 0 = Monday) shows the weekend bump, and grouping by month shows the seasonal shape.
- These three plots usually tell you which components a forecasting model needs before you fit anything.

---

## Decomposition

Split a series into trend + seasonality + remainder.

```python
from statsmodels.tsa.seasonal import seasonal_decompose, STL

seasonal_decompose(monthly, model="additive", period=12).plot()    # classic
stl = STL(monthly, period=12, robust=True).fit()                    # robust to outliers
stl.plot()
trend, seasonal, resid = stl.trend, stl.seasonal, stl.resid
strength = max(0, 1 - resid.var() / (seasonal + resid).var())       # seasonal strength, 0..1
```

**How it works**

- **Decomposition** separates a series into trend, seasonality and the leftover (residual).
- `seasonal_decompose` is the classic version; `period=12` because the monthly data repeats every 12 months. **STL** is more flexible, and `robust=True` stops outliers from distorting the components.
- The seasonal strength formula compares the residual's variance with the variance of seasonal plus residual: values near 1 mean strong, regular seasonality.

Use `model="multiplicative"` (or log-transform first) when the seasonal swings grow with the level.

---

## Stationarity

Many classical models need a series whose mean and variance don't change over time.

```python
from statsmodels.tsa.stattools import adfuller, kpss

# result_object=True needs statsmodels 0.15+. On older versions use adfuller(monthly)[1]
adf_p = adfuller(monthly, result_object=True).pvalue                           # H₀: NOT stationary (unit root)
kpss_p = kpss(monthly, regression="c", nlags="auto", result_object=True).pvalue   # H₀: stationary
print(f"ADF p={adf_p:.3f}  KPSS p={kpss_p:.3f}")

stationary = monthly.diff().dropna()                   # remove trend
seasonal_diff = monthly.diff(12).dropna()              # remove yearly seasonality
log_diff = np.log(monthly).diff().dropna()             # stabilize variance, then difference
```

**How it works**

- A **stationary** series has a stable mean and variance over time, which ARIMA-type models assume.
- The **ADF** test assumes "not stationary", so a small p-value means stationary; **KPSS** assumes the opposite. Using both, as the table below shows, avoids misleading single results. `result_object=True` returns named fields such as `.pvalue`.
- `diff()` removes a trend, `diff(12)` removes yearly seasonality, and taking logs before differencing also stabilises growing variance.

| ADF | KPSS | Meaning |
|-----|------|---------|
| p < 0.05 | p > 0.05 | Stationary |
| p > 0.05 | p < 0.05 | Not stationary: difference it |
| both < 0.05 | | Trend-stationary: detrend |

---

## Autocorrelation

```python
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
plot_acf(ts.diff().dropna(), lags=30, ax=axes[0])     # spikes at 7, 14, 21 = weekly pattern
plot_pacf(ts.diff().dropna(), lags=30, ax=axes[1])
fig.tight_layout()

acf(monthly, nlags=12)[12]                            # correlation with the same month last year
```

**How it works**

- **Autocorrelation** (ACF) is the correlation between the series and lagged copies of itself. Spikes at lags 7, 14 and 21 reveal the weekly pattern.
- **Partial autocorrelation** (PACF) removes the effect of shorter lags, showing each lag's direct link. Both plots are drawn on the differenced series.
- `acf(monthly)[12]` reads one value: how strongly each month resembles the same month last year.

Rule of thumb for ARIMA orders on a stationary series: PACF cutting off after lag p suggests AR(p); ACF cutting off after lag q suggests MA(q).

---

## Train / Test Split for Time

Never shuffle. Train on the past, test on the future.

```python
train, test = monthly[:-12], monthly[-12:]           # hold out the last 12 months
horizon = len(test)

from sklearn.model_selection import TimeSeriesSplit
for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=4, test_size=6).split(monthly)):
    print(fold, monthly.index[tr[-1]].date(), "->", monthly.index[te[0]].date(), monthly.index[te[-1]].date())
```

**How it works**

- Time series must be split by time: train on earlier data, test on the most recent period. Here the last 12 months are held out.
- `TimeSeriesSplit` creates several expanding training windows, each followed by a test window of 6 points. The printout shows every fold trains only on the past and tests on the future.

---

## Baselines First

```python
naive = pd.Series(train.iloc[-1], index=test.index)                 # last value
seasonal_naive = pd.Series(train.iloc[-12:].to_numpy(), index=test.index)   # same month last year
mean_fc = pd.Series(train.mean(), index=test.index)
drift = train.iloc[-1] + (train.iloc[-1] - train.iloc[0]) / (len(train) - 1) * np.arange(1, horizon + 1)
```

**How it works**

- **Naive**: repeat the last value. **Seasonal naive**: repeat the same month from last year. **Mean**: predict the training average. **Drift**: extend the line from the first to the last observation.
- These take one line each and are surprisingly hard to beat. Any real model should be compared against them.

A model that can't beat the seasonal naive forecast isn't adding anything.

---

## Forecast Metrics

```python
def mae(y, f): return np.mean(np.abs(np.asarray(y) - np.asarray(f)))
def rmse(y, f): return np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2))
def mape(y, f): return np.mean(np.abs((np.asarray(y) - np.asarray(f)) / np.asarray(y)))
def mase(y, f, train, m=12):
    tr = np.asarray(train)
    scale = np.mean(np.abs(tr[m:] - tr[:-m]))   # error of the seasonal naive forecast in training
    return mae(y, f) / scale                     # < 1 means better than that baseline

for name, fc in [("naive", naive), ("seasonal naive", seasonal_naive), ("mean", mean_fc)]:
    print(f"{name:15s} MAE={mae(test, fc):8.1f}  MAPE={mape(test, fc):.1%}  MASE={mase(test, fc, train):.2f}")
```

**How it works**

- MAE, RMSE and MAPE are written from scratch, so it's clear exactly what each computes.
- **MASE** divides the model's MAE by the error of the seasonal naive forecast on the training data, so 1 means "no better than repeating last year" and below 1 means better. It works across series of different scales and doesn't break near zero.
- The loop scores the three baselines, setting the bar for the models below.

---

## Exponential Smoothing (ETS / Holt-Winters)

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
hw_fc = hw.forecast(horizon)
print(f"Holt-Winters MAE={mae(test, hw_fc):.1f}")
```

**How it works**

- **Exponential smoothing** forecasts with weighted averages that give recent observations more weight.
- `trend="add"` and `seasonal="add"` with `seasonal_periods=12` make it **Holt-Winters**: it tracks the level, the trend and a 12-month seasonal pattern, then projects all three forward with `forecast(horizon)`.
- The table shows which settings give which model; multiplicative seasonality suits series whose swings grow with their level.

| `trend` | `seasonal` | Model |
|---------|-----------|-------|
| None | None | Simple exponential smoothing (level only) |
| `"add"` | None | Holt's linear trend |
| `"add"` | `"add"` | Holt-Winters additive |
| `"add"` | `"mul"` | Holt-Winters multiplicative (seasonality grows with level) |

---

## ARIMA / SARIMAX

ARIMA(p, d, q): p autoregressive lags, d differences, q moving-average lags. SARIMA adds a seasonal (P, D, Q, m) part. The X stands for extra predictors (exogenous variables).

```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

sarima = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12)).fit(disp=False)
print(sarima.summary().tables[1])
pred = sarima.get_forecast(horizon)
sarima_fc = pred.predicted_mean
ci = pred.conf_int(alpha=0.05)                       # 95% prediction interval
print(f"SARIMA MAE={mae(test, sarima_fc):.1f}  AIC={sarima.aic:.1f}")

sarima.plot_diagnostics(figsize=(10, 6))             # residuals should look like white noise

# Plot forecast with interval
ax = monthly.plot(label="actual", figsize=(10, 4))
sarima_fc.plot(ax=ax, label="SARIMA")
ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=0.2)
ax.legend()
```

**How it works**

- **SARIMA** combines autoregression on past values, differencing and moving-average error terms, plus a seasonal version of each. `order=(1, 1, 1)` and `seasonal_order=(1, 1, 0, 12)` set those parts.
- `summary().tables[1]` shows the fitted coefficients, and `get_forecast` returns forecasts **with** prediction intervals via `conf_int`.
- **AIC** compares models on the same data: lower is better, and it penalises needless complexity.
- `plot_diagnostics` checks the residuals, which should look like random noise. The final plot draws the actual series, the forecast and its 95% interval band.

Compare candidate orders by AIC (lower is better) on the training data, then confirm on the test period. `pmdarima.auto_arima` or `statsforecast.AutoARIMA` automate the search.

---

## Machine Learning Forecasts

Turn the series into a supervised table of lags and calendar features.

```python
from sklearn.ensemble import HistGradientBoostingRegressor

def make_features(s):
    df = pd.DataFrame({"y": s})
    for lag in (1, 2, 7, 14, 28):
        df[f"lag_{lag}"] = s.shift(lag)
    df["roll_mean_7"] = s.shift(1).rolling(7).mean()        # shift first: no peeking at today
    df["roll_std_28"] = s.shift(1).rolling(28).std()
    df["dow"] = s.index.day_of_week
    df["month"] = s.index.month
    df["doy_sin"] = np.sin(2 * np.pi * s.index.day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * s.index.day_of_year / 365.25)
    return df.dropna()

data = make_features(ts)
cutoff = "2024-10-01"
tr, te = data[data.index < cutoff], data[data.index >= cutoff]
X_cols = [c for c in data.columns if c != "y"]

gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
gbm.fit(tr[X_cols], tr["y"])
one_step = gbm.predict(te[X_cols])
print(f"GBM one-step-ahead MAE={mae(te['y'], one_step):.1f}")
```

**How it works**

- Machine learning models need a table, so `make_features` turns the series into one: lags at 1, 2, 7, 14 and 28 days, rolling statistics, weekday, month and smooth day-of-year terms.
- Rolling features use `shift(1)` first so they only include the past.
- The split is by date (`cutoff`), and the model is gradient boosting.
- The score shown is **one-step-ahead**: each prediction uses the real value from the day before, which is easier than forecasting weeks ahead.

This is a **one-step-ahead** score: each prediction uses yesterday's real value. For a true multi-day forecast, predict one day, append it, rebuild the lags, repeat (recursive), or train one model per horizon (direct).

```python
# Recursive 30-day forecast
history = ts[ts.index < cutoff].copy()
for day in pd.date_range(cutoff, periods=30, freq="D"):
    extended = pd.concat([history, pd.Series([np.nan], index=[day])])
    row = make_features(extended.ffill()).iloc[[-1]][X_cols]
    history.loc[day] = gbm.predict(row)[0]
recursive_fc = history[cutoff:]
print(f"GBM recursive 30-day MAE={mae(ts[cutoff:].iloc[:30], recursive_fc):.1f}")
```

**How it works**

- A **recursive** forecast predicts one day, appends that prediction as if it were real, rebuilds the features and predicts the next day, repeating 30 times.
- `extended` adds an empty row for the day being predicted; `ffill` fills it so the feature function can run, and only the lag features (which use past values) matter.
- Errors compound as predictions feed into later lags, so the 30-day MAE is the honest number to report for a month-ahead forecast.

Tree models can't extrapolate a trend beyond the training range. Model the differences (`y - lag_1`) or detrend first when there is a strong trend.

---

## Prophet

<!-- norun -->
```python
from prophet import Prophet   # pip install prophet

pdf = ts.reset_index().rename(columns={"index": "ds", "sales": "y"})
m = Prophet(yearly_seasonality=True, weekly_seasonality=True)
m.add_country_holidays(country_name="IN")
m.fit(pdf)
future = m.make_future_dataframe(periods=90)
forecast = m.predict(future)          # yhat, yhat_lower, yhat_upper
m.plot(forecast); m.plot_components(forecast)
```

**How it works**

- **Prophet** expects a DataFrame with a `ds` (date) column and a `y` (value) column.
- It models trend, yearly and weekly seasonality and holidays (`add_country_holidays` adds India's here), and produces forecasts with uncertainty bands (`yhat_lower`, `yhat_upper`).
- `plot_components` shows each part separately, which makes it popular with business teams.

---

## Which Method?

| Situation | Start with |
|-----------|-----------|
| One series, clear trend and seasonality | ETS / Holt-Winters, SARIMA |
| Need prediction intervals and interpretability | SARIMA, ETS |
| Multiple seasonalities, holidays, business users | Prophet |
| Many related series, extra features (price, promos, weather) | Gradient boosting on lag features |
| Very long, complex patterns, lots of data | Deep learning (N-BEATS, TFT) or pretrained forecasting models |

---

## Common Mistakes

- **Random train/test splits or shuffled K-fold.** Future rows leak into training. Use time-ordered splits.
- Rolling or lag features without `shift(1)`, so the feature includes the value being predicted.
- Reporting one-step-ahead accuracy as if it were a 30-day forecast.
- Skipping the naive and seasonal-naive baselines.
- MAPE on series with zeros or values near zero. Use MAE, WMAPE or MASE.
- Fitting scalers or imputers on the whole series before splitting.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates two years of daily orders with a trend, a weekly pattern and some missing days.

```python
import numpy as np
import pandas as pd

ex_rng = np.random.default_rng(14)
days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
weekly = np.tile([0, -5, -8, -6, 2, 25, 30], len(days) // 7 + 1)[:len(days)]      # Sunday is the first day
orders_ts = pd.Series(120 + 0.05 * np.arange(len(days)) + weekly + ex_rng.normal(0, 6, len(days)),
                      index=days, name="orders").round()
orders_gappy = orders_ts.drop(ex_rng.choice(days[1:-60], 25, replace=False))      # 25 days missing from the log
```

**How it works**

- `orders_ts` is the full series. Fridays and Saturdays are busiest, and there's a slow upward trend.
- `orders_gappy` is the same series with 25 days missing, as if the export skipped them. The first day and the last 60 days are complete.

### 1. Restore the missing days

Create `ts_full` from `orders_gappy`: one row for every day from the first to the last date, with the missing days filled by time-based interpolation.

<details>
<summary>Solution</summary>

```python
ts_full = orders_gappy.asfreq("D").interpolate(method="time")
len(orders_gappy), len(ts_full), ts_full.isna().sum()
```

**How it works**

- `asfreq("D")` reindexes to a complete daily calendar and inserts `NaN` for the days that were missing. Many time series tools assume evenly spaced rows, so this step comes first.
- `interpolate(method="time")` fills each gap along a straight line between its neighbours, weighted by the time between them.
- Interpolation suits short gaps in a smooth series. For a long gap, or a day the shop was closed, a real zero or a seasonal fill is more honest.

</details>

```python
# Check your answer
assert len(ts_full) == len(orders_ts) and ts_full.index.equals(orders_ts.index), "One row per calendar day"
assert ts_full.isna().sum() == 0
assert (ts_full.drop(orders_gappy.index) - orders_ts.drop(orders_gappy.index)).abs().mean() < 25, "Filled values should be close to the truth"
print("✓ Correct")
```

### 2. Split by time and score a seasonal naive forecast

Use the last 28 days of `orders_ts` as `test_ts` and everything before as `train_ts`. Forecast each test day with the value from 7 days earlier (taken from the actual series), store it as `naive_pred`, and its mean absolute error as `mae_naive`.

<details>
<summary>Solution</summary>

```python
train_ts, test_ts = orders_ts.iloc[:-28], orders_ts.iloc[-28:]
naive_pred = orders_ts.shift(7).loc[test_ts.index]
mae_naive = (test_ts - naive_pred).abs().mean()
round(mae_naive, 2)
```

**How it works**

- Time series are split by date, never at random. A random split would train on days after the ones you test on.
- "Same day last week" is the baseline for anything with a weekly pattern. If your model can't beat it, the model isn't adding anything.
- `shift(7)` lines each day up with the value 7 days before, so this is a one-week-ahead forecast. Compare against models that forecast the same distance ahead.

</details>

```python
# Check your answer
assert len(test_ts) == 28 and test_ts.index[0] == pd.Timestamp("2024-12-04")
assert np.isclose(naive_pred.iloc[0], orders_ts.loc["2024-11-27"]) and 4 < mae_naive < 15
print("✓ Correct")
```

### 3. Beat the baseline with Holt-Winters

Fit `ExponentialSmoothing` on `train_ts` with an additive trend and an additive weekly season (`seasonal_periods=7`), forecast the 28 test days as `ets_pred`, and store its MAE as `mae_ets`.

<details>
<summary>Solution</summary>

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ets = ExponentialSmoothing(train_ts, trend="add", seasonal="add", seasonal_periods=7).fit()
ets_pred = ets.forecast(28)
mae_ets = (test_ts - ets_pred).abs().mean()
round(mae_ets, 2), round(mae_naive, 2)
```

**How it works**

- Holt-Winters keeps three running estimates (level, trend and one value per weekday) and updates them as each day arrives, giving more weight to recent days.
- Averaging over many weeks gives a cleaner weekly pattern than copying a single past week, so the errors shrink.
- Use `seasonal="mul"` when the weekly swing grows in proportion to the level, for example when Saturdays are always about 20% above average.

</details>

```python
# Check your answer
assert len(ets_pred) == 28 and ets_pred.index.equals(test_ts.index)
assert mae_ets < mae_naive, f"Holt-Winters ({mae_ets:.2f}) should beat the seasonal naive baseline ({mae_naive:.2f})"
print("✓ Correct")
```

### 4. Lag features without leaking the future

Build `lag_df` from `orders_ts` with columns `y` (the value), `lag_1`, `lag_7`, `roll_mean_7` (the mean of the previous 7 days, not including today) and `day_of_week`. Drop rows with missing values.

<details>
<summary>Solution</summary>

```python
lag_df = pd.DataFrame({
    "y": orders_ts,
    "lag_1": orders_ts.shift(1),
    "lag_7": orders_ts.shift(7),
    "roll_mean_7": orders_ts.shift(1).rolling(7).mean(),
    "day_of_week": orders_ts.index.day_of_week,
}).dropna()
lag_df.head(3)
```

**How it works**

- Each feature only uses data from before the day being predicted. `shift(1)` before `rolling(7)` excludes today. Without it, the rolling mean contains the target and the model looks brilliant in testing, then fails in production.
- `lag_7` and `day_of_week` give a tree model the weekly pattern that Holt-Winters models directly.
- `dropna()` removes the first week, where the lags don't exist yet.

</details>

```python
# Check your answer
day = lag_df.index[10]
assert np.isclose(lag_df.loc[day, "roll_mean_7"], orders_ts.loc[day - pd.Timedelta(days=7): day - pd.Timedelta(days=1)].mean()), \
    "The rolling mean must cover the 7 days before, not including the day itself"
assert lag_df.isna().sum().sum() == 0 and len(lag_df) == len(orders_ts) - 7
print("✓ Correct")
```

### 5. Walk-forward validation

Use `TimeSeriesSplit(n_splits=5, test_size=28)` on `lag_df`. Store a list `folds` of `(train_end, test_start, test_end)` dates for each split, and check that training always ends before testing starts.

<details>
<summary>Solution</summary>

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5, test_size=28)
folds = [(lag_df.index[tr[-1]], lag_df.index[te[0]], lag_df.index[te[-1]]) for tr, te in tscv.split(lag_df)]
pd.DataFrame(folds, columns=["train_end", "test_start", "test_end"])
```

**How it works**

- Each split trains on everything up to a date and tests on the 28 days after it, then moves forward. That's how the model will be used: trained on the past, asked about the future.
- The training window grows with each fold, so the folds tell you whether more history helps.
- Averaging the error over five folds gives a steadier estimate than one test period, which might include a holiday or an unusual month.

</details>

```python
# Check your answer
assert len(folds) == 5
assert all(tr_end < te_start for tr_end, te_start, _ in folds), "Training must end before testing starts"
assert folds[-1][2] == lag_df.index[-1], "The last fold should end on the last day"
print("✓ Correct")
```
