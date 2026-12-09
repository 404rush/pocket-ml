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

---

## Baselines First

```python
naive = pd.Series(train.iloc[-1], index=test.index)                 # last value
seasonal_naive = pd.Series(train.iloc[-12:].to_numpy(), index=test.index)   # same month last year
mean_fc = pd.Series(train.mean(), index=test.index)
drift = train.iloc[-1] + (train.iloc[-1] - train.iloc[0]) / (len(train) - 1) * np.arange(1, horizon + 1)
```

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

---

## Exponential Smoothing (ETS / Holt-Winters)

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
hw_fc = hw.forecast(horizon)
print(f"Holt-Winters MAE={mae(test, hw_fc):.1f}")
```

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
