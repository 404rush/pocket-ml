# Matplotlib & Seaborn Cheat Sheet

> The plots you need for EDA, model diagnostics and reports. Written for Matplotlib 3.9+ and Seaborn 0.13+.

---

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
plt.rcParams["figure.figsize"] = (8, 5)

rng = np.random.default_rng(0)
n = 300
df = pd.DataFrame({
    "group":  rng.choice(["A", "B", "C"], n),
    "gender": rng.choice(["F", "M"], n),
    "age":    rng.normal(35, 10, n).round(),
    "income": rng.lognormal(10.5, 0.4, n),
})
df["spend"] = 0.05 * df["income"] + rng.normal(0, 300, n)
df["target"] = (df["spend"] > df["spend"].median()).astype(int)

x = np.linspace(0, 10, 50)
y, y2 = np.sin(x), np.cos(x)
```

---

## Two Ways to Use Matplotlib

Use the object-oriented style (`fig, ax`). The `plt.` state machine gets confusing once you have subplots.

```python
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, y, label="sin")
ax.plot(x, y2, label="cos")
ax.set(title="My Plot", xlabel="x", ylabel="value", xlim=(0, 10), ylim=(-1.2, 1.2))
ax.legend(loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("plot.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

## Which Chart?

| Question | Chart | Seaborn |
|----------|-------|---------|
| How is one number distributed? | Histogram, KDE, box | `histplot`, `kdeplot`, `boxplot` |
| How do groups compare? | Box, violin, bar with error bars | `boxplot`, `violinplot`, `barplot` |
| How often does each category appear? | Count bar | `countplot` |
| How do two numbers relate? | Scatter (+ trend line) | `scatterplot`, `regplot` |
| How does something change over time? | Line | `lineplot` |
| Which features are correlated? | Heatmap | `heatmap` |
| Everything vs everything | Pair plot | `pairplot` |

---

## Line Plots

```python
fig, ax = plt.subplots()
ax.plot(x, y, color="tab:blue", linewidth=2, linestyle="--", marker="o", markersize=3, label="train")
ax.plot(x, y2, color="tab:orange", label="test")
ax.fill_between(x, y - 0.2, y + 0.2, alpha=0.2)     # uncertainty band
ax.axhline(0, color="gray", linewidth=1)            # reference line
ax.legend()

# Seaborn: long-format data, one line per hue level, mean ± 95% CI by default
history = pd.DataFrame({
    "epoch": np.tile(np.arange(1, 21), 2),
    "loss":  np.r_[1 / np.arange(1, 21), 1.2 / np.arange(1, 21) + 0.05],
    "split": ["train"] * 20 + ["val"] * 20,
})
sns.lineplot(data=history, x="epoch", y="loss", hue="split", marker="o")
```

---

## Scatter Plots

```python
fig, ax = plt.subplots()
sc = ax.scatter(df["income"], df["spend"], c=df["age"], s=15, alpha=0.7, cmap="viridis")
fig.colorbar(sc, ax=ax, label="age")        # colorbar needs the scatter's return value

sns.scatterplot(data=df, x="income", y="spend", hue="group", style="gender", alpha=0.7)

sns.regplot(data=df, x="income", y="spend", scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})

sns.lmplot(data=df, x="income", y="spend", hue="group")     # regression per group, own figure

# Many overlapping points: use hexbin or a 2D histogram
fig, ax = plt.subplots()
ax.hexbin(df["income"], df["spend"], gridsize=25, cmap="Blues")
```

---

## Bar Charts

```python
counts = df["group"].value_counts()
fig, ax = plt.subplots()
bars = ax.bar(counts.index, counts.values, color="tab:blue")
ax.bar_label(bars)                           # value labels on bars
ax.barh(counts.index, counts.values)         # horizontal (better for long labels)

# Seaborn: aggregates for you (mean ± 95% CI by default)
sns.barplot(data=df, x="group", y="spend", errorbar="sd")
sns.barplot(data=df, x="group", y="spend", hue="gender")          # grouped
sns.countplot(data=df, x="group", order=counts.index)              # counts, sorted

# Palette without a grouping column: set hue to the x column and drop the legend
sns.barplot(data=df, x="group", y="spend", hue="group", palette="Set2", legend=False)
```

---

## Distributions

```python
fig, ax = plt.subplots()
ax.hist(df["age"], bins=30, edgecolor="white", density=True, alpha=0.7)

sns.histplot(data=df, x="income", bins=30, kde=True)
sns.histplot(data=df, x="income", hue="gender", stat="density", common_norm=False, element="step")
sns.histplot(data=df, x="income", log_scale=True)        # skewed data
sns.kdeplot(data=df, x="spend", hue="group", fill=True, alpha=0.3)
sns.ecdfplot(data=df, x="spend", hue="group")             # no bins to choose
sns.displot(data=df, x="spend", col="group", kind="hist", bins=20, height=3)   # one panel per group
```

---

## Box, Violin & Strip Plots

```python
sns.boxplot(data=df, x="group", y="spend", hue="group", palette="Set2", legend=False)

# Box + raw points
ax = sns.boxplot(data=df, x="group", y="spend", color="white", showfliers=False)
sns.stripplot(data=df, x="group", y="spend", color="black", alpha=0.3, jitter=True, ax=ax)

sns.violinplot(data=df, x="group", y="spend", inner="quart")
sns.violinplot(data=df, x="group", y="spend", hue="gender", split=True)
sns.swarmplot(data=df.sample(100, random_state=0), x="group", y="spend", size=3)   # small data only
```

---

## Heatmaps

```python
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))       # hide the duplicate upper triangle
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5)
plt.title("Feature correlations")

# Pivot table as a heatmap
table = df.pivot_table(index="group", columns="gender", values="spend", aggfunc="mean")
sns.heatmap(table, annot=True, fmt=".0f", cmap="Blues")
```

---

## Pair Plots & Joint Plots

```python
sns.pairplot(df[["age", "income", "spend", "group"]], hue="group", diag_kind="kde",
             plot_kws={"alpha": 0.5}, corner=True)

sns.jointplot(data=df, x="income", y="spend", kind="reg")   # scatter + marginals
```

---

## Subplots

```python
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=False)

for ax, col in zip(axes.flat, ["age", "income", "spend"]):
    sns.histplot(df[col], kde=True, ax=ax)
    ax.set_title(col)
axes.flat[-1].axis("off")                    # hide the unused panel

fig.suptitle("Numeric features", fontsize=14)
fig.tight_layout()

# Uneven layouts
fig = plt.figure(layout="constrained", figsize=(10, 5))
grid = fig.subplot_mosaic([["main", "main", "side"],
                           ["main", "main", "bottom"]])
grid["main"].plot(x, y)

# Figure-level seaborn plots facet on their own
sns.relplot(data=df, x="income", y="spend", col="group", hue="gender", height=3)
sns.catplot(data=df, x="gender", y="spend", col="group", kind="box", height=3)
```

| Axes-level (pass `ax=`) | Figure-level (makes its own figure, has `col=`, `row=`) |
|-------------------------|----------------------------------------------------------|
| `scatterplot`, `lineplot` | `relplot` |
| `histplot`, `kdeplot`, `ecdfplot` | `displot` |
| `boxplot`, `violinplot`, `barplot`, `countplot` | `catplot` |
| `regplot` | `lmplot` |

---

## Annotations, Scales & Twin Axes

```python
fig, ax = plt.subplots()
ax.plot(x, y)
ax.annotate("peak", xy=(np.pi / 2, 1), xytext=(3, 1.1), arrowprops={"arrowstyle": "->"})
ax.text(0.02, 0.95, "n = 50", transform=ax.transAxes, va="top")   # position in axes fraction
ax.axvspan(4, 6, color="gray", alpha=0.15)                         # shaded region

fig, ax = plt.subplots()
ax.plot(x, np.exp(x))
ax.set_yscale("log")

fig, ax1 = plt.subplots()
ax1.plot(x, y, color="tab:blue")
ax2 = ax1.twinx()                                                  # second y-axis
ax2.plot(x, np.exp(x), color="tab:red")

import matplotlib.ticker as mtick
fig, ax = plt.subplots()
ax.plot(x, x / 10)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))         # 0.5 -> 50%
ax.tick_params(axis="x", labelrotation=45)
```

---

## ML Diagnostic Plots

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, LearningCurveDisplay, ValidationCurveDisplay
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
from sklearn.inspection import PartialDependenceDisplay, DecisionBoundaryDisplay

Xc, yc = make_classification(n_samples=500, n_features=6, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(Xc, yc, random_state=0)
model = RandomForestClassifier(random_state=0).fit(X_train, y_train)

ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap="Blues")
RocCurveDisplay.from_estimator(model, X_test, y_test)
PrecisionRecallDisplay.from_estimator(model, X_test, y_test)
LearningCurveDisplay.from_estimator(model, Xc, yc, cv=5, train_sizes=np.linspace(0.1, 1, 5))
ValidationCurveDisplay.from_estimator(model, Xc, yc, param_name="max_depth", param_range=[2, 4, 8, 16], cv=5)
PartialDependenceDisplay.from_estimator(model, X_test, features=[0, 1])

lr2d = LogisticRegression().fit(X_train[:, :2], y_train)
disp = DecisionBoundaryDisplay.from_estimator(lr2d, X_test[:, :2], response_method="predict", alpha=0.4)
disp.ax_.scatter(X_test[:, 0], X_test[:, 1], c=y_test, edgecolor="k", s=15)

# Feature importance bar chart
imp = pd.Series(model.feature_importances_, index=[f"f{i}" for i in range(6)])
imp.sort_values().plot(kind="barh", title="Feature importance")
```

---

## Styles, Palettes & Saving

```python
sns.set_theme(style="ticks")             # "darkgrid", "whitegrid", "dark", "white", "ticks"
sns.set_context("talk")                  # "paper", "notebook", "talk", "poster": scales fonts
sns.set_context("notebook")
sns.despine()                            # remove top and right spines

sns.color_palette("colorblind")          # qualitative, safe for color blindness
sns.color_palette("viridis", 5)          # sequential
sns.color_palette("vlag", as_cmap=True)  # diverging, for values around 0

plt.style.available                      # list Matplotlib styles
with plt.style.context("ggplot"):        # temporary style
    plt.plot(x, y)

fig, ax = plt.subplots()
ax.plot(x, y)
fig.savefig("figure.svg")                # vector, for reports
fig.savefig("figure.pdf")
fig.savefig("figure.png", dpi=300, transparent=True)
plt.close(fig)                           # free memory inside loops
```

---

## Quick EDA Function

```python
def quick_eda(df):
    num_cols = df.select_dtypes("number").columns
    fig, axes = plt.subplots(len(num_cols), 2, figsize=(10, 3 * len(num_cols)), squeeze=False)
    for i, col in enumerate(num_cols):
        sns.histplot(df[col], kde=True, ax=axes[i, 0])
        axes[i, 0].set_title(f"{col}: distribution")
        sns.boxplot(x=df[col], ax=axes[i, 1])
        axes[i, 1].set_title(f"{col}: outliers")
    fig.tight_layout()
    plt.show()

quick_eda(df[["age", "income"]])
```

---

## Common Mistakes

- `plt.colorbar()` with no argument fails after `ax.scatter`. Keep the return value: `fig.colorbar(sc, ax=ax)`.
- Seaborn 0.13 warns when you pass `palette=` without `hue=`. Set `hue` to the same column and `legend=False`.
- `df.corr()` fails on text columns. Use `df.corr(numeric_only=True)`.
- `plt.subplots(n, 2)` returns a 1D array when `n == 1`. Pass `squeeze=False` to always get 2D.
- Rainbow colormaps (`jet`) distort data. Use `viridis` for sequential data and a diverging map centred at 0 for correlations.
- Opening figures in a loop without `plt.close()` leaks memory.
