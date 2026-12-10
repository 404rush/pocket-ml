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

**How it works**

- `sns.set_theme` applies seaborn's cleaner style to every plot, and the `colorblind` palette stays readable for people with colour vision deficiency.
- `plt.rcParams["figure.figsize"]` sets the default figure size in inches.
- The sample DataFrame has categories (`group`, `gender`), numbers (`age`, `income`, `spend`) and a binary `target`, enough to demonstrate every chart type. `spend` depends on `income`, so scatter plots show a real relationship.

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

**How it works**

- `plt.subplots()` returns a **figure** (the whole canvas) and an **axes** (one plot area). Calling methods on `ax` keeps it clear which plot you're drawing on.
- Each `ax.plot` adds a line; `label` feeds the legend.
- `ax.set(...)` sets the title, axis labels and limits in one call.
- `fig.tight_layout()` stops labels from overlapping, and `savefig(..., dpi=150, bbox_inches="tight")` saves a sharp image without extra white space.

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

**How it works**

- Line styles are set by keyword: `color`, `linewidth`, `linestyle="--"` for dashes, `marker="o"` for dots at each point.
- `fill_between` shades a band, useful for showing uncertainty or a confidence interval.
- `axhline` draws a horizontal reference line across the plot.
- Seaborn's `lineplot` takes a **long** DataFrame (one row per point) and draws one line per `hue` value. Here it plots training and validation loss per epoch, the standard learning-curve picture.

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

**How it works**

- `c=df["age"]` colours each point by a third variable, and `cmap="viridis"` chooses the colour scale. `alpha=0.7` makes points slightly transparent so overlaps show.
- `fig.colorbar(sc, ax=ax)` needs the object returned by `scatter` to know which colours to explain.
- `sns.scatterplot` maps categories to colour (`hue`) and marker shape (`style`) automatically, with a legend.
- `regplot` adds a fitted regression line with a confidence band; `lmplot` draws one per group in its own figure.
- With thousands of points, `hexbin` counts points per hexagon so dense areas stay readable.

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

**How it works**

- `value_counts` counts rows per group, and `ax.bar` draws them. `bar_label` writes the value on top of each bar.
- `barh` draws horizontal bars, better when labels are long.
- `sns.barplot` **aggregates** for you: each bar is the mean, and the error bar shows the spread (`errorbar="sd"` for standard deviation).
- `countplot` counts rows per category, and `order` sorts the bars.
- The last line shows the seaborn 0.13 rule: to colour bars with a palette, set `hue` to the same column as `x` and turn off the redundant legend.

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

**How it works**

- `ax.hist` splits values into `bins` and counts each; `density=True` scales the bars so the total area is 1.
- `sns.histplot` with `kde=True` overlays a smooth density curve.
- `stat="density", common_norm=False` lets you compare groups of different sizes fairly, and `element="step"` draws outlines so groups don't hide each other.
- `log_scale=True` spreads out skewed data like income.
- `kdeplot` draws only the smooth curve, and `ecdfplot` shows the share of values below each point, with no bins to choose.
- `displot` with `col="group"` draws one panel per group.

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

**How it works**

- A **box plot** shows the median (middle line), the middle 50% of values (the box), the typical range (whiskers) and outliers (dots).
- Drawing a box with `showfliers=False` and adding a `stripplot` on top shows every raw point as well, which reveals how much data is behind each box. `jitter` spreads points sideways so they don't overlap.
- A **violin plot** shows the full shape of the distribution; `inner="quart"` marks the quartiles and `split=True` puts two groups back to back.
- `swarmplot` places every point without overlap, but it's slow, so we use a sample.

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

**How it works**

- `df.corr(numeric_only=True)` computes the correlation between every pair of numeric columns, skipping text.
- `np.triu(...)` builds a mask for the upper triangle, which repeats the lower one, so hiding it halves the clutter.
- `annot=True` writes the values in each cell, `fmt=".2f"` rounds them, and `center=0` with `vmin=-1, vmax=1` makes the colour scale symmetric so red and blue mean positive and negative.
- Any `pivot_table` can be shown as a heatmap, here average spend by group and gender.

---

## Pair Plots & Joint Plots

```python
sns.pairplot(df[["age", "income", "spend", "group"]], hue="group", diag_kind="kde",
             plot_kws={"alpha": 0.5}, corner=True)

sns.jointplot(data=df, x="income", y="spend", kind="reg")   # scatter + marginals
```

**How it works**

- `pairplot` draws a scatter plot for every pair of columns and a distribution on the diagonal, coloured by `hue`. `corner=True` skips the mirrored half. It's a quick first look at a small dataset.
- `jointplot` shows one relationship in detail, with each variable's distribution along the edges; `kind="reg"` adds a regression line.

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

**How it works**

- `plt.subplots(2, 2)` creates a grid of four axes. `axes.flat` lets you loop over them in order, and `zip` pairs each axes with a column to plot.
- Passing `ax=ax` tells seaborn which panel to draw on.
- `axis("off")` hides the unused fourth panel, and `suptitle` adds a title above the whole figure.
- `subplot_mosaic` builds uneven layouts from a picture of names: `"main"` spans two columns and two rows.
- Figure-level functions like `relplot` and `catplot` create their own grid of panels with `col=` and `row=`. The table shows which axes-level function each one wraps.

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

**How it works**

- `annotate` places text and an arrow pointing at a specific data point.
- `transform=ax.transAxes` positions text by fraction of the plot area (0 to 1) instead of data values, so it stays in the corner whatever the data.
- `axvspan` shades a vertical region, such as a test period.
- `set_yscale("log")` shows values that grow by multiples (like exponential growth) as straight lines.
- `twinx()` adds a second y-axis on the right for a variable with different units. Use it sparingly, because two scales can mislead.
- `PercentFormatter(1.0)` labels 0.5 as 50%, and `labelrotation=45` tilts long tick labels.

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

**How it works**

- scikit-learn's `Display` classes draw standard model plots in one line, straight from a fitted model (`from_estimator`) or from predictions.
- `ConfusionMatrixDisplay`, `RocCurveDisplay` and `PrecisionRecallDisplay` show how well a classifier separates the classes.
- `LearningCurveDisplay` plots scores as the training set grows: if validation keeps rising, more data would help.
- `ValidationCurveDisplay` plots scores across values of one setting (`max_depth`), showing where the model starts to overfit.
- `PartialDependenceDisplay` shows how predictions change as one feature changes, averaged over the data.
- `DecisionBoundaryDisplay` colours the regions a 2-feature model assigns to each class, and the scatter on top shows real points.
- The last lines plot tree feature importances as a sorted horizontal bar chart.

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

**How it works**

- `set_theme(style=...)` changes the background and grid, and `set_context` scales all text for a paper, notebook, talk or poster.
- `despine` removes the top and right borders for a cleaner look.
- Palettes come in three kinds: **qualitative** for categories (`colorblind`), **sequential** for ordered values (`viridis`) and **diverging** for values around a midpoint (`vlag`).
- `plt.style.context` applies a style only inside the `with` block.
- SVG and PDF are vector formats that stay sharp at any size, ideal for reports; PNG at `dpi=300` suits slides. `plt.close(fig)` frees memory when you make many figures in a loop.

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

**How it works**

- `quick_eda` makes a two-column grid with one row per numeric column: a histogram (shape of the data) and a box plot (outliers).
- `select_dtypes("number")` picks numeric columns automatically.
- `squeeze=False` keeps `axes` two-dimensional even when there's only one row, so `axes[i, 0]` always works.
- Wrapping repeated plotting code in a function saves time on every new dataset.

---

## Common Mistakes

- `plt.colorbar()` with no argument fails after `ax.scatter`. Keep the return value: `fig.colorbar(sc, ax=ax)`.
- Seaborn 0.13 warns when you pass `palette=` without `hue=`. Set `hue` to the same column and `legend=False`.
- `df.corr()` fails on text columns. Use `df.corr(numeric_only=True)`.
- `plt.subplots(n, 2)` returns a 1D array when `n == 1`. Pass `squeeze=False` to always get 2D.
- Rainbow colormaps (`jet`) distort data. Use `viridis` for sequential data and a diverging map centred at 0 for correlations.
- Opening figures in a loop without `plt.close()` leaks memory.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise. The checks inspect the figure objects (titles, labels, bars, legend), so they print ✓ when your chart has the required parts. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ex_rng = np.random.default_rng(3)
monthly_rev = pd.Series([120, 135, 128, 160, 172, 190, 185, 210, 205, 230, 260, 300],
                        index=pd.period_range("2024-01", periods=12, freq="M").astype(str), name="revenue")
by_region = pd.Series({"North": 340, "South": 515, "East": 210, "West": 460})
ex_pts = pd.DataFrame({"x1": ex_rng.normal(0, 1, 200), "x2": ex_rng.normal(0, 1, 200)})
ex_pts["label"] = np.where(ex_pts["x1"] + ex_pts["x2"] + ex_rng.normal(0, 0.5, 200) > 0, "churned", "stayed")
ex_cm = np.array([[50, 10], [5, 35]])
```

**How it works**

- `monthly_rev` is a year of revenue with month labels like `"2024-01"`, for the line chart.
- `by_region` is a small category total for the bar chart, `ex_pts` is two features plus a class label for the scatter plot, and `ex_cm` is a 2 × 2 confusion matrix.

### 1. A labelled line chart

Plot `monthly_rev` as a line with markers. Give it a title, an x-axis label and a y-axis label, and rotate the month labels so they don't overlap. Keep the figure and axes as `fig1, ax1`.

<details>
<summary>Solution</summary>

```python
fig1, ax1 = plt.subplots(figsize=(9, 4))
ax1.plot(monthly_rev.index, monthly_rev.values, marker="o")
ax1.set(title="Monthly revenue, 2024", xlabel="Month", ylabel="Revenue (thousands)")
ax1.tick_params(axis="x", labelrotation=45)
fig1.tight_layout()
plt.show()
```

**How it works**

- `plt.subplots` returns the figure (the whole image) and the axes (the plot area). Calling methods on `ax1` keeps every setting attached to this chart.
- `ax.set(...)` sets several properties at once. A chart without a title and units makes the reader guess.
- `tight_layout()` shrinks the plot area so rotated labels aren't cut off.

</details>

```python
# Check your answer
assert len(ax1.get_lines()) == 1, "Draw one line"
assert ax1.get_title() and ax1.get_xlabel() and ax1.get_ylabel(), "Add a title and both axis labels"
assert ax1.get_lines()[0].get_marker() not in (None, "None", ""), "Add markers to the line"
print("✓ Correct")
```

### 2. Sorted bars with value labels

Draw a horizontal bar chart of `by_region`, sorted so the largest bar is at the top, with each bar's value written at its end. Keep `fig2, ax2`.

<details>
<summary>Solution</summary>

```python
ordered = by_region.sort_values()                    # smallest first, so the largest ends up on top
fig2, ax2 = plt.subplots(figsize=(6, 3.5))
bars = ax2.barh(ordered.index, ordered.values, color="tab:blue")
ax2.bar_label(bars, padding=3)
ax2.set(title="Sales by region", xlabel="Sales")
ax2.spines[["top", "right"]].set_visible(False)
plt.show()
```

**How it works**

- `barh` draws bars from the bottom up, so sorting ascending puts the biggest value at the top, where people start reading.
- `bar_label` writes each bar's value next to it. With the exact numbers on the bars, the reader doesn't have to estimate from the axis.
- Horizontal bars leave room for long category names, which vertical bars would have to squash or rotate.

</details>

```python
# Check your answer
widths = [p.get_width() for p in ax2.patches]
assert len(widths) == 4, "One bar per region"
assert widths == sorted(widths), "Sort so the largest bar is at the top"
assert len([t for t in ax2.texts if t.get_text()]) == 4, "Each bar needs a value label"
print("✓ Correct")
```

### 3. Scatter plot coloured by class

Plot `x2` against `x1` from `ex_pts`, one colour per `label`, with a legend. Keep `fig3, ax3`.

<details>
<summary>Solution</summary>

```python
fig3, ax3 = plt.subplots(figsize=(5.5, 5))
sns.scatterplot(data=ex_pts, x="x1", y="x2", hue="label", alpha=0.7, ax=ax3)
ax3.set(title="Customers by two features")
plt.show()
```

**How it works**

- `hue="label"` gives each class its own colour and builds the legend for you.
- `alpha=0.7` makes points slightly see-through so overlapping areas look darker instead of hiding each other.
- Passing `ax=ax3` tells seaborn to draw on your axes, so you can combine it with other plots in one figure.

</details>

```python
# Check your answer
leg = ax3.get_legend()
assert leg is not None, "Add a legend"
assert sorted(t.get_text() for t in leg.get_texts() if t.get_text() in {"churned", "stayed"}) == ["churned", "stayed"], \
    "The legend should show both classes"
print("✓ Correct")
```

### 4. Four histograms in one figure

Make a 2 × 2 grid of histograms: `x1`, `x2`, `x1 + x2` and `x1 * x2` from `ex_pts`, each with its own title. Keep the figure as `fig4`.

<details>
<summary>Solution</summary>

```python
columns = {
    "x1": ex_pts["x1"],
    "x2": ex_pts["x2"],
    "x1 + x2": ex_pts["x1"] + ex_pts["x2"],
    "x1 * x2": ex_pts["x1"] * ex_pts["x2"],
}
fig4, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
for ax, (name, values) in zip(axes.ravel(), columns.items()):
    ax.hist(values, bins=25, edgecolor="white")
    ax.set_title(name)
fig4.tight_layout()
plt.show()
```

**How it works**

- `plt.subplots(2, 2)` returns a 2 × 2 array of axes. `.ravel()` flattens it so one loop can fill every panel.
- `sharey=True` gives all panels the same y-axis, which makes the heights comparable across panels.
- A grid like this is the quickest way to look at many columns during EDA.

</details>

```python
# Check your answer
assert len(fig4.axes) == 4, "Make a 2 × 2 grid"
assert all(ax.patches for ax in fig4.axes), "Each panel needs a histogram"
assert len({ax.get_title() for ax in fig4.axes}) == 4, "Give each panel its own title"
print("✓ Correct")
```

### 5. An annotated confusion matrix

Draw `ex_cm` as a heatmap with the count written in each cell, the predicted class on the x-axis and the true class on the y-axis, both labelled `"stayed"` and `"churned"`. Keep `fig5, ax5`.

<details>
<summary>Solution</summary>

```python
fig5, ax5 = plt.subplots(figsize=(4.5, 4))
sns.heatmap(ex_cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["stayed", "churned"], yticklabels=["stayed", "churned"], ax=ax5)
ax5.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
plt.show()
```

**How it works**

- `annot=True` writes the number in each cell, and `fmt="d"` formats it as a whole number instead of `5e+01`.
- Rows are the true class and columns the prediction, the same layout as scikit-learn's `confusion_matrix`. Labelling both axes stops the classic mix-up between false positives and false negatives.
- `cbar=False` drops the colour bar, since the numbers are already in the cells.

</details>

```python
# Check your answer
cell_text = sorted(t.get_text() for t in ax5.texts)
assert cell_text == sorted(["50", "10", "5", "35"]), f"Write each count in its cell, got {cell_text}"
assert ax5.get_xlabel() and ax5.get_ylabel(), "Label both axes"
print("✓ Correct")
```
