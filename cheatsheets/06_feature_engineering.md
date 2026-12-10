# Feature Engineering Cheat Sheet

> Create, transform and select the inputs your model learns from. Good features often beat a fancier model.

---

## Setup

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 800
df = pd.DataFrame({
    "user_id": rng.integers(1, 120, n),
    "date":    pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365 * 24, n), unit="h"),
    "amount":  rng.gamma(2.0, 40.0, n).round(2),
    "area":    rng.uniform(40, 200, n).round(),
    "rooms":   rng.integers(1, 6, n),
    "city":    rng.choice(["Delhi", "Mumbai", "Pune"], n),
    "gender":  rng.choice(["F", "M"], n),
    "lat":     rng.uniform(18.4, 28.8, n),
    "lon":     rng.uniform(72.8, 77.3, n),
    "review":  rng.choice(["Great product!!", "bad, very BAD", "okay I guess",
                           "Loved it, would buy again", "Terrible support. Never again!"], n),
})
df["price"] = (df["area"] * 900 + df["rooms"] * 20_000 + rng.normal(0, 15_000, n)).round()
df["target"] = (df["amount"] > 80).astype(int)
```

**How it works**

- The sample data looks like transactions: a user, a timestamp, an amount, plus property-style columns (area, rooms, price), location and a free-text review. Each section turns some of these into features.
- `pd.to_timedelta(..., unit="h")` adds a random number of hours to a start date, spreading timestamps over a year.
- `price` is built from area and rooms with noise, so ratio and interaction features have something real to find.

---

## Numeric Transforms

```python
df["log_amount"] = np.log1p(df["amount"])          # compress right skew (handles 0)
df["sqrt_amount"] = np.sqrt(df["amount"])
df["area_sq"] = df["area"] ** 2                    # let linear models bend
df["amount_rank"] = df["amount"].rank(pct=True)    # 0..1, robust to outliers

# Ratios and interactions: often the biggest wins
df["price_per_sqft"] = df["price"] / df["area"]
df["area_per_room"] = df["area"] / df["rooms"]
df["area_x_rooms"] = df["area"] * df["rooms"]
```

**How it works**

- `log1p` compresses large values so a few huge amounts don't dominate, and handles zeros. `sqrt` is a milder version.
- Squaring (`area_sq`) lets a linear model fit a curve.
- `rank(pct=True)` replaces values with their percentile (0 to 1), which ignores outliers completely.
- **Ratios** like price per square foot often carry more signal than either column alone: a house's total price depends on size, but the price per square foot tells you if it's expensive for its size.
- An **interaction** (`area * rooms`) lets a linear model capture "large and many rooms" together.

---

## Binning

```python
df["area_band"] = pd.cut(df["area"], bins=[0, 60, 100, 150, np.inf],
                         labels=["small", "medium", "large", "xl"])
df["amount_quartile"] = pd.qcut(df["amount"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])

from sklearn.preprocessing import KBinsDiscretizer
KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile",   # quantile_method needs sklearn 1.7+
                 quantile_method="averaged_inverted_cdf").fit_transform(df[["area"]])
```

**How it works**

- `pd.cut` makes bins with edges you choose; `np.inf` means "and above". `pd.qcut` makes bins with equal numbers of rows (quartiles here).
- `KBinsDiscretizer` does binning inside a scikit-learn pipeline, learning the edges from training data.
- Bins can make a feature easier to explain ("large homes") but discard detail, so check that they actually help.

Binning throws information away. Use it for interpretability or to tame a noisy relationship, not by default.

---

## Polynomial & Spline Features

```python
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

poly = PolynomialFeatures(degree=2, include_bias=False)
poly.fit_transform(df[["area", "rooms"]])
poly.get_feature_names_out()       # ['area' 'rooms' 'area^2' 'area rooms' 'rooms^2']
PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)   # only cross terms

SplineTransformer(n_knots=5, degree=3).fit_transform(df[["area"]])   # smooth non-linear curves
```

**How it works**

- `PolynomialFeatures(degree=2)` adds squares and the product of every pair of columns; `get_feature_names_out` shows exactly which. With many columns this explodes in size, so use it on a few.
- `interaction_only=True` keeps only the products, not the squares.
- `SplineTransformer` builds smooth bumps along a feature, so a linear model can fit any smooth curve without overshooting like high-degree polynomials do.

---

## Group Aggregates

Describe each row by its group: "how does this purchase compare with the user's usual purchase?"

```python
user_stats = df.groupby("user_id").agg(
    user_total=("amount", "sum"),
    user_mean=("amount", "mean"),
    user_count=("amount", "count"),
    user_max=("amount", "max"),
    user_days_active=("date", lambda d: d.dt.normalize().nunique()),
).reset_index()
df = df.merge(user_stats, on="user_id", how="left")

df["amount_vs_user"] = df["amount"] - df.groupby("user_id")["amount"].transform("mean")
df["city_median_price"] = df.groupby("city")["price"].transform("median")
```

**How it works**

- Grouping by user and aggregating gives each user's total, average, count, maximum and number of active days.
- `merge(..., how="left")` attaches these user-level numbers to every transaction row.
- `amount_vs_user` compares a transaction with that user's normal spending: unusually large purchases stand out, which is very useful in fraud detection.
- `transform("median")` does the same thing in one step without a merge.
- If the aggregates include the target or future rows, compute them from training data only, or from past rows only for time-based problems.

If the target or future rows feed into an aggregate, compute it on training data only (or with past data only for time series).

---

## Categorical Features

```python
# Frequency / count encoding
counts = df["city"].value_counts()
df["city_count"] = df["city"].map(counts)
df["city_share"] = df["city"].map(counts / len(df))

# Crossed categories
df["city_gender"] = df["city"] + "_" + df["gender"]

# Target encoding WITHOUT leakage: sklearn cross-fits on the training data
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import TargetEncoder

train, test = train_test_split(df, test_size=0.2, random_state=0)
te = TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=0))
train_city_te = te.fit_transform(train[["city_gender"]], train["target"])
test_city_te = te.transform(test[["city_gender"]])

# Grouping rare levels
top = df["city_gender"].value_counts().nlargest(4).index
df["city_gender_top"] = df["city_gender"].where(df["city_gender"].isin(top), "other")
```

**How it works**

- **Frequency encoding** replaces each city with how many rows it has, or its share of rows. Tree models handle this well.
- Joining two columns (`city_gender`) creates a combined category, so the model can learn effects that only appear together.
- **Target encoding** replaces a category with the average target for it. scikit-learn's `TargetEncoder` cross-fits on the training data and is then applied to the test set, which avoids leaking the target. Pass a shuffled splitter as `cv`; scikit-learn 1.9 deprecated the old `random_state` argument.
- Rare levels are grouped into "other" by keeping only the top 4 with `where`, which stops the model from memorising tiny groups.

---

## Date & Time Features

```python
d = df["date"]

df["year"] = d.dt.year
df["month"] = d.dt.month
df["day"] = d.dt.day
df["dow"] = d.dt.day_of_week                       # Monday = 0
df["week"] = d.dt.isocalendar().week.astype(int)
df["hour"] = d.dt.hour
df["is_weekend"] = (df["dow"] >= 5).astype(int)
df["is_month_end"] = d.dt.is_month_end.astype(int)
df["days_since_start"] = (d - pd.Timestamp("2024-01-01")).dt.days

# Cyclical encoding: hour 23 and hour 0 are neighbours
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# Holidays (custom list or the `holidays` package)
holidays = pd.to_datetime(["2024-01-26", "2024-08-15", "2024-10-02"])
df["is_holiday"] = d.dt.normalize().isin(holidays).astype(int)
```

**How it works**

- The `.dt` accessor pulls out date parts: year, month, day, ISO week, hour, and weekday (`day_of_week`, Monday is 0).
- Flags such as weekend and month-end capture patterns like payday spending.
- `days_since_start` turns a date into a number that can show a trend.
- **Cyclical encoding**: hour 23 and hour 0 are one hour apart, but as numbers they're 23 apart. Mapping the hour onto a circle with `sin` and `cos` puts them next to each other, and the same goes for months.
- `isin(holidays)` flags dates on a holiday list; `normalize()` drops the time of day so the match works.

---

## Lag & Rolling Features

Sort by time, group by entity, and only ever look backwards.

```python
df = df.sort_values(["user_id", "date"])
g = df.groupby("user_id")["amount"]

df["prev_amount"] = g.shift(1)
df["amount_change"] = df["amount"] - df["prev_amount"]
df["rolling_mean_3"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())   # excludes current row
df["expanding_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
df["days_since_prev"] = df.groupby("user_id")["date"].diff().dt.days
df["purchase_number"] = df.groupby("user_id").cumcount() + 1
```

**How it works**

- Sorting by user and date first is essential; `groupby("user_id")` makes sure each user only looks at their own history.
- `shift(1)` takes the previous transaction, so `amount_change` is the change since last time.
- `rolling(3)` after `shift(1)` averages the three **previous** amounts, never including the current one. Without the shift, the feature would contain the value you're trying to predict.
- `expanding().mean()` is the average of all previous amounts, `diff()` on dates gives the gap since the last purchase, and `cumcount()` numbers each user's purchases.

The `shift(1)` before `rolling` matters. Without it the feature includes the value you are trying to predict.

---

## Geographic Features

```python
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

df["km_to_delhi"] = haversine_km(df["lat"], df["lon"], 28.61, 77.21)

from sklearn.cluster import KMeans
df["geo_cluster"] = KMeans(n_clusters=8, n_init="auto", random_state=0).fit_predict(df[["lat", "lon"]])
```

**How it works**

- The **haversine** formula gives the distance in km between two latitude/longitude points on a sphere; straight-line distance on raw coordinates would be wrong.
- `map(np.radians, ...)` converts degrees to radians, which the trigonometry needs. Because the function uses NumPy, it computes all rows at once.
- Distance to an important place (a city centre, a store, an airport) is often a strong feature.
- `KMeans` on coordinates groups nearby points into areas, giving a "neighbourhood" category.

---

## Text Features

```python
text = df["review"]

df["n_chars"] = text.str.len()
df["n_words"] = text.str.split().str.len()
df["n_exclaim"] = text.str.count("!")
df["upper_ratio"] = text.str.count(r"[A-Z]") / text.str.len().clip(lower=1)

from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
X_text = tfidf.fit_transform(text)            # sparse matrix
tfidf.get_feature_names_out()[:10]
```

**How it works**

- Simple counts (characters, words, exclamation marks, share of capital letters) capture tone and are cheap to compute.
- `TfidfVectorizer` turns each text into a row of word weights: words frequent in this text but rare overall score highest. `ngram_range=(1, 2)` includes word pairs, `min_df=2` ignores words in only one text and `max_df=0.9` ignores words in nearly all texts.
- The result is a **sparse** matrix (mostly zeros), which scikit-learn models accept directly.

Dense sentence embeddings (needs `pip install sentence-transformers` and a model download):

<!-- norun -->
```python
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(text.tolist(), batch_size=64, normalize_embeddings=True)
```

**How it works**

- A sentence-transformer model turns each review into a dense vector (here 384 numbers) that captures meaning, so "loved it" and "great product" end up close together.
- `normalize_embeddings=True` makes the vectors unit length, so the dot product is cosine similarity.
- It needs `pip install sentence-transformers` and downloads the model once. The NLP and LLMs sheets cover embeddings in depth.

See the NLP sheet for more.

---

## Dimensionality Reduction

```python
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

num = df[["amount", "area", "rooms", "price", "lat", "lon", "user_mean", "user_count"]]
X_scaled = StandardScaler().fit_transform(num)

pca = PCA(n_components=0.95, random_state=0)           # keep 95% of the variance
X_pca = pca.fit_transform(X_scaled)
pca.n_components_, pca.explained_variance_ratio_.round(3)

TruncatedSVD(n_components=2, random_state=0).fit_transform(X_text)   # PCA for sparse matrices (LSA)

# Visualization only: t-SNE and UMAP distort distances, don't feed them to models
X_2d = TSNE(n_components=2, perplexity=30, max_iter=500, random_state=0).fit_transform(X_scaled)
```

**How it works**

- Features are scaled first because PCA is driven by variance, and unscaled columns with big numbers would dominate.
- `PCA(n_components=0.95)` keeps however many components are needed to explain 95% of the variance; `n_components_` tells you how many that is.
- `TruncatedSVD` does the same job for sparse matrices such as TF-IDF, where ordinary PCA would need to fill in all the zeros.
- `TSNE` squeezes the data into 2D for plotting. Its layout changes between runs and can't be applied to new rows, so don't use it as model input.

```python
import umap  # pip install umap-learn
X_umap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0,
                   compatibility_layout=False).fit_transform(X_scaled)
```

**How it works**

- UMAP is another 2D projection for plotting, usually faster than t-SNE on large data and better at keeping the overall layout.
- `n_neighbors` balances local detail (small) against global structure (large), and `min_dist` controls how tightly points pack.
- `compatibility_layout=False` opts in to the newer layout pipeline of umap-learn 0.6, which stays reproducible with `random_state`. Leaving it unset uses the old 0.5 pipeline and prints a warning.

| Method | Linear | Use for |
|--------|:---:|---------|
| PCA | Yes | Compressing correlated numeric features, denoising |
| TruncatedSVD | Yes | Sparse data (TF-IDF) |
| t-SNE | No | 2D plots of clusters, small to medium data |
| UMAP | No | 2D plots, faster on large data, keeps more global structure |

---

## Feature Selection

```python
from sklearn.feature_selection import (VarianceThreshold, SelectKBest, mutual_info_classif,
                                       RFECV, SequentialFeatureSelector)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

features = df.select_dtypes("number").drop(columns=["target", "amount", "log_amount", "sqrt_amount",
                                                     "amount_rank", "amount_vs_user"]).fillna(0)
y = df["target"]

VarianceThreshold(threshold=0.0).fit(features).get_feature_names_out()   # drop constant columns

# Highly correlated pairs
corr = features.corr(numeric_only=True).abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
to_drop = [c for c in upper.columns if (upper[c] > 0.95).any()]

mi = pd.Series(mutual_info_classif(features, y, random_state=0), index=features.columns)
mi.sort_values(ascending=False).head(10)

SelectKBest(mutual_info_classif, k=10).fit(features, y).get_feature_names_out()
SequentialFeatureSelector(LogisticRegression(max_iter=2000), n_features_to_select=5,
                          cv=3).fit(features[["area", "rooms", "price", "hour", "dow", "km_to_delhi"]], y)
```

**How it works**

- We drop the target and every column computed from `amount` (which defines the target) before selecting features; the note below explains why.
- `VarianceThreshold(0.0)` removes columns that never change.
- The correlation block finds pairs of features correlated above 0.95; keeping one of each pair removes redundancy.
- `mutual_info_classif` measures how much each feature tells you about the target, including non-linear relationships, and `SelectKBest` keeps the top k by that score.
- `SequentialFeatureSelector` adds features one at a time, keeping whichever improves the cross-validated score most. It's slow but judges features by what actually helps the model.

Did you notice the dropped columns above? `amount`, `log_amount` and friends are computed from the same value as the target. That is target leakage. Always ask: "would I know this feature at prediction time?"

---

## Feature Engineering in a Pipeline

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

def add_date_parts(X):
    d = pd.to_datetime(X["date"])
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * d.dt.hour / 24),
        "hour_cos": np.cos(2 * np.pi * d.dt.hour / 24),
        "dow": d.dt.day_of_week,
        "is_weekend": (d.dt.day_of_week >= 5).astype(int),
    })

prep = ColumnTransformer([
    ("date", FunctionTransformer(add_date_parts), ["date"]),
    ("num", StandardScaler(), ["area", "rooms", "km_to_delhi"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"]),
])
pipe = make_pipeline(prep, RandomForestClassifier(n_estimators=200, random_state=0))
pipe.fit(df, df["target"])
```

**How it works**

- `add_date_parts` is an ordinary function that turns the `date` column into cyclical hour, weekday and weekend features.
- `FunctionTransformer` wraps it so it can run inside a `ColumnTransformer`, side by side with scaling and one-hot encoding.
- Putting feature engineering inside the pipeline means training and prediction always compute features the same way, and nothing is computed from test data.
- The fitted `pipe` takes the raw DataFrame, dates and text columns included, and predicts directly.

---

## Ideas Checklist

- **Ratios**: price per unit, spend per visit, clicks per impression
- **Differences**: value minus group mean, now minus last time
- **Counts**: events per user, per day, per category
- **Recency**: days since last event, since signup
- **Time**: hour, day of week, holiday, season (cyclical)
- **Text**: length, keyword flags, TF-IDF, embeddings
- **Location**: distance to a point of interest, clusters
- **Domain knowledge**: the formula an expert would use (BMI, debt-to-income)

---

## Common Mistakes

- **Target leakage:** features computed from the target or from information you won't have at prediction time.
- Target or group encodings computed on the full dataset before splitting.
- Rolling features without `shift(1)`, so the window includes the current value.
- Lag features across entities: forgetting `groupby("user_id")` mixes different users.
- Feeding t-SNE or UMAP outputs to a model as if they were stable features.
- Adding hundreds of features without validating. Check each idea with cross-validation.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import pandas as pd

ex_rng = np.random.default_rng(8)
tx = pd.DataFrame({
    "user_id":  [1, 1, 1, 2, 2, 3, 3, 3, 3, 1],
    "ts":       pd.to_datetime(["2024-03-01 09:15", "2024-03-03 20:40", "2024-03-09 13:05", "2024-03-02 11:00",
                                "2024-03-16 18:30", "2024-03-04 08:10", "2024-03-05 08:20", "2024-03-05 22:45",
                                "2024-03-10 12:00", "2024-03-12 07:55"]),
    "amount":   [20.0, 35.0, 18.0, 150.0, 90.0, 5.0, 7.5, 60.0, 6.0, 22.0],
    "category": ["food", "travel", "food", "electronics", "travel", "food", "food", "travel", "food", "food"],
})
sel_X = pd.DataFrame(ex_rng.normal(size=(400, 5)), columns=["f1", "f2", "f3", "f4", "f5"])
sel_y = 3 * sel_X["f1"] - 2 * sel_X["f3"] ** 2 + ex_rng.normal(0, 0.5, 400)
```

**How it works**

- `tx` is ten card transactions from three users with timestamps, amounts and categories.
- `sel_X` has five random features, and `sel_y` depends only on `f1` (linearly) and `f3` (through its square). The other three are noise, so you know which features a good selection method should find.

### 1. Date and time features

Add `hour`, `day_of_week` (Monday = 0) and `is_weekend` (`True` on Saturday and Sunday) to a copy of `tx` called `feat`.

<details>
<summary>Solution</summary>

```python
feat = tx.copy()
feat["hour"] = feat["ts"].dt.hour
feat["day_of_week"] = feat["ts"].dt.day_of_week
feat["is_weekend"] = feat["day_of_week"] >= 5
feat[["ts", "hour", "day_of_week", "is_weekend"]].head()
```

**How it works**

- The `.dt` accessor pulls parts out of a datetime column. A raw timestamp means little to a model, but "8 pm on a Saturday" can.
- `day_of_week` counts Monday as 0, so Saturday and Sunday are 5 and 6.
- For models that care about distance, such as linear models, encode the hour as `sin` and `cos` so 23:00 and 00:00 end up close together.

</details>

```python
# Check your answer
assert feat.loc[0, "hour"] == 9 and feat.loc[0, "day_of_week"] == 4, "2024-03-01 was a Friday"
assert feat["is_weekend"].sum() == 5, "Five transactions fall on a weekend"
print("✓ Correct")
```

### 2. Compare each purchase with the user's habits

Add three columns to `feat`: `user_mean` (the user's average amount), `user_n` (the user's number of transactions) and `amount_ratio` (the amount divided by `user_mean`).

<details>
<summary>Solution</summary>

```python
by_user = feat.groupby("user_id")["amount"]
feat["user_mean"] = by_user.transform("mean")
feat["user_n"] = by_user.transform("count")
feat["amount_ratio"] = feat["amount"] / feat["user_mean"]
feat[["user_id", "amount", "user_mean", "amount_ratio"]].round(2)
```

**How it works**

- `transform` returns one value per row, aligned with the original table, so each transaction gets its own user's statistics.
- `amount_ratio` tells the model "this is three times what this user normally spends", which is far more informative for fraud than the raw amount.
- In a real model, compute these statistics from past data only (or inside cross-validation folds). Otherwise each row's own amount leaks into its feature.

</details>

```python
# Check your answer
assert np.isclose(feat.loc[feat.user_id == 3, "user_mean"].iloc[0], 19.625)
assert (feat.loc[feat.user_id == 1, "user_n"] == 4).all()
assert np.isclose(feat.loc[7, "amount_ratio"], 60 / 19.625)
print("✓ Correct")
```

### 3. Time since the user's previous transaction

Add `prev_amount` (the user's previous transaction amount) and `hours_since_prev` (hours since that transaction) to `feat`. The first transaction of each user should have `NaN` in both.

<details>
<summary>Solution</summary>

```python
feat = feat.sort_values(["user_id", "ts"])
feat["prev_amount"] = feat.groupby("user_id")["amount"].shift(1)
feat["hours_since_prev"] = feat.groupby("user_id")["ts"].diff().dt.total_seconds() / 3600
feat = feat.sort_index()
feat[["user_id", "ts", "amount", "prev_amount", "hours_since_prev"]].sort_values(["user_id", "ts"])
```

**How it works**

- Sorting by user and time first is required. `shift` and `diff` work on row order, not on dates.
- Grouping by user stops one user's last transaction leaking into the next user's first row.
- `shift(1)` only looks backwards, so the feature uses information that was available at the time. `shift(-1)` would peek into the future.

</details>

```python
# Check your answer
assert feat.groupby("user_id")["prev_amount"].apply(lambda s: s.isna().sum()).eq(1).all(), "Each user's first transaction has no previous one"
row = feat[(feat.user_id == 3) & (feat.ts == "2024-03-05 08:20")].iloc[0]
assert row["prev_amount"] == 5.0 and np.isclose(row["hours_since_prev"], 24 + 10 / 60)
print("✓ Correct")
```

### 4. Frequency encoding

Add `category_freq` to `feat`: the share of all transactions that belong to that row's category.

<details>
<summary>Solution</summary>

```python
freq = feat["category"].value_counts(normalize=True)
feat["category_freq"] = feat["category"].map(freq)
freq
```

**How it works**

- `value_counts(normalize=True)` returns each category's share instead of its count.
- `.map(freq)` looks up each row's category in that table.
- Frequency encoding turns a category with hundreds of values into a single number. Rare categories get small values, which often matters: rare merchants or rare products behave differently. Compute the frequencies on the training data only.

</details>

```python
# Check your answer
assert np.isclose(feat.loc[feat.category == "food", "category_freq"].iloc[0], 0.6)
assert np.isclose(feat.loc[feat.category == "electronics", "category_freq"].iloc[0], 0.1)
print("✓ Correct")
```

### 5. Find the features that matter

Use `mutual_info_regression` (with `random_state=0`) on `sel_X` and `sel_y` to score each feature. Store the scores as a Series `mi` sorted from highest to lowest, and the names of the two best features as a set `top2`.

<details>
<summary>Solution</summary>

```python
from sklearn.feature_selection import mutual_info_regression

mi = pd.Series(mutual_info_regression(sel_X, sel_y, random_state=0), index=sel_X.columns).sort_values(ascending=False)
top2 = set(mi.index[:2])
mi.round(3)
```

**How it works**

- Mutual information measures how much knowing a feature reduces uncertainty about the target, for any kind of relationship.
- It finds `f3` even though its effect is a square. A correlation coefficient would score `f3` close to zero, because the relationship goes up on both sides of zero and cancels out.
- Use scores like these to rank features, not to set exact cut-offs, and confirm any removal by cross-validating the model with and without the feature.

</details>

```python
# Check your answer
assert top2 == {"f1", "f3"}, f"f1 and f3 drive the target, got {top2}"
print("✓ Correct")
```
