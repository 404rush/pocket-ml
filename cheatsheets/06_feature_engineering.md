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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import TargetEncoder

train, test = train_test_split(df, test_size=0.2, random_state=0)
te = TargetEncoder(target_type="binary", random_state=0)
train_city_te = te.fit_transform(train[["city_gender"]], train["target"])
test_city_te = te.transform(test[["city_gender"]])

# Grouping rare levels
top = df["city_gender"].value_counts().nlargest(4).index
df["city_gender_top"] = df["city_gender"].where(df["city_gender"].isin(top), "other")
```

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

Dense sentence embeddings (needs `pip install sentence-transformers` and a model download):

<!-- norun -->
```python
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(text.tolist(), batch_size=64, normalize_embeddings=True)
```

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

```python
import umap  # pip install umap-learn
X_umap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X_scaled)
```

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
