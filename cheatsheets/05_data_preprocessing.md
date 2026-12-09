# Data Preprocessing Cheat Sheet

> Turn raw, messy data into clean numeric features without leaking information from the test set.

---

## Setup

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "age":    rng.normal(40, 12, n).round(),
    "salary": rng.lognormal(10.8, 0.5, n).round(-2),
    "city":   rng.choice(["Delhi", "Mumbai", "Pune", "Jaipur"], n, p=[0.4, 0.3, 0.2, 0.1]),
    "risk":   rng.choice(["low", "medium", "high"], n),
    "zip":    rng.integers(110001, 110300, n).astype(str),   # high-cardinality category
})
df.loc[rng.choice(n, 80, replace=False), "age"] = np.nan
df.loc[rng.choice(n, 50, replace=False), "city"] = np.nan
df.loc[rng.choice(n, 5, replace=False), "salary"] *= 20     # a few extreme values
df["target"] = ((df["salary"] > df["salary"].median()) ^ (rng.random(n) < 0.1)).astype(int)
df = pd.concat([df, df.head(5)], ignore_index=True)          # some duplicate rows

X = df.drop(columns="target")
y = df["target"]
num_cols = ["age", "salary"]
cat_cols = ["city", "risk", "zip"]
```

---

## The Golden Rule

**Split first. Fit every preprocessing step on the training data only.** Then apply the fitted step to validation and test data. A `Pipeline` does this for you, including inside cross-validation.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

Steps in order:

1. Audit the data, drop exact duplicates, fix types
2. Split into train / test
3. Impute missing values
4. Handle outliers and skew
5. Encode categories
6. Scale numbers (only for models that need it)
7. Handle class imbalance (training data only)

---

## Quick Audit

```python
df.shape
df.dtypes
df.isna().sum().sort_values(ascending=False)
df.duplicated().sum()
df.describe().T
df.describe(exclude="number").T
for col in df.select_dtypes(exclude="number").columns:
    print(col, df[col].nunique(), df[col].value_counts().head(3).to_dict())
```

---

## Duplicates & Types

```python
df[df.duplicated(keep=False)]                   # show all copies
df = df.drop_duplicates().reset_index(drop=True)
df.drop_duplicates(subset=["age", "salary"], keep="last")

# Fix types
messy = pd.DataFrame({"price": ["1,200", "350", "n/a"], "pay": ["25K", "30K", "18K"],
                      "joined": ["2024-01-05", "2024-02-30", "2024-03-01"]})
messy["price"] = pd.to_numeric(messy["price"].str.replace(",", ""), errors="coerce")   # bad -> NaN
messy["pay"] = messy["pay"].str.removesuffix("K").astype(float) * 1000
messy["joined"] = pd.to_datetime(messy["joined"], format="%Y-%m-%d", errors="coerce")  # invalid date -> NaT
```

---

## Missing Values

| Situation | Strategy |
|-----------|----------|
| Few missing, random | Median (numbers) / most frequent (categories) |
| Missingness carries meaning | Impute **and** add an indicator column |
| Strong relationships between columns | `KNNImputer` or `IterativeImputer` |
| Column mostly empty (> 60–70%) | Consider dropping it |
| Target is missing | Drop the row |
| Tree boosting models | Leave NaN, they handle it natively |

```python
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (required import)
from sklearn.impute import IterativeImputer

df.isna().mean().sort_values(ascending=False)          # share missing

num_imp = SimpleImputer(strategy="median", add_indicator=True)   # adds "was missing" columns
num_imp.fit(X_train[num_cols])                                    # fit on train only
num_imp.transform(X_test[num_cols])
num_imp.get_feature_names_out()

cat_imp = SimpleImputer(strategy="most_frequent")
SimpleImputer(strategy="constant", fill_value="missing")          # keep "missing" as its own category

KNNImputer(n_neighbors=5).fit_transform(X_train[num_cols])
IterativeImputer(random_state=0).fit_transform(X_train[num_cols])

# Visual check (pip install missingno)
import missingno as msno
msno.matrix(df)
```

---

## Outliers & Skew

```python
def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)

low, high = iqr_bounds(X_train["salary"])          # bounds from TRAIN
outliers = X_train[(X_train["salary"] < low) | (X_train["salary"] > high)]
print(f"{len(outliers)} outliers ({len(outliers) / len(X_train):.1%})")

X_train_c = X_train.assign(salary=X_train["salary"].clip(low, high))   # cap (winsorize)
X_test_c = X_test.assign(salary=X_test["salary"].clip(low, high))      # same bounds on test

# Z-score flag (assumes roughly normal data)
z = (X_train["age"] - X_train["age"].mean()) / X_train["age"].std()
X_train[z.abs() > 3]

# Model-based detection
from sklearn.ensemble import IsolationForest
iso = IsolationForest(contamination=0.01, random_state=42)
flags = iso.fit_predict(X_train[["salary"]].fillna(0))   # -1 = outlier

# Skew
X_train["salary"].skew()                       # > 1 is strongly right-skewed
np.log1p(X_train["salary"]).skew()             # log1p handles zeros
```

Only remove outliers you can explain (data entry errors). Real extreme values usually carry signal: cap them or use robust models instead.

---

## Scaling

| Scaler | Result | Use for |
|--------|--------|---------|
| `StandardScaler` | mean 0, std 1 | Linear models, SVM, KNN, PCA, neural nets |
| `MinMaxScaler` | range [0, 1] | Neural nets, image pixels, bounded features |
| `RobustScaler` | median 0, IQR 1 | Data with outliers |
| `PowerTransformer` | closer to Gaussian | Skewed features for linear models |
| `QuantileTransformer` | uniform or normal | Heavy skew, rank-based |
| None | | Tree models (forests, boosting) |

```python
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                   PowerTransformer, QuantileTransformer)

imputed_train = X_train[num_cols].fillna(X_train[num_cols].median())
imputed_test = X_test[num_cols].fillna(X_train[num_cols].median())    # train medians!

scaler = StandardScaler().fit(imputed_train)
train_scaled = scaler.transform(imputed_train)
test_scaled = scaler.transform(imputed_test)          # never fit on test

PowerTransformer(method="yeo-johnson").fit_transform(imputed_train)   # handles zero and negative values
QuantileTransformer(output_distribution="normal", n_quantiles=500).fit_transform(imputed_train)
```

---

## Encoding Categories

| Encoder | Use for | Notes |
|---------|---------|-------|
| `OneHotEncoder` | Nominal, low cardinality (< ~15 levels) | `handle_unknown="ignore"` for unseen levels |
| `OrdinalEncoder` | Ordered categories (low < medium < high) | Pass `categories=` to set the order |
| `TargetEncoder` | High cardinality (zip codes, IDs) | sklearn's version cross-fits to limit leakage |
| Frequency encoding | High cardinality, quick | Map each level to its share |
| Native categorical | LightGBM, CatBoost, XGBoost, HistGradientBoosting | No encoding needed |
| `LabelEncoder` | **Target labels only** | Not for features |

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder, LabelEncoder

ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)   # rare levels grouped
ohe.fit(X_train[["city"]].fillna("missing"))
ohe.get_feature_names_out()

oe = OrdinalEncoder(categories=[["low", "medium", "high"]])
oe.fit_transform(X_train[["risk"]])

te = TargetEncoder(target_type="binary", random_state=42)
zip_train = te.fit_transform(X_train[["zip"]], y_train)   # cross-fitted on train
zip_test = te.transform(X_test[["zip"]])

freq = X_train["zip"].value_counts(normalize=True)
X_test["zip"].map(freq).fillna(0)                         # unseen zips -> 0

le = LabelEncoder().fit(["cat", "dog", "cat"])
le.transform(["dog"]), le.classes_, le.inverse_transform([0])

pd.get_dummies(X_train, columns=["risk"], drop_first=True)   # fine for quick EDA, not for pipelines
```

`pd.get_dummies` on train and test separately can produce different columns. Use `OneHotEncoder` in a pipeline.

---

## Class Imbalance

Try in this order: the right metric (PR-AUC, F1, recall), class weights, threshold tuning, then resampling.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

y_train.value_counts(normalize=True)

LogisticRegression(class_weight="balanced", max_iter=1000)
weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)

# Resampling belongs INSIDE the pipeline so it only touches training folds
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

imb_model = ImbPipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression(max_iter=1000)),
])
imb_model.fit(X_train[num_cols], y_train)
```

Never resample before splitting or before cross-validation. Synthetic copies of test rows will leak into training.

---

## Full Pipeline Template

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
nominal = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", min_frequency=20))
ordinal = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OrdinalEncoder(categories=[["low", "medium", "high"]]))
high_card = TargetEncoder(target_type="binary", random_state=42)

preprocess = ColumnTransformer([
    ("num", numeric, ["age", "salary"]),
    ("nom", nominal, ["city"]),
    ("ord", ordinal, ["risk"]),
    ("zip", high_card, ["zip"]),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
])
model.fit(X_train, y_train)
print(f"Test accuracy: {model.score(X_test, y_test):.3f}")
print(cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc").mean())

# Tree boosting: often no preprocessing at all
hgb = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42)
X_cat = X_train.drop(columns="zip").astype({"city": "category", "risk": "category"})
hgb.fit(X_cat, y_train)       # HGB allows at most 255 levels per category, so zip is left out
```

---

## Common Mistakes

- **Leakage:** fitting imputers, scalers, encoders or SMOTE on all data before the split.
- Imputing the target, or using any feature that is only known after the outcome happened.
- Using `select_dtypes("object")` in pandas 3. Strings now have their own dtype, so use `select_dtypes(exclude="number")`.
- Dropping every row with any NaN and silently losing half of the data.
- Scaling for tree-based models. It does nothing for them.
- One-hot encoding a column with thousands of levels. Use target or frequency encoding.
- Deleting real outliers because they look unusual.
