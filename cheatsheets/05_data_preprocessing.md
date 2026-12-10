# Data Preprocessing Cheat Sheet

> Turn raw, messy data into clean numeric features without leaking information from the test set.

---

## Setup

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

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

**How it works**

- The sample data is deliberately messy, the way real data arrives: missing ages and cities, a few salaries multiplied by 20 (outliers), a high-cardinality `zip` column and five duplicated rows.
- `p=[0.4, 0.3, 0.2, 0.1]` makes some cities much more common than others.
- The target depends on salary with 10% of labels flipped, so there's signal but not a perfect rule.
- `num_cols` and `cat_cols` list the column types once, so later code can refer to them by group.

---

## The Golden Rule

**Split first. Fit every preprocessing step on the training data only.** Then apply the fitted step to validation and test data. A `Pipeline` does this for you, including inside cross-validation.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

**How it works**

- This one line comes before **any** preprocessing. Everything that learns from data (medians, scaling, encodings, outlier limits) must learn from `X_train` only, then be applied to `X_test`.
- If you compute, say, the median on the full data, information about the test rows leaks into training and your test score is too optimistic.
- `stratify=y` keeps the class balance equal in both parts.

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

**How it works**

- A quick audit before changing anything: shape, types, missing values sorted from worst to best, and duplicate rows.
- `describe().T` transposes the summary so each column is a row, easier to scan with many columns. `exclude="number"` summarises the text columns.
- The loop prints how many distinct values each text column has plus its three commonest values, which tells you how to encode it: a handful of values suits one-hot encoding, hundreds (like `zip`) need another approach.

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

**How it works**

- `duplicated(keep=False)` marks **every** copy of a repeated row, so you can look at them before deleting.
- `drop_duplicates()` removes exact repeats; `subset` limits which columns must match and `keep="last"` keeps the newest version.
- The `messy` table shows typical type problems. Commas are stripped before `to_numeric`, and `errors="coerce"` turns "n/a" into `NaN` instead of crashing.
- `"25K"` becomes 25000 by removing the suffix and multiplying.
- `to_datetime` with an explicit `format` parses dates exactly; the impossible date "2024-02-30" becomes `NaT` (missing).

---

## Missing Values

| Situation | Strategy |
|-----------|----------|
| Few missing, random | Median (numbers) / most frequent (categories) |
| Missingness carries meaning | Impute **and** add an indicator column |
| Strong relationships between columns | `KNNImputer` or `IterativeImputer` |
| Column mostly empty (more than 60 to 70%) | Consider dropping it |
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

**How it works**

- `isna().mean()` shows the share missing per column, the number that decides the strategy in the table above.
- `SimpleImputer(strategy="median")` fills numbers with the training median, robust to outliers. `add_indicator=True` also adds a 0/1 column saying "this was missing", because missingness itself can predict the target.
- It's fitted on `X_train` and then **only applied** to `X_test` with `transform`.
- `most_frequent` fills categories with the commonest value, and `constant` with a placeholder like "missing" that becomes its own category.
- `KNNImputer` fills a gap from the most similar rows, and `IterativeImputer` predicts each missing value from the other columns. Both are more accurate but slower. The `enable_iterative_imputer` import is required because scikit-learn still marks it experimental.
- `msno.matrix` (from the `missingno` package) draws where values are missing, revealing patterns such as whole blocks of rows.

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

**How it works**

- `iqr_bounds` uses the **interquartile range**: values more than 1.5 × IQR below the 25th percentile or above the 75th are flagged. It ignores extreme values when setting the limits, so it's robust.
- The bounds come from `X_train`, then the same bounds clip both train and test. **Capping** (winsorising) keeps every row but limits extreme values.
- The z-score flags values more than 3 standard deviations from the mean. It assumes a roughly normal distribution, so it suits `age` better than skewed `salary`.
- `IsolationForest` finds unusual rows using all features together; `-1` marks an outlier. It can't handle `NaN`, hence the `fillna(0)` here.
- `skew()` above about 1 means a long right tail. `np.log1p` usually brings it close to 0, which helps linear models.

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

**How it works**

- We fill missing values with the **training** medians for both sets, then fit `StandardScaler` on training data only.
- `scaler.transform(imputed_test)` applies the training means and standard deviations to the test set. Fitting a new scaler on the test set would make the two sets incomparable.
- `PowerTransformer` (Yeo-Johnson) reshapes skewed columns towards a bell curve and handles zero or negative values.
- `QuantileTransformer` maps values to a normal distribution by rank, which tames even extreme skew and outliers.
- Tree models split on thresholds, so scaling doesn't change them; skip it for forests and boosting.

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

te = TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=42))
zip_train = te.fit_transform(X_train[["zip"]], y_train)   # cross-fitted on train
zip_test = te.transform(X_test[["zip"]])

freq = X_train["zip"].value_counts(normalize=True)
X_test["zip"].map(freq).fillna(0)                         # unseen zips -> 0

le = LabelEncoder().fit(["cat", "dog", "cat"])
le.transform(["dog"]), le.classes_, le.inverse_transform([0])

pd.get_dummies(X_train, columns=["risk"], drop_first=True)   # fine for quick EDA, not for pipelines
```

**How it works**

- `OneHotEncoder` makes one 0/1 column per category. `handle_unknown="ignore"` turns a city never seen in training into all zeros instead of an error, and `min_frequency=20` groups rare cities into one "infrequent" column.
- `OrdinalEncoder` with an explicit `categories` list maps low, medium, high to 0, 1, 2 in the right order. Without the list it would sort alphabetically.
- `TargetEncoder` replaces each zip code with the average target for that zip. It **cross-fits** inside `fit_transform`, so a row's own target isn't used to encode it; `transform` on the test set uses the full training averages. Passing a shuffled `StratifiedKFold` as `cv` controls the cross-fitting (scikit-learn 1.9 deprecated its `random_state` argument).
- Frequency encoding maps each zip to how common it is in training; zips that only appear in the test set become 0.
- `LabelEncoder` turns target labels into numbers and back with `inverse_transform`.
- `pd.get_dummies` is fine for a quick look, but it can produce different columns for train and test, so use `OneHotEncoder` in real pipelines.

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

**How it works**

- `value_counts(normalize=True)` shows how imbalanced the classes are.
- `class_weight="balanced"` makes mistakes on the rare class cost more during training, usually the simplest and best first fix. `compute_class_weight` shows the weights it uses.
- **SMOTE** creates synthetic examples of the rare class by interpolating between neighbours.
- It must live inside an `imblearn` `Pipeline` (not scikit-learn's), which applies resampling only during `fit`, never when predicting or scoring. That keeps synthetic rows out of validation and test data.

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
high_card = TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=42))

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

**How it works**

- This is the complete, leak-free template. Each column group gets its own mini-pipeline: numbers are imputed (with missing flags) and scaled, nominal categories imputed and one-hot encoded with rare levels grouped, the ordered `risk` column encoded in order, and the high-cardinality `zip` target-encoded.
- `ColumnTransformer` runs all four side by side and joins their outputs.
- Putting it in a `Pipeline` with the model means one `fit` learns everything from training data, and `cross_val_score` refits it inside every fold.
- The last block shows the alternative for tree boosting: convert text columns to `category` and let `HistGradientBoostingClassifier` handle them and the missing values natively, with no encoding at all.

---

## Common Mistakes

- **Leakage:** fitting imputers, scalers, encoders or SMOTE on all data before the split.
- Imputing the target, or using any feature that is only known after the outcome happened.
- Using `select_dtypes("object")` in pandas 3. Strings now have their own dtype, so use `select_dtypes(exclude="number")`.
- Dropping every row with any NaN and silently losing half of the data.
- Scaling for tree-based models. It does nothing for them.
- One-hot encoding a column with thousands of levels. Use target or frequency encoding.
- Deleting real outliers because they look unusual.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates a messy customer table for the exercises.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ex_rng = np.random.default_rng(5)
m = 600
raw = pd.DataFrame({
    "age":    ex_rng.normal(38, 11, m).round(),
    "salary": [f"₹{v:,.0f}" for v in ex_rng.lognormal(10.9, 0.45, m)],
    "gender": ex_rng.choice(["M", "male", "F", "female", "Female", None], m, p=[.3, .15, .3, .1, .1, .05]),
    "plan":   ex_rng.choice(["basic", "plus", "pro"], m, p=[.6, .3, .1]),
})
raw.loc[ex_rng.choice(m, 12, replace=False), "age"] = -1          # "unknown" coded as -1
raw.loc[ex_rng.choice(m, 6, replace=False), "age"] = 999          # data-entry errors
raw.loc[ex_rng.choice(m, 40, replace=False), "plan"] = np.nan
raw["churned"] = (ex_rng.random(m) < 0.12).astype(int)            # a rare positive class
```

**How it works**

- `raw` has the problems you meet in real exports: impossible ages used as codes, salaries stored as text with a currency sign and commas, the same gender written five ways, missing plans, and a target where only about 12% of rows are positive.

### 1. Audit the table

Build `audit`: a DataFrame with one row per column of `raw` and three columns, `dtype`, `n_missing` and `n_unique`.

<details>
<summary>Solution</summary>

```python
audit = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "n_missing": raw.isna().sum(),
    "n_unique": raw.nunique(),
})
audit
```

**How it works**

- Each expression returns a Series indexed by column name, and the `DataFrame` constructor lines them up into one table.
- Reading it tells you what to fix: `salary` is text when it should be a number, and `n_unique` for `gender` is 5 when it should be 2.
- Run an audit like this on every new dataset before you plot or model anything.

</details>

```python
# Check your answer
assert list(audit.index) == list(raw.columns), "One row per column"
assert audit.loc["plan", "n_missing"] == 40 and audit.loc["gender", "n_unique"] == 5
assert audit.loc["salary", "dtype"] in ("object", "str", "string"), "salary is stored as text"
print("✓ Correct")
```

### 2. Fix the values

Create `clean`, a copy of `raw` where: ages below 0 or above 110 become `NaN`, `salary` is a float, and `gender` contains only `"F"`, `"M"` or missing.

<details>
<summary>Solution</summary>

```python
clean = raw.copy()
clean["age"] = clean["age"].where(clean["age"].between(0, 110))
clean["salary"] = clean["salary"].str.replace(r"[^\d.]", "", regex=True).astype(float)
clean["gender"] = clean["gender"].str.lower().str[0].str.upper().map({"F": "F", "M": "M"})
clean.head()
```

**How it works**

- `.where(condition)` keeps values that pass and turns the rest into `NaN`. Both the `-1` codes and the `999` errors become honest missing values.
- Removing everything except digits and the decimal point turns `"₹54,210"` into `"54210"`, which converts to a float.
- Taking the first letter of the lower-cased value maps `"male"`, `"M"` and `"Female"` onto `M` or `F`. `.map` turns anything unexpected into `NaN` instead of inventing a category.

</details>

```python
# Check your answer
assert clean["age"].isna().sum() == 18 and clean["age"].max() <= 110, "Both -1 and 999 should become NaN"
assert clean["salary"].dtype == float and clean["salary"].min() > 1000
assert set(clean["gender"].dropna()) == {"F", "M"}
assert raw["age"].min() == -1, "Don't change raw"
print("✓ Correct")
```

### 3. Impute without leaking

Split `clean` into `X_tr, X_te, y_tr, y_te` with 25% test, stratified on `churned`, `random_state=0`. Then fit a median `SimpleImputer` on the training `age` and `salary` only, as `imputer`, and create `age_salary_te`, the imputed test columns.

<details>
<summary>Solution</summary>

```python
from sklearn.impute import SimpleImputer

X_ex = clean.drop(columns="churned")
y_ex = clean["churned"]
X_tr, X_te, y_tr, y_te = train_test_split(X_ex, y_ex, test_size=0.25, stratify=y_ex, random_state=0)

imputer = SimpleImputer(strategy="median").fit(X_tr[["age", "salary"]])
age_salary_te = imputer.transform(X_te[["age", "salary"]])
imputer.statistics_
```

**How it works**

- Splitting first, then fitting, is the golden rule. If the median came from all rows, test rows would have influenced how training data was filled: leakage.
- `stratify=y_ex` keeps the 12% churn rate in both halves. Without it a small test set can get far more or fewer positives by chance.
- `transform` on the test set reuses the training medians, exactly as it would on new customers next month.

</details>

```python
# Check your answer
assert len(X_te) == 150 and abs(y_te.mean() - y_ex.mean()) < 0.01, "Use a stratified 25% split"
assert np.allclose(imputer.statistics_, X_tr[["age", "salary"]].median()), "Fit the imputer on the training rows only"
assert not np.isnan(age_salary_te).any()
print("✓ Correct")
```

### 4. One pipeline for every column

Build `pre`, a `ColumnTransformer` that imputes and scales `age` and `salary`, and imputes (most frequent) and one-hot encodes `gender` and `plan`. It must not crash on a category it hasn't seen. Fit it on `X_tr` and store the transformed test set as `Xt_te`.

<details>
<summary>Solution</summary>

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age", "salary"]),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ["gender", "plan"]),
])
pre.fit(X_tr)
Xt_te = pre.transform(X_te)
Xt_te.shape, list(pre.get_feature_names_out())
```

**How it works**

- `ColumnTransformer` sends each list of columns through its own steps and glues the results side by side.
- Imputing before scaling and encoding matters: `StandardScaler` and `OneHotEncoder` can't handle missing values.
- `handle_unknown="ignore"` encodes an unseen category as all zeros instead of raising an error, which is what you want when a new plan appears after deployment.
- `get_feature_names_out()` tells you what each output column means, which you'll need to explain the model later.

</details>

```python
# Check your answer
assert Xt_te.shape == (150, 7), f"2 numeric + 2 gender + 3 plan columns, got {Xt_te.shape}"
assert not np.isnan(Xt_te).any()
new_row = X_te.head(1).assign(plan="enterprise")
assert pre.transform(new_row).shape == (1, 7), "An unseen plan must not crash"
print("✓ Correct")
```

### 5. Handle the rare class

Train two logistic regressions on `pre`'s output: one default and one with `class_weight="balanced"`. Store each one's recall on the churned class in the test set as `recall_plain` and `recall_balanced`.

<details>
<summary>Solution</summary>

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score

plain = make_pipeline(pre, LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
balanced = make_pipeline(pre, LogisticRegression(max_iter=1000, class_weight="balanced")).fit(X_tr, y_tr)
recall_plain = recall_score(y_te, plain.predict(X_te))
recall_balanced = recall_score(y_te, balanced.predict(X_te))
round(recall_plain, 2), round(recall_balanced, 2)
```

**How it works**

- With only 12% positives, the default model can minimise its error by predicting "stays" for almost everyone, which gives a recall near zero.
- `class_weight="balanced"` makes each churned customer count about seven times as much in the loss, so the model starts flagging them.
- Higher recall costs precision: more loyal customers get flagged too. In this data churn is pure noise, so the balanced model's flags are guesses. Check that a model beats a baseline before trusting any recall number.

</details>

```python
# Check your answer
assert recall_balanced > recall_plain, "Balanced weights should catch more of the rare class"
print("✓ Correct")
```
