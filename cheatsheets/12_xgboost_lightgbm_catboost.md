# XGBoost / LightGBM / CatBoost Cheat Sheet

> Gradient-boosted trees win most tabular problems. All three libraries follow the scikit-learn API.

---

## Setup

```python
# pip install xgboost lightgbm catboost
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, root_mean_squared_error

X, y = make_classification(n_samples=5000, n_features=20, n_informative=10, random_state=42)
X = pd.DataFrame(X, columns=[f"f{i}" for i in range(20)])

# Three-way split: train, validation (for early stopping), test (final score only)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=42)
```

---

## How Boosting Works (one paragraph)

Each new tree is fitted to the errors (gradients) of the trees before it, and its output is added with a small weight (the learning rate). Many shallow trees and a small learning rate generalize best. Early stopping picks the number of trees for you by watching a validation set.

---

## Which One?

| | XGBoost | LightGBM | CatBoost | sklearn `HistGradientBoosting` |
|---|---------|----------|----------|------|
| Speed on large data | Fast | Fastest | Slower on CPU, fast on GPU | Fast |
| Categorical columns | Good (`enable_categorical`) | Good (`category` dtype) | Best (built in) | Good (≤ 255 levels) |
| Out-of-the-box quality | Good | Needs some tuning | Best defaults | Good |
| Missing values | Native | Native | Native | Native |
| Extra install | Yes | Yes | Yes | No |

Start with whichever you know. Switch to CatBoost when there are many categorical columns, and to LightGBM when data is very large.

---

## XGBoost

```python
xgb_model = xgb.XGBClassifier(
    n_estimators=2000,           # upper bound, early stopping picks the real number
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,               # rows per tree
    colsample_bytree=0.8,        # columns per tree
    early_stopping_rounds=100,
    eval_metric="auc",
    tree_method="hist",          # fast histogram algorithm (default)
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
xgb_model.best_iteration
roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1])
```

---

## LightGBM

```python
lgb_model = lgb.LGBMClassifier(
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=31,               # main complexity knob
    min_child_samples=20,        # minimum rows per leaf
    subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)
lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="auc",
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
)
lgb_model.best_iteration_
roc_auc_score(y_test, lgb_model.predict_proba(X_test)[:, 1])
```

---

## CatBoost

```python
cat_model = CatBoostClassifier(
    iterations=2000,
    learning_rate=0.05,
    depth=6,
    eval_metric="AUC",
    random_seed=42,
    verbose=0,
)
cat_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)
cat_model.get_best_iteration()
roc_auc_score(y_test, cat_model.predict_proba(X_test)[:, 1])
```

---

## Regression

```python
Xr, yr = make_regression(n_samples=3000, n_features=15, noise=15, random_state=0)
Xr_train, Xr_val, yr_train, yr_val = train_test_split(Xr, yr, test_size=0.2, random_state=0)

xgb_reg = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, early_stopping_rounds=100)
xgb_reg.fit(Xr_train, yr_train, eval_set=[(Xr_val, yr_val)], verbose=False)

lgb_reg = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.05, verbose=-1)
lgb_reg.fit(Xr_train, yr_train, eval_set=[(Xr_val, yr_val)], callbacks=[lgb.early_stopping(100, verbose=False)])

cat_reg = CatBoostRegressor(iterations=2000, learning_rate=0.05, verbose=0)
cat_reg.fit(Xr_train, yr_train, eval_set=(Xr_val, yr_val), early_stopping_rounds=100)

for name, m in [("xgb", xgb_reg), ("lgb", lgb_reg), ("cat", cat_reg)]:
    print(name, round(root_mean_squared_error(yr_val, m.predict(Xr_val)), 2))

# Other objectives
xgb.XGBRegressor(objective="reg:absoluteerror")         # MAE
lgb.LGBMRegressor(objective="quantile", alpha=0.9)      # 90th percentile prediction
lgb.LGBMRegressor(objective="tweedie")                  # many zeros + positive skew (insurance, sales)
```

---

## Multiclass

```python
Xm, ym = make_classification(n_samples=3000, n_features=10, n_informative=6, n_classes=4, random_state=1)
xgb.XGBClassifier(n_estimators=200).fit(Xm, ym).predict_proba(Xm[:2])        # objective is detected
lgb.LGBMClassifier(n_estimators=200, verbose=-1).fit(Xm, ym).predict(Xm[:2])
CatBoostClassifier(iterations=200, loss_function="MultiClass", verbose=0).fit(Xm, ym).predict(Xm[:2])
```

---

## Categorical Features

No one-hot encoding needed.

```python
rng = np.random.default_rng(0)
cat_df = pd.DataFrame({
    "city": rng.choice(["Delhi", "Pune", "Mumbai", "Jaipur"], 1000),
    "plan": rng.choice(["free", "basic", "pro"], 1000),
    "age":  rng.integers(18, 70, 1000),
})
labels = ((cat_df["plan"] == "pro") | (cat_df["age"] > 55)).astype(int)

# CatBoost: pass the column names, strings are fine
CatBoostClassifier(verbose=0, iterations=200).fit(cat_df, labels, cat_features=["city", "plan"])

# LightGBM / XGBoost: convert to pandas category dtype
cat_df2 = cat_df.astype({"city": "category", "plan": "category"})
lgb.LGBMClassifier(verbose=-1).fit(cat_df2, labels)
xgb.XGBClassifier(enable_categorical=True, tree_method="hist").fit(cat_df2, labels)
```

At prediction time the categories must match the training categories. Reuse the same dtype: `new.astype(cat_df2.dtypes.to_dict())`.

---

## Missing Values

All three learn which branch missing values should follow. Don't impute just for the booster.

```python
X_nan = X_train.copy()
X_nan.iloc[::10, 0] = np.nan
lgb.LGBMClassifier(verbose=-1).fit(X_nan, y_train)
```

---

## Class Imbalance

```python
ratio = (y_train == 0).sum() / (y_train == 1).sum()

xgb.XGBClassifier(scale_pos_weight=ratio)
lgb.LGBMClassifier(scale_pos_weight=ratio, verbose=-1)     # or class_weight="balanced"
CatBoostClassifier(auto_class_weights="Balanced", verbose=0)
```

Weighting changes the predicted probabilities. Tune the decision threshold afterwards (see the Model Evaluation sheet).

---

## Key Hyperparameters

| Concept | XGBoost | LightGBM | CatBoost | Typical range |
|---------|---------|----------|----------|---------------|
| Number of trees | `n_estimators` | `n_estimators` | `iterations` | Early stopping |
| Learning rate | `learning_rate` | `learning_rate` | `learning_rate` | 0.01 to 0.1 |
| Tree size | `max_depth` | `num_leaves` | `depth` | 4 to 10 / 15 to 255 / 4 to 10 |
| Min data per leaf | `min_child_weight` | `min_child_samples` | `min_data_in_leaf` | 1 to 100 |
| Row sampling | `subsample` | `subsample` (+ `subsample_freq=1`) | `subsample` | 0.6 to 1.0 |
| Column sampling | `colsample_bytree` | `colsample_bytree` | `rsm` | 0.5 to 1.0 |
| L2 regularization | `reg_lambda` | `reg_lambda` | `l2_leaf_reg` | 0 to 10 |
| L1 regularization | `reg_alpha` | `reg_alpha` | | 0 to 10 |

Tuning order: fix a learning rate of about 0.05 with early stopping, then tune tree size and min data per leaf, then the sampling ratios, then regularization. Lower the learning rate at the very end for a small extra gain.

---

## Cross-Validation & Tuning

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(5, shuffle=True, random_state=42)
cross_val_score(lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1),
                X_tmp, y_tmp, cv=cv, scoring="roc_auc").mean()
```

Optuna search (`pip install optuna`):

<!-- norun -->
```python
import optuna

def objective(trial):
    params = {
        "n_estimators": 2000,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        "verbose": -1,
    }
    m = lgb.LGBMClassifier(**params)
    m.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
study.best_params
```

---

## Feature Importance

```python
# Split counts: how often a feature is used (default for LightGBM, can mislead)
pd.Series(lgb_model.feature_importances_, index=X.columns).nlargest(5)

# Gain: how much a feature improves the loss (usually more meaningful)
pd.Series(lgb_model.booster_.feature_importance("gain"), index=X.columns).nlargest(5)
pd.Series(xgb_model.get_booster().get_score(importance_type="gain")).nlargest(5)
cat_model.get_feature_importance(prettified=True).head()
```

For explanations per prediction use SHAP (see the Model Evaluation sheet). All three are supported by `shap.TreeExplainer`.

---

## Monotonic Constraints

Force a feature to only push predictions up (or down). Useful for pricing, credit and anything that must make sense to a regulator.

```python
constraints = [1 if c == "f0" else 0 for c in X.columns]    # f0 can only increase the score
xgb.XGBClassifier(monotone_constraints=tuple(constraints)).fit(X_train, y_train)
lgb.LGBMClassifier(monotone_constraints=constraints, verbose=-1).fit(X_train, y_train)
```

---

## Save & Load

Use each library's own format. It is safer than pickle and works across versions.

```python
xgb_model.save_model("xgb_model.json")
xgb_loaded = xgb.XGBClassifier()
xgb_loaded.load_model("xgb_model.json")

lgb_model.booster_.save_model("lgb_model.txt")
lgb_booster = lgb.Booster(model_file="lgb_model.txt")
lgb_booster.predict(X_test)[:3]                    # probabilities

cat_model.save_model("cat_model.cbm")
cat_loaded = CatBoostClassifier().load_model("cat_model.cbm")
```

---

## Common Mistakes

- Early stopping on the test set. Use a separate validation set, or the score is optimistic.
- Fixed `n_estimators` without early stopping, so the model under- or over-fits.
- Too many `num_leaves` or too much `max_depth` on small data. Overfits fast.
- Scaling or one-hot encoding when the library already handles it.
- Trusting split-count importance. Prefer gain, permutation importance or SHAP.
- Category mismatch: string columns converted to `category` separately on train and test get different codes.
