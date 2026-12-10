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

**How it works**

- The three libraries install separately and all follow scikit-learn's `fit` / `predict` style.
- We make a 5,000-row classification dataset and split it **three** ways: training data to fit, a validation set for early stopping (choosing how many trees), and a test set used only for the final score.
- Early stopping on the test set would quietly tune the model to it, so the separate validation set is essential.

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

**How it works**

- `n_estimators=2000` is only an upper limit; early stopping decides the real number of trees.
- `learning_rate=0.05` makes each tree's contribution small, which needs more trees but usually generalises better. `max_depth` limits tree size.
- `subsample` and `colsample_bytree` give each tree a random 80% of rows and columns, adding randomness that reduces overfitting.
- `early_stopping_rounds=100` stops when the validation AUC hasn't improved for 100 trees, and `eval_set` names the validation data. `best_iteration` reports where it stopped.
- `tree_method="hist"` bins feature values first, which makes training much faster.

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
    eval_X=X_val, eval_y=y_val,
    eval_metric="auc",
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
)
lgb_model.best_iteration_
roc_auc_score(y_test, lgb_model.predict_proba(X_test)[:, 1])
```

**How it works**

- LightGBM grows trees leaf by leaf, so `num_leaves` (not depth) is its main complexity setting. `min_child_samples` stops leaves with too few rows.
- Row sampling needs both `subsample=0.8` and `subsample_freq=1`, otherwise it's ignored.
- `eval_X` and `eval_y` hold the validation data. They arrived in LightGBM 4.7; older versions use `eval_set=[(X_val, y_val)]`, which still works but is deprecated.
- Early stopping and logging are passed as callbacks; `log_evaluation(0)` keeps it quiet. `verbose=-1` hides LightGBM's warnings.
- `best_iteration_` gives the number of trees kept.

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

**How it works**

- CatBoost uses `iterations` for the number of trees and `depth` for tree depth; its trees are symmetric, which makes it robust with little tuning.
- Early stopping is passed to `fit` along with `eval_set`. `verbose=0` silences the per-tree log.
- Its defaults are often the best of the three without any tuning, especially with categorical columns.

---

## Regression

```python
Xr, yr = make_regression(n_samples=3000, n_features=15, noise=15, random_state=0)
Xr_train, Xr_val, yr_train, yr_val = train_test_split(Xr, yr, test_size=0.2, random_state=0)

xgb_reg = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, early_stopping_rounds=100)
xgb_reg.fit(Xr_train, yr_train, eval_set=[(Xr_val, yr_val)], verbose=False)

lgb_reg = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.05, verbose=-1)
lgb_reg.fit(Xr_train, yr_train, eval_X=Xr_val, eval_y=yr_val, callbacks=[lgb.early_stopping(100, verbose=False)])

cat_reg = CatBoostRegressor(iterations=2000, learning_rate=0.05, verbose=0)
cat_reg.fit(Xr_train, yr_train, eval_set=(Xr_val, yr_val), early_stopping_rounds=100)

for name, m in [("xgb", xgb_reg), ("lgb", lgb_reg), ("cat", cat_reg)]:
    print(name, round(root_mean_squared_error(yr_val, m.predict(Xr_val)), 2))

# Other objectives
xgb.XGBRegressor(objective="reg:absoluteerror")         # MAE
lgb.LGBMRegressor(objective="quantile", alpha=0.9)      # 90th percentile prediction
lgb.LGBMRegressor(objective="tweedie")                  # many zeros + positive skew (insurance, sales)
```

**How it works**

- The regression versions work the same way, with early stopping on a validation split, and are compared by RMSE.
- Changing the **objective** changes what the model predicts: `reg:absoluteerror` minimises absolute error, `quantile` with `alpha=0.9` predicts the 90th percentile (useful for upper estimates such as delivery times), and `tweedie` suits targets with many zeros and a long tail, like insurance claims.

---

## Multiclass

```python
Xm, ym = make_classification(n_samples=3000, n_features=10, n_informative=6, n_classes=4, random_state=1)
xgb.XGBClassifier(n_estimators=200).fit(Xm, ym).predict_proba(Xm[:2])        # objective is detected
lgb.LGBMClassifier(n_estimators=200, verbose=-1).fit(Xm, ym).predict(Xm[:2])
CatBoostClassifier(iterations=200, loss_function="MultiClass", verbose=0).fit(Xm, ym).predict(Xm[:2])
```

**How it works**

- With 4 classes, all three libraries detect the multiclass task from the labels. XGBoost and LightGBM pick the objective automatically; CatBoost is told with `loss_function="MultiClass"`.
- `predict_proba` returns one probability per class.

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

**How it works**

- The sample data has text categories (`city`, `plan`) and a number (`age`).
- CatBoost takes string columns directly when you name them in `cat_features`, and uses an ordered form of target encoding internally.
- LightGBM and XGBoost need the pandas `category` dtype; XGBoost also needs `enable_categorical=True`. They then split on groups of categories without one-hot encoding.
- At prediction time, new data must use the **same** categories in the same order, which `astype(cat_df2.dtypes.to_dict())` guarantees.

At prediction time the categories must match the training categories. Reuse the same dtype: `new.astype(cat_df2.dtypes.to_dict())`.

---

## Missing Values

All three learn which branch missing values should follow. Don't impute just for the booster.

```python
X_nan = X_train.copy()
X_nan.iloc[::10, 0] = np.nan
lgb.LGBMClassifier(verbose=-1).fit(X_nan, y_train)
```

**How it works**

- We blank out every 10th value of one feature and train without imputing.
- At each split, boosting learns which side missing values should go to, often making missingness itself informative. No imputer is needed.

---

## Class Imbalance

```python
ratio = (y_train == 0).sum() / (y_train == 1).sum()

xgb.XGBClassifier(scale_pos_weight=ratio)
lgb.LGBMClassifier(scale_pos_weight=ratio, verbose=-1)     # or class_weight="balanced"
CatBoostClassifier(auto_class_weights="Balanced", verbose=0)
```

**How it works**

- `ratio` is negatives divided by positives. Passing it as `scale_pos_weight` makes errors on the rare class count that many times more.
- LightGBM also accepts `class_weight="balanced"`, and CatBoost has `auto_class_weights="Balanced"`.
- Weighting shifts predicted probabilities upwards, so re-tune the decision threshold afterwards.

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

**How it works**

- `cross_val_score` works with these models like any scikit-learn estimator. The 300 trees here are fixed, since early stopping needs a separate validation set inside each fold.
- Cross-validation gives a more trustworthy estimate than one split before you commit to settings.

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
    m.fit(X_train, y_train, eval_X=X_val, eval_y=y_val, callbacks=[lgb.early_stopping(100, verbose=False)])
    return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
study.best_params
```

**How it works**

- **Optuna** searches settings intelligently, learning from earlier trials which areas look promising.
- The `objective` function receives a `trial`, asks it for values (`suggest_float`, `suggest_int`, with `log=True` for ranges spanning orders of magnitude), trains with early stopping and returns the validation score.
- `create_study(direction="maximize")` and `optimize(..., n_trials=50)` run the search; `best_params` holds the winner. Refit with those settings and check once on the test set.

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

**How it works**

- "Split" importance counts how often a feature is used to split, which favours features with many distinct values.
- "Gain" importance sums how much each feature improved the loss, usually a better guide. LightGBM, XGBoost and CatBoost each expose it slightly differently, as shown.
- For explanations you can defend, use permutation importance or SHAP (Model Evaluation sheet).

For explanations per prediction use SHAP (see the Model Evaluation sheet). All three are supported by `shap.TreeExplainer`.

---

## Monotonic Constraints

Force a feature to only push predictions up (or down). Useful for pricing, credit and anything that must make sense to a regulator.

```python
constraints = [1 if c == "f0" else 0 for c in X.columns]    # f0 can only increase the score
xgb.XGBClassifier(monotone_constraints=tuple(constraints)).fit(X_train, y_train)
lgb.LGBMClassifier(monotone_constraints=constraints, verbose=-1).fit(X_train, y_train)
```

**How it works**

- The list has one entry per feature: `1` forces predictions to only go up as that feature increases, `-1` only down, `0` no constraint.
- Constraining `f0` here guarantees, for example, that a higher income never lowers a credit score, which regulators and users expect. It can cost a little accuracy, but makes the model's behaviour predictable.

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

**How it works**

- Each library has its own native format: XGBoost uses JSON, LightGBM saves its booster as a text file and CatBoost uses `.cbm`.
- Native formats load across library versions and other languages more reliably than pickle.
- Loading a LightGBM `Booster` and calling `predict` returns probabilities directly for binary models.

---

## Common Mistakes

- Early stopping on the test set. Use a separate validation set, or the score is optimistic.
- Fixed `n_estimators` without early stopping, so the model under- or over-fits.
- Too many `num_leaves` or too much `max_depth` on small data. Overfits fast.
- Scaling or one-hot encoding when the library already handles it.
- Trusting split-count importance. Prefer gain, permutation importance or SHAP.
- Category mismatch: string columns converted to `category` separately on train and test get different codes.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It builds a loan-default table with numeric and categorical columns, missing values and a rare positive class.

```python
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ex_rng = np.random.default_rng(12)
m = 3000
loans = pd.DataFrame({
    "income":      ex_rng.lognormal(10.6, 0.5, m),
    "debt_ratio":  ex_rng.beta(2, 5, m),
    "age":         ex_rng.integers(21, 70, m).astype(float),
    "late_pays":   ex_rng.poisson(0.6, m),
    "purpose":     ex_rng.choice(["car", "home", "education", "business", "other"], m),
    "noise":       ex_rng.normal(size=m),
})
loans.loc[ex_rng.choice(m, 300, replace=False), "income"] = np.nan
logit = -4.2 + 6.0 * loans["debt_ratio"] + 1.0 * loans["late_pays"] - 0.4 * np.log(loans["income"].fillna(40_000) / 40_000) \
        + loans["purpose"].map({"business": 0.9, "education": 0.4}).fillna(0)
loans["default"] = (ex_rng.random(m) < 1 / (1 + np.exp(-logit))).astype(int)
loans["purpose"] = loans["purpose"].astype("category")

lX, ly = loans.drop(columns="default"), loans["default"]
lX_tmp, lX_te, ly_tmp, ly_te = train_test_split(lX, ly, test_size=0.2, stratify=ly, random_state=0)
lX_tr, lX_val, ly_tr, ly_val = train_test_split(lX_tmp, ly_tmp, test_size=0.2, stratify=ly_tmp, random_state=0)
ly.mean().round(3)
```

**How it works**

- Default risk rises with `debt_ratio`, `late_pays` and two loan purposes, and falls with income. `noise` has no effect, so a good importance ranking should put it last.
- 10% of incomes are missing, and `purpose` is a pandas `category` column, which both libraries can use directly.
- The data is split into train, validation (for early stopping) and test.

### 1. XGBoost with early stopping

Train an `XGBClassifier` with up to 2,000 trees, `learning_rate=0.05`, native categorical support, and early stopping after 50 rounds without improvement in validation log loss. Store the model as `xgb_model`, its best iteration as `best_iter` and its test AUC as `xgb_auc`.

<details>
<summary>Solution</summary>

```python
xgb_model = xgb.XGBClassifier(
    n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
    enable_categorical=True, tree_method="hist", early_stopping_rounds=50, eval_metric="logloss",
    random_state=0,
)
xgb_model.fit(lX_tr, ly_tr, eval_set=[(lX_val, ly_val)], verbose=False)
best_iter = xgb_model.best_iteration
xgb_auc = roc_auc_score(ly_te, xgb_model.predict_proba(lX_te)[:, 1])
best_iter, round(xgb_auc, 3)
```

**How it works**

- Early stopping watches the validation loss after every tree and stops when it hasn't improved for 50 rounds, so you set `n_estimators` high and let the data decide.
- `enable_categorical=True` lets XGBoost split on the `purpose` categories directly, no one-hot encoding needed. Missing incomes are handled too: each split learns which side missing values should go.
- Predictions automatically use the best iteration, not the last tree trained.

</details>

```python
# Check your answer
assert best_iter < 1999, "Early stopping should stop well before 2,000 trees"
assert xgb_auc > 0.7, f"Expected a test AUC above 0.7, got {xgb_auc:.3f}"
print("✓ Correct")
```

### 2. The same with LightGBM

Train an `LGBMClassifier` with the same idea (up to 2,000 trees, learning rate 0.05, early stopping after 50 rounds on the validation set, `verbose=-1`). Store it as `lgb_model` and its test AUC as `lgb_auc`.

<details>
<summary>Solution</summary>

```python
lgb_model = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=15, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
lgb_model.fit(lX_tr, ly_tr, eval_X=lX_val, eval_y=ly_val, callbacks=[lgb.early_stopping(50, verbose=False)])
lgb_auc = roc_auc_score(ly_te, lgb_model.predict_proba(lX_te)[:, 1])
lgb_model.best_iteration_, round(lgb_auc, 3)
```

**How it works**

- LightGBM treats pandas `category` columns as categorical automatically.
- It grows trees leaf by leaf, so `num_leaves` is its main complexity setting, where XGBoost uses `max_depth`.
- `subsample` only takes effect with `subsample_freq` set, a common surprise. Since LightGBM 4.7, validation data goes in `eval_X` and `eval_y` (`eval_set` still works but is deprecated).
- On a table this size the two libraries usually land within a point of each other. Pick one and spend your time on features.

</details>

```python
# Check your answer
assert lgb_model.best_iteration_ < 2000 and lgb_auc > 0.7
assert abs(lgb_auc - xgb_auc) < 0.05, "The two libraries should score similarly"
print("✓ Correct")
```

### 3. Weight the rare class

Compute `spw`, the ratio of negative to positive training examples, then train a second XGBoost model `xgb_weighted` with `scale_pos_weight=spw` (otherwise as in exercise 1). Store the recall at threshold 0.5 for both models as `recall_plain` and `recall_weighted`.

<details>
<summary>Solution</summary>

```python
from sklearn.metrics import recall_score

spw = (ly_tr == 0).sum() / (ly_tr == 1).sum()
xgb_weighted = xgb.XGBClassifier(**{**xgb_model.get_params(), "scale_pos_weight": spw})
xgb_weighted.fit(lX_tr, ly_tr, eval_set=[(lX_val, ly_val)], verbose=False)
recall_plain = recall_score(ly_te, xgb_model.predict(lX_te))
recall_weighted = recall_score(ly_te, xgb_weighted.predict(lX_te))
round(spw, 2), round(recall_plain, 3), round(recall_weighted, 3)
```

**How it works**

- `scale_pos_weight` multiplies the loss of every positive example, so the model pays more attention to defaults. The negative-to-positive ratio is the usual starting value.
- It shifts the predicted probabilities upwards, so far more cases cross 0.5 and recall rises.
- The probabilities are no longer calibrated after weighting. If you need real probabilities, train unweighted and move the threshold instead (see the Model Evaluation sheet).

</details>

```python
# Check your answer
assert np.isclose(spw, (ly_tr == 0).sum() / ly_tr.sum())
assert recall_weighted > recall_plain + 0.2, "Weighting should raise recall a lot at the 0.5 threshold"
print("✓ Correct")
```

### 4. Which features drive the model?

Store `xgb_model`'s gain-based feature importance as a Series `gain`, sorted from highest to lowest and normalised to sum to 1.

<details>
<summary>Solution</summary>

```python
gain = pd.Series(xgb_model.get_booster().get_score(importance_type="gain"))
gain = (gain / gain.sum()).sort_values(ascending=False)
gain.round(3)
```

**How it works**

- Gain is the average improvement in the loss each time a feature is used for a split. It reflects how useful a feature is, where "weight" (split counts) favours features with many possible split points.
- `noise` should be at or near the bottom. If a feature you know is random ranks high, the model is overfitting.
- Importance shows what the model uses, not what causes the outcome. For per-prediction explanations, use SHAP (see Model Evaluation).

</details>

```python
# Check your answer
assert np.isclose(gain.sum(), 1) and gain.is_monotonic_decreasing
assert gain.index[0] in {"debt_ratio", "late_pays"}, f"The strongest drivers should rank first, got {gain.index[0]}"
assert gain.get("noise", 0) < gain.get("debt_ratio", 0) / 3, "noise should matter far less than debt_ratio"
print("✓ Correct")
```

### 5. Force a sensible direction

Lenders need risk to never go down as `debt_ratio` rises. Train `xgb_mono`, a copy of the exercise 1 model with a monotonic increasing constraint on `debt_ratio`. Then check it: for one test row, predict across `debt_ratio` values from 0 to 1 and store the predictions in `curve`.

<details>
<summary>Solution</summary>

```python
constraints = {"debt_ratio": 1}                    # 1 = increasing, -1 = decreasing
xgb_mono = xgb.XGBClassifier(**{**xgb_model.get_params(), "monotone_constraints": constraints})
xgb_mono.fit(lX_tr, ly_tr, eval_set=[(lX_val, ly_val)], verbose=False)

grid = lX_te.iloc[[0] * 21].copy()
grid["debt_ratio"] = np.linspace(0, 1, 21)
curve = xgb_mono.predict_proba(grid)[:, 1]
curve.round(3)
```

**How it works**

- A monotonic constraint stops the trees from making any split where more debt would mean less predicted risk. Noise can otherwise produce small wiggles that a regulator or customer would rightly question.
- Repeating one row 21 times and changing only `debt_ratio` traces how the prediction responds to that one feature, a single-row partial dependence plot.
- Constraints usually cost little accuracy when they match how the world works, and they make the model safer when it meets unusual inputs.

</details>

```python
# Check your answer
assert np.all(np.diff(curve) >= -1e-9), "Predictions must never fall as debt_ratio rises"
assert curve[-1] > curve[0], "Risk should rise across the range"
print("✓ Correct")
```
