# ML Project Workflow Cheat Sheet

> The end-to-end path from a question to a saved, evaluated model, with the checks that keep results honest. Each step links to the sheet with the details.

---

## The Workflow at a Glance

1. **Frame** the problem: what is predicted, for whom, and how success is measured.
2. **Get and audit** the data (Pandas, SQL).
3. **Split** before touching anything else, in a way that matches how the model will be used.
4. **Baseline**: a dummy model and one simple model.
5. **Explore** the training data only (Matplotlib & Seaborn, Statistics).
6. **Preprocess and engineer features** inside a pipeline (Preprocessing, Feature Engineering).
7. **Try a few model families** with cross-validation (Scikit-learn, Boosting).
8. **Tune** the best one or two.
9. **Analyse errors**, iterate on features and data.
10. **Evaluate once** on the untouched test set (Model Evaluation).
11. **Refit, save, document** and monitor.

---

## 1. Frame the Problem

| Question | Examples |
|----------|----------|
| What is the target, exactly? | "Churn = no purchase in the next 60 days" |
| What type of task? | Binary / multiclass classification, regression, ranking, forecasting, clustering |
| What happens with a prediction? | Send a discount, flag for review, set a price |
| What does each kind of error cost? | Missed churner = lost ₹5,000; wasted discount = ₹200 |
| What is known at prediction time? | Only data from before the prediction moment |
| What would "good enough" look like? | Beats the current rule by 10% recall at the same precision |

The cost of errors decides the metric (see Model Evaluation). What is known at prediction time decides which features are allowed.

---

## 2-3. Data & Splitting

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)          # ships with sklearn, no download
X, y = data.data, data.target                     # 1 = benign, 0 = malignant
X.shape, y.value_counts(normalize=True).round(3).to_dict()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
```

**How it works**

- `load_breast_cancer` is a real medical dataset bundled with scikit-learn: 569 tumours, 30 measurements each, labelled benign (1) or malignant (0). It needs no download.
- `as_frame=True` returns pandas objects with column names. `value_counts(normalize=True)` shows the class balance, which affects the choice of metric.
- The 80/20 stratified split happens **before** anything else, and the test set isn't touched again until step 10.

| Data looks like | Split with |
|-----------------|-----------|
| Independent rows | Random split, `stratify=y` for classification |
| Several rows per person / device / store | `GroupShuffleSplit`, `GroupKFold` (a group never spans train and test) |
| Ordered in time, predicting the future | Time-based cut-off, `TimeSeriesSplit` |
| Very small dataset | Cross-validation only, or nested CV, instead of a single test split |

Lock the test set away. Every decision from here on uses training data (and cross-validation) only.

---

## 4. Baselines

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
metric = "average_precision"                       # chosen in step 1

def cv_score(model):
    s = cross_val_score(model, X_train, y_train, cv=cv, scoring=metric, n_jobs=-1)
    return f"{s.mean():.4f} ± {s.std():.4f}"

print("dummy   ", cv_score(DummyClassifier(strategy="prior")))
print("logistic", cv_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))))
```

**How it works**

- One `StratifiedKFold` object is created and reused, so every model is scored on identical folds.
- `metric = "average_precision"` (PR-AUC) records the decision made in step 1, so the same metric is used everywhere.
- `cv_score` is a small helper that cross-validates any model and returns the mean and spread as text.
- The dummy model sets the floor, and scaled logistic regression is a strong simple baseline that more complex models must beat.

---

## 5. Explore (training data only)

```python
train = X_train.assign(target=y_train)
train.describe().T[["mean", "std", "min", "max"]].head()
train.isna().sum().sum()                                     # missing values
corr_with_target = train.corr()["target"].drop("target").sort_values()
corr_with_target.head(3), corr_with_target.tail(3)           # strongest linear signals

# Suspiciously perfect predictors are a leakage red flag
from sklearn.tree import DecisionTreeClassifier
single = {c: cross_val_score(DecisionTreeClassifier(max_depth=2), X_train[[c]], y_train, cv=3).mean()
          for c in X_train.columns}
pd.Series(single).sort_values(ascending=False).head(3)
```

**How it works**

- Exploration uses training data only: summary statistics, missing values and each feature's correlation with the target, sorted to show the strongest positive and negative signals.
- The leakage check trains a depth-2 tree on **one feature at a time**. A single feature scoring almost perfectly usually means it secretly contains the answer (an ID, a date or a post-outcome measurement), and needs explaining before you continue.

---

## 6-7. Pipelines & Model Comparison

```python
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC

candidates = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "svm":      make_pipeline(StandardScaler(), SVC(random_state=42)),
    "forest":   RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "hgb":      HistGradientBoostingClassifier(random_state=42),
}
results = {name: cross_val_score(m, X_train, y_train, cv=cv, scoring=metric, n_jobs=-1)
           for name, m in candidates.items()}
pd.DataFrame(results).agg(["mean", "std"]).T.sort_values("mean", ascending=False)
```

**How it works**

- Four model families are compared on the same folds: a linear model, an SVM, a random forest and gradient boosting. Models that need scaled inputs are wrapped in pipelines.
- The result table, sorted by mean score, shows which family suits this data. Choose by mean, but compare the gaps with the standard deviations before calling a winner.

Every preprocessing step lives inside the pipeline, so each CV fold fits it on its own training part.

---

## 8. Tune

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform

search = RandomizedSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    {"logisticregression__alpha": loguniform(1e-2, 1e3)},
    n_iter=25, cv=cv, scoring=metric, random_state=42, n_jobs=-1,
)
search.fit(X_train, y_train)
search.best_params_, round(search.best_score_, 4)
best_model = search.best_estimator_
```

**How it works**

- Tuning only the strength of regularisation (`alpha`) for the best model family. `loguniform(1e-2, 1e3)` samples values spread evenly across orders of magnitude.
- `RandomizedSearchCV` tries 25 values with the same folds and metric, and `best_estimator_` is the pipeline refitted on all training data with the best setting.

If tuning gains are smaller than the CV standard deviation, they are probably noise. Prefer better features over more tuning.

---

## 9. Error Analysis

```python
from sklearn.model_selection import cross_val_predict

oof_prob = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
errors = X_train.assign(target=y_train, prob=oof_prob, error=np.abs(y_train - oof_prob))
worst = errors.sort_values("error", ascending=False).head(10)     # inspect these rows by hand

# Is the model worse for some segment?
errors["size_band"] = pd.qcut(errors["mean radius"], 3, labels=["small", "medium", "large"])
errors.groupby("size_band", observed=True)["error"].mean()
```

**How it works**

- `cross_val_predict` gives an out-of-fold probability for every training row, so errors are measured on predictions the model didn't train on.
- `error` is the gap between the true label and the predicted probability; sorting by it lists the worst mistakes to inspect by hand.
- Splitting `mean radius` into three bands and averaging the error per band checks whether the model is weaker for some kinds of cases, a basic fairness and robustness check.

Ask of the worst rows: wrong label? missing feature? a rare sub-group? Fix the data or add a feature, then go back to step 7.

---

## 10. Final Test (once)

```python
from sklearn.metrics import average_precision_score, classification_report

test_prob = best_model.predict_proba(X_test)[:, 1]
print(f"Test {metric}: {average_precision_score(y_test, test_prob):.4f}")
print(classification_report(y_test, (test_prob >= 0.5).astype(int), digits=3))
```

**How it works**

- This is the first and only time the test set is used. The PR-AUC on the test set should be close to the cross-validated score.
- `classification_report` at a 0.5 threshold adds precision and recall per class, which is how most stakeholders will read the result.

If the test score is far below the CV score, something leaked during development or the test data differs from training data. Investigate rather than re-tuning on the test set.

---

## 11. Refit, Save & Serve

```python
import joblib, json, sklearn
from datetime import datetime, timezone

final_model = search.best_estimator_.fit(X, y)          # refit on all labelled data
joblib.dump(final_model, "model.joblib")

metadata = {
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sklearn_version": sklearn.__version__,
    "features": list(X.columns),
    "cv_metric": metric,
    "cv_score": round(float(search.best_score_), 4),
    "threshold": 0.5,
}
with open("model_meta.json", "w") as f:
    json.dump(metadata, f, indent=2)

def predict(records: list[dict]) -> list[float]:
    model = joblib.load("model.joblib")
    frame = pd.DataFrame(records)[metadata["features"]]   # same columns, same order
    return model.predict_proba(frame)[:, 1].round(4).tolist()

predict(X_test.head(2).to_dict(orient="records"))
```

**How it works**

- Refitting on **all** labelled data (train and test) gives the final model the most information; its expected performance is the estimate you already measured.
- The metadata file records when it was trained, the library version, the exact feature list, the metric, the score and the threshold, everything needed to use and audit it later.
- `predict` shows how a service would use it: load the model, build a DataFrame with the features in the saved order, and return rounded probabilities. The Deploying Models sheet turns this into an API.

What to write down (a "model card"): the target definition, training data dates, features, metric and score with its spread, the threshold and why, known weak segments, and the library versions.

---

## Leakage Checklist

- [ ] The split happened before any fitting, imputation, scaling, encoding or resampling.
- [ ] All preprocessing is inside a `Pipeline` used in cross-validation.
- [ ] No feature is computed from the target, or from events after the prediction moment.
- [ ] Rows from the same entity (user, patient, store) are not on both sides of a split.
- [ ] Time-ordered data is split by time; rolling and lag features use `shift(1)`.
- [ ] Duplicates and near-duplicates don't appear in both train and test.
- [ ] The threshold and hyperparameters were chosen without looking at the test set.
- [ ] A single feature that scores almost perfectly on its own has been explained.

---

## Debugging Guide

| Symptom | Likely cause | Try |
|---------|-------------|-----|
| Train and validation both poor | Underfitting, weak features | More flexible model, better features, less regularization |
| Train great, validation poor | Overfitting | Regularization, simpler model, more data, early stopping |
| Validation great, test or production poor | Leakage or distribution shift | Leakage checklist, compare feature distributions |
| Scores swing a lot between folds | Small or heterogeneous data | More folds, repeated CV, report the spread |
| Accuracy high, but positives are never caught | Class imbalance, wrong metric | PR-AUC / F1, class weights, threshold tuning |
| Model barely beats the dummy | No signal in the features, or a bug | Check labels, joins and feature alignment |
| Neural net loss is NaN | Learning rate too high, unscaled inputs, log(0) | Lower LR, scale inputs, gradient clipping |
| Neural net loss doesn't move | LR too low, wrong loss / output pairing, dead ReLUs | Overfit one small batch first to confirm the setup |

---

## Reproducibility

```python
import random, sys, platform
SEED = 42
random.seed(SEED); np.random.seed(SEED)          # plus random_state=SEED in every sklearn object
print(sys.version.split()[0], platform.system(), np.__version__, pd.__version__, sklearn.__version__)
```

**How it works**

- One seed is set for Python and NumPy; scikit-learn objects take it through `random_state=SEED`.
- Printing Python, OS and library versions alongside results makes it possible to reproduce them later or explain why numbers changed.

- Pin versions in `requirements.txt` (`pip freeze > requirements.txt`).
- Keep raw data read-only; write cleaned data to a new file.
- Track experiments (params, metrics, data version) in a table, or with MLflow or Weights & Biases.

---

## Which Sheet Next?

| You want to | Read |
|-------------|------|
| Load, filter, join, reshape data | Pandas, SQL |
| Fix messy strings | Regex |
| Understand distributions and test hypotheses | Statistics |
| Clean, impute, encode, scale | Data Preprocessing |
| Invent better inputs | Feature Engineering |
| Train classic models, pipelines, CV | Scikit-learn |
| Win on tabular data | XGBoost / LightGBM / CatBoost |
| Choose metrics, thresholds, explain models | Model Evaluation |
| Forecast | Time Series |
| Work with text | NLP & Text |
| Train neural networks | Keras, PyTorch |

---

## Common Mistakes

- Choosing the metric after seeing the results. Decide it in step 1, from the cost of each kind of error.
- Tuning for hours before checking that the model beats a dummy baseline.
- Looking at the test set more than once. Every extra look turns it into a validation set.
- Reporting one score without its spread across folds, so noise looks like improvement.
- Saving the model but not the feature list, threshold and library versions it needs to make the same predictions later.

---

## Exercises

Try each one yourself before opening the solution. Exercises with code have a check block that prints ✓ when your answer is right. Run this block first. It loads a real dataset that ships with scikit-learn: 569 breast tumour measurements labelled malignant or benign.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

bc = load_breast_cancer(as_frame=True)
bc_X, bc_y = bc.data, bc.target          # target: 1 = benign, 0 = malignant
bc_y.value_counts()
```

**How it works**

- `load_breast_cancer` is bundled with scikit-learn, so it works offline. `as_frame=True` returns pandas objects with column names.
- 357 tumours are benign and 212 malignant, so a model has to beat 63% accuracy just to beat guessing "benign" every time.

### 1. Split three ways

Split `bc_X, bc_y` into 60% train, 20% validation and 20% test, stratified, with `random_state=0`. Name the results `X_train, X_val, X_test, y_train, y_val, y_test`.

<details>
<summary>Solution</summary>

```python
from sklearn.model_selection import train_test_split

X_tmp, X_test, y_tmp, y_test = train_test_split(bc_X, bc_y, test_size=0.2, stratify=bc_y, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=0)
len(X_train), len(X_val), len(X_test)
```

**How it works**

- The first split sets aside 20% as the test set, which you touch once at the very end.
- The second split takes 25% of the remaining 80%, which is 20% of the whole, as validation for choosing models and thresholds.
- Stratifying both times keeps the benign/malignant ratio the same in all three parts.

</details>

```python
# Check your answer
assert (len(X_train), len(X_val), len(X_test)) == (341, 114, 114), "Expected 341 / 114 / 114 rows"
assert abs(y_test.mean() - bc_y.mean()) < 0.01 and abs(y_val.mean() - bc_y.mean()) < 0.01, "Stratify both splits"
print("✓ Correct")
```

### 2. Beat the baseline

Fit a `DummyClassifier(strategy="most_frequent")` and a scaled logistic regression on the training set. Store their validation accuracies in `baseline_acc` and `model_acc`.

<details>
<summary>Solution</summary>

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
baseline_acc = baseline.score(X_val, y_val)
model_acc = model.score(X_val, y_val)
round(baseline_acc, 3), round(model_acc, 3)
```

**How it works**

- The dummy model always predicts the most common class. Its accuracy is the floor any real model has to clear.
- A model at 95% sounds impressive until you see the baseline is already 63%. Report both numbers side by side.
- Fitting on train and scoring on validation keeps the test set untouched for the final check.

</details>

```python
# Check your answer
assert np.isclose(baseline_acc, y_val.value_counts(normalize=True).max()), "The baseline should score the majority-class share"
assert model_acc > 0.93 and model_acc > baseline_acc + 0.25
print("✓ Correct")
```

### 3. Find the leak

This code reports a cross-validated accuracy, but the number is too optimistic. Explain why, and write a corrected version that stores the 5-fold scores in `cv_scores`.

```text
scaled = StandardScaler().fit_transform(bc_X)
selected = SelectKBest(k=5).fit_transform(scaled, bc_y)
cross_val_score(LogisticRegression(max_iter=1000), selected, bc_y, cv=5)
```

<details>
<summary>Solution</summary>

```python
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import cross_val_score

leak_free = make_pipeline(StandardScaler(), SelectKBest(k=5), LogisticRegression(max_iter=1000))
cv_scores = cross_val_score(leak_free, bc_X, bc_y, cv=5)
cv_scores.mean().round(3)
```

**How it works**

- In the original code, the scaler and especially `SelectKBest` saw every row, including the rows each fold later uses for scoring. Feature selection picked the 5 features that best fit those very rows, so the score is inflated.
- Putting every step inside the pipeline means `cross_val_score` refits scaling and selection on each training fold only.
- The rule: anything that learns from data (scalers, imputers, encoders, selectors, resamplers) belongs inside the pipeline.

</details>

```python
# Check your answer
assert len(cv_scores) == 5 and 0.85 < cv_scores.mean() < 1.0
print("✓ Correct")
```

### 4. Where does the model fail?

Using `model` from exercise 2, add a column `size` to the validation set that labels each tumour `"small"`, `"medium"` or `"large"` by thirds of `mean area` (`pd.qcut`). Store the accuracy for each size group as a Series `acc_by_size`.

<details>
<summary>Solution</summary>

```python
val = X_val.copy()
val["size"] = pd.qcut(val["mean area"], 3, labels=["small", "medium", "large"])
val["correct"] = model.predict(X_val) == y_val
acc_by_size = val.groupby("size", observed=True)["correct"].mean()
acc_by_size.round(3)
```

**How it works**

- Overall accuracy hides where the mistakes are. Splitting the validation set into slices shows whether errors pile up in one group.
- `pd.qcut` makes three groups with the same number of tumours each, so no slice is too small to trust.
- If one slice is clearly worse, that's where to look for better features, more data, or a separate threshold.

</details>

```python
# Check your answer
assert list(acc_by_size.index) == ["small", "medium", "large"] and len(acc_by_size) == 3
assert np.isclose((acc_by_size * val["size"].value_counts().reindex(acc_by_size.index)).sum() / len(val), model_acc), \
    "The group accuracies, weighted by group size, should add back up to the overall accuracy"
print("✓ Correct")
```

### 5. Pick the metric before you train

For each project, choose the main metric and say why. (a) Screening scans for a disease where a missed case is very costly. (b) Flagging transactions for a fraud team that can review 200 a day. (c) Forecasting daily orders for a warehouse that plans staff.

<details>
<summary>Answer</summary>

- (a) Recall on the positive class, at a threshold chosen so recall meets the clinical target, then the best precision possible at that recall. Missing a sick patient costs far more than an extra follow-up test.
- (b) Precision in the top 200 (precision at k). The team can only review 200 cases, so what matters is how many of those 200 are real fraud. PR AUC is a good summary while you develop.
- (c) MAE in orders per day, because the planners think in "about how many orders off are we?" Avoid MAPE if some days have very few orders, since it explodes when the true value is near zero.

</details>
