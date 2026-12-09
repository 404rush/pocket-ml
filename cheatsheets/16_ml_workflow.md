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

---

## 6-7. Pipelines & Model Comparison

```python
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC

candidates = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "svm":      make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
    "forest":   RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "hgb":      HistGradientBoostingClassifier(random_state=42),
}
results = {name: cross_val_score(m, X_train, y_train, cv=cv, scoring=metric, n_jobs=-1)
           for name, m in candidates.items()}
pd.DataFrame(results).agg(["mean", "std"]).T.sort_values("mean", ascending=False)
```

Every preprocessing step lives inside the pipeline, so each CV fold fits it on its own training part.

---

## 8. Tune

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform

search = RandomizedSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    {"logisticregression__C": loguniform(1e-3, 1e2)},
    n_iter=25, cv=cv, scoring=metric, random_state=42, n_jobs=-1,
)
search.fit(X_train, y_train)
search.best_params_, round(search.best_score_, 4)
best_model = search.best_estimator_
```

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

Ask of the worst rows: wrong label? missing feature? a rare sub-group? Fix the data or add a feature, then go back to step 7.

---

## 10. Final Test (once)

```python
from sklearn.metrics import average_precision_score, classification_report

test_prob = best_model.predict_proba(X_test)[:, 1]
print(f"Test {metric}: {average_precision_score(y_test, test_prob):.4f}")
print(classification_report(y_test, (test_prob >= 0.5).astype(int), digits=3))
```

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
