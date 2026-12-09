# Model Evaluation Cheat Sheet

> Pick the metric that matches the real cost of mistakes, then measure it honestly.

---

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=2000, n_features=10, n_informative=6,
                           weights=[0.85, 0.15], random_state=42)
X = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_train, y_train)
y_pred = model.predict(X_test)                 # hard labels (threshold 0.5)
y_prob = model.predict_proba(X_test)[:, 1]     # probability of the positive class
class_names = ["negative", "positive"]
```

---

## The Confusion Matrix

|  | Predicted 0 | Predicted 1 |
|--|:--:|:--:|
| **Actual 0** | TN | FP (Type I error) |
| **Actual 1** | FN (Type II error) | TP |

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()                    # binary only
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="true")   # row percentages
```

---

## Classification Metrics

```python
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, fbeta_score, roc_auc_score,
                             average_precision_score, log_loss, brier_score_loss,
                             matthews_corrcoef, classification_report)

print(f"Accuracy:          {accuracy_score(y_test, y_pred):.3f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_test, y_pred):.3f}")
print(f"Precision:         {precision_score(y_test, y_pred):.3f}")
print(f"Recall:            {recall_score(y_test, y_pred):.3f}")
print(f"F1:                {f1_score(y_test, y_pred):.3f}")
print(f"F2 (recall x2):    {fbeta_score(y_test, y_pred, beta=2):.3f}")
print(f"MCC:               {matthews_corrcoef(y_test, y_pred):.3f}")
print(f"ROC-AUC:           {roc_auc_score(y_test, y_prob):.3f}")
print(f"PR-AUC (AP):       {average_precision_score(y_test, y_prob):.3f}")
print(f"Log loss:          {log_loss(y_test, y_prob):.3f}")
print(f"Brier score:       {brier_score_loss(y_test, y_prob):.3f}")

print(classification_report(y_test, y_pred, target_names=class_names, digits=3))
```

| Metric | Formula | Answers |
|--------|---------|---------|
| Accuracy | (TP + TN) / all | How often is it right? Misleading when classes are imbalanced |
| Precision | TP / (TP + FP) | When it says positive, how often is it right? |
| Recall (sensitivity, TPR) | TP / (TP + FN) | What share of real positives does it catch? |
| Specificity (TNR) | TN / (TN + FP) | What share of real negatives does it clear? |
| F1 | 2·P·R / (P + R) | Balance of precision and recall |
| ROC-AUC | Area under TPR vs FPR | How well does it rank positives above negatives? |
| PR-AUC / AP | Area under precision vs recall | Ranking quality focused on the rare positive class |
| Log loss | −mean(y·log p + (1−y)·log(1−p)) | Are the probabilities good? Punishes confident mistakes |

---

## Which Metric When?

| Situation | Use |
|-----------|-----|
| Balanced classes, equal error costs | Accuracy, F1 |
| False positives are expensive (spam filter deleting real mail) | Precision |
| False negatives are expensive (missing a disease or a fraud) | Recall, F2 |
| Imbalanced classes | PR-AUC, F1, balanced accuracy, MCC |
| Comparing models independent of threshold | ROC-AUC (or PR-AUC when positives are rare) |
| You will use the probabilities (pricing, risk scores) | Log loss, Brier score, calibration curve |
| Business cost per error is known | Expected cost at the chosen threshold |

PR-AUC's baseline is the positive rate (here about 0.15), while ROC-AUC's baseline is always 0.5. That is why ROC-AUC can look great on heavily imbalanced data while precision is poor.

---

## ROC & Precision-Recall Curves

```python
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax1, plot_chance_level=True)
PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=ax2, plot_chance_level=True)
ax1.set_title("ROC curve"); ax2.set_title("Precision-recall curve")
fig.tight_layout()

# Compare several models on one plot
lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
ax = plt.gca()
RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name="Random forest")
RocCurveDisplay.from_estimator(lr, X_test, y_test, ax=ax, name="Logistic regression")
```

---

## Choosing a Threshold

The default 0.5 is rarely the best cut-off. Pick it on **validation data or with cross-validation**, never on the test set.

```python
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import TunedThresholdClassifierCV, cross_val_predict

# Option 1: let sklearn tune it with internal cross-validation (sklearn 1.5+)
tuned = TunedThresholdClassifierCV(
    RandomForestClassifier(n_estimators=200, random_state=42), scoring="f1", cv=5,
).fit(X_train, y_train)
tuned.best_threshold_
f1_score(y_test, tuned.predict(X_test))

# Option 2: out-of-fold probabilities on training data, then search
oof = cross_val_predict(RandomForestClassifier(n_estimators=200, random_state=42),
                        X_train, y_train, cv=5, method="predict_proba")[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
best_t = thr[np.argmax(f1s)]

# Highest-recall threshold that still keeps precision >= 0.8
ok = prec[:-1] >= 0.8
t_prec80 = thr[ok][np.argmax(rec[:-1][ok])] if ok.any() else 0.5

# Cost-based: a missed positive costs 10, a false alarm costs 1
costs = [(10 * ((oof < t) & (y_train == 1)).sum() + ((oof >= t) & (y_train == 0)).sum(), t)
         for t in np.linspace(0.05, 0.95, 91)]
t_cost = min(costs)[1]

y_pred_custom = (y_prob >= best_t).astype(int)     # apply to test once, at the end
```

---

## Multiclass Metrics

```python
from sklearn.datasets import make_classification

Xm, ym = make_classification(n_samples=1500, n_features=10, n_informative=6, n_classes=3, random_state=0)
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, stratify=ym, random_state=0)
mc = RandomForestClassifier(random_state=0).fit(Xm_tr, ym_tr)
ym_pred, ym_prob = mc.predict(Xm_te), mc.predict_proba(Xm_te)

f1_score(ym_te, ym_pred, average="macro")      # every class counts equally
f1_score(ym_te, ym_pred, average="weighted")   # weighted by class size
f1_score(ym_te, ym_pred, average="micro")      # same as accuracy for single-label problems
f1_score(ym_te, ym_pred, average=None)         # one score per class
roc_auc_score(ym_te, ym_prob, multi_class="ovr", average="macro")
ConfusionMatrixDisplay.from_predictions(ym_te, ym_pred, normalize="true")
```

---

## Regression Metrics

```python
from sklearn.metrics import (mean_absolute_error, mean_squared_error, root_mean_squared_error,
                             r2_score, mean_absolute_percentage_error, median_absolute_error,
                             PredictionErrorDisplay)

Xr, yr = make_regression(n_samples=800, n_features=8, noise=20, random_state=0)
yr = yr - yr.min() + 10                         # positive target, so MAPE is defined
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, random_state=0)
reg = RandomForestRegressor(random_state=0).fit(Xr_tr, yr_tr)
yr_pred = reg.predict(Xr_te)

print(f"MAE:   {mean_absolute_error(yr_te, yr_pred):.2f}")
print(f"RMSE:  {root_mean_squared_error(yr_te, yr_pred):.2f}")
print(f"MedAE: {median_absolute_error(yr_te, yr_pred):.2f}")
print(f"R²:    {r2_score(yr_te, yr_pred):.3f}")
print(f"MAPE:  {mean_absolute_percentage_error(yr_te, yr_pred):.1%}")
wmape = np.abs(yr_te - yr_pred).sum() / np.abs(yr_te).sum()
print(f"WMAPE: {wmape:.1%}")

# Residual diagnostics
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
PredictionErrorDisplay.from_predictions(yr_te, yr_pred, kind="actual_vs_predicted", ax=axes[0])
PredictionErrorDisplay.from_predictions(yr_te, yr_pred, kind="residual_vs_predicted", ax=axes[1])
fig.tight_layout()
```

| Metric | Units | Use when |
|--------|-------|----------|
| MAE | Target units | Errors cost proportionally, outliers shouldn't dominate |
| RMSE | Target units | Large errors are much worse than small ones |
| R² | None (≤ 1) | Share of variance explained. Compare models on the same data |
| MAPE | % | Business reporting. Breaks near zero and favours under-prediction |
| WMAPE | % | Like MAPE but stable when some targets are small |
| MedAE | Target units | Robust "typical" error |

Patterns in a residual plot (a curve, a funnel) mean the model is missing structure or the variance is not constant.

---

## Cross-Validated Evaluation

One train/test split is noisy. Report the mean and spread across folds.

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res = cross_validate(model, X, y, cv=cv,
                     scoring=["accuracy", "f1", "roc_auc", "average_precision"],
                     return_train_score=True, n_jobs=-1)
for m in ["f1", "roc_auc", "average_precision"]:
    tr, te = res[f"train_{m}"], res[f"test_{m}"]
    print(f"{m:18s} train {tr.mean():.3f}  val {te.mean():.3f} ± {te.std():.3f}")
```

| Train score | Validation score | Diagnosis | Try |
|-------------|------------------|-----------|-----|
| Low | Low | Underfitting (high bias) | More features, a more flexible model, less regularization |
| High | Much lower | Overfitting (high variance) | More data, regularization, simpler model, early stopping |
| High | High, similar | Good fit | Check on the test set once |

---

## Comparing Models

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC

models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Forest":   RandomForestClassifier(n_estimators=200, random_state=42),
    "Boosting": GradientBoostingClassifier(random_state=42),
    "SVM":      make_pipeline(StandardScaler(), SVC(random_state=42)),
}
scores = {name: cross_val_score(m, X, y, cv=cv, scoring="average_precision", n_jobs=-1)
          for name, m in models.items()}
pd.DataFrame(scores).agg(["mean", "std"]).T.sort_values("mean", ascending=False)

fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot(list(scores.values()), tick_labels=list(scores.keys()))   # "labels=" was renamed
ax.set_ylabel("PR-AUC (5-fold CV)")
```

Use the same `cv` object for every model so they see identical folds. If two models' fold scores overlap heavily, pick the simpler one.

---

## Calibration

A model is calibrated when "70% probability" really means 70% of those cases are positive. Trees, SVMs and boosted models are often miscalibrated.

```python
from sklearn.calibration import CalibrationDisplay, CalibratedClassifierCV

CalibrationDisplay.from_predictions(y_test, y_prob, n_bins=10, name="Random forest")

calibrated = CalibratedClassifierCV(
    RandomForestClassifier(n_estimators=200, random_state=42),
    method="isotonic",          # "sigmoid" (Platt scaling) for small data, "isotonic" for larger
    cv=5,
).fit(X_train, y_train)
brier_score_loss(y_test, calibrated.predict_proba(X_test)[:, 1])
```

---

## Explaining Models

```python
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

perm = permutation_importance(model, X_test, y_test, scoring="average_precision",
                              n_repeats=10, random_state=42, n_jobs=-1)
pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False).head()

PartialDependenceDisplay.from_estimator(model, X_test, features=["f0", "f1"], kind="both",
                                        subsample=200, random_state=0)
```

### SHAP (`pip install shap`)

```python
import shap

gb = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
explainer = shap.Explainer(gb, X_train)          # picks the right algorithm for the model
sv = explainer(X_test)                           # Explanation object

shap.plots.beeswarm(sv, show=False)              # global: importance + direction
shap.plots.bar(sv, show=False)                   # mean |SHAP| per feature
shap.plots.waterfall(sv[0], show=False)          # why did row 0 get its score?
shap.plots.scatter(sv[:, "f0"], color=sv, show=False)   # dependence on one feature
```

For a random forest classifier, SHAP returns one set of values per class. Select the positive class with `sv[..., 1]`.

---

## Common Mistakes

- Reporting accuracy on imbalanced data. 95% accuracy is trivial when 95% of rows are negative.
- **Tuning the threshold or hyperparameters on the test set.** The test score is then optimistic.
- Computing PR-AUC with `auc(recall, precision)`. Its linear interpolation is too optimistic. Use `average_precision_score`.
- Comparing models on different splits.
- Trusting a single train/test split on small data. Use cross-validation.
- `CalibratedClassifierCV(method="platt")` is not valid. Platt scaling is `method="sigmoid"`.
- `mean_squared_error(..., squared=False)` was removed. Use `root_mean_squared_error`.
