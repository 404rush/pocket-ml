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

**How it works**

- We create an imbalanced problem (85% negatives, 15% positives), where accuracy alone misleads, so the evaluation tools have something to reveal.
- A random forest is trained on 75% of the rows and evaluated on the rest.
- `y_pred` holds hard labels using the default 0.5 cut-off; `y_prob` holds the probability of the positive class, which most good metrics need.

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

**How it works**

- `confusion_matrix` counts the four outcomes: true negatives, false positives, false negatives and true positives. Every classification metric is built from these four numbers.
- `.ravel()` flattens the 2x2 matrix so you can unpack the counts by name (binary problems only).
- `ConfusionMatrixDisplay` draws it as a coloured grid; `normalize="true"` shows each row as percentages, so you can read the share of each real class that was caught.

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

**How it works**

- Each line computes one metric from the same predictions; the table below says what each one answers.
- `balanced_accuracy` averages the recall of each class, so it isn't fooled by imbalance.
- `fbeta_score(beta=2)` weighs recall twice as much as precision, for cases where missing a positive is worse.
- **MCC** uses all four confusion-matrix cells and stays meaningful on imbalanced data.
- ROC-AUC, PR-AUC, log loss and Brier score use the **probabilities**, so they judge ranking and confidence, not just the labels at 0.5.
- `classification_report` prints precision, recall and F1 for every class in one table.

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

**How it works**

- A **ROC curve** plots the true positive rate against the false positive rate for every possible threshold. The area under it (ROC-AUC) is the chance that a random positive scores higher than a random negative.
- A **precision-recall curve** shows the trade-off that matters when positives are rare. `plot_chance_level=True` draws what random guessing would score.
- Drawing several models on the same axes (`ax=ax`) compares them over all thresholds at once.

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

**How it works**

- `TunedThresholdClassifierCV` searches for the threshold that maximises a metric (here F1) using internal cross-validation, then applies it automatically when predicting.
- The manual version uses `cross_val_predict` to get **out-of-fold** probabilities for the training rows, so no row is scored by a model that saw it.
- `precision_recall_curve` returns precision and recall at every threshold. F1 is computed for each, and `argmax` picks the best.
- The second rule finds the threshold with the highest recall while keeping precision at least 0.8, a typical business requirement.
- The cost-based rule tries 91 thresholds and picks the one with the lowest total cost, here a missed positive costs 10 and a false alarm costs 1.
- Only the final line touches the test set, applying the chosen threshold once.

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

**How it works**

- `average="macro"` averages per-class scores equally, so small classes count as much as large ones; `weighted` weights by class size; `micro` pools all predictions and equals accuracy here; `None` returns one score per class.
- `multi_class="ovr"` computes ROC-AUC for each class against the rest and averages.
- The normalised confusion matrix shows which classes get confused with which.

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

**How it works**

- We shift the target so it's always positive, because MAPE divides by the true value and would explode near zero.
- **MAE** is the average size of errors, in the target's units; **RMSE** squares errors first, so big misses count much more; **MedAE** is the typical error, ignoring outliers.
- **R²** is the share of variance explained. **MAPE** is the average percentage error, and **WMAPE** divides total error by total actual, which stays stable when some values are small.
- `PredictionErrorDisplay` plots actual vs predicted (points should hug the diagonal) and residuals vs predicted (should be a shapeless cloud around 0).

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

**How it works**

- `StratifiedKFold` with `shuffle=True` makes 5 folds that each keep the class balance.
- `cross_validate` returns train and validation scores for every fold and metric. Printing mean ± standard deviation shows both performance and how much it varies.
- The table that follows turns the train/validation gap into a diagnosis: both low means underfitting, a large gap means overfitting.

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

**How it works**

- A baseline (`DummyClassifier`) is included so every model's score has a reference point.
- Models that need scaled inputs (logistic regression, SVM) are wrapped in a pipeline with `StandardScaler`.
- Every model is scored on the **same** `cv` folds, so differences come from the models, not from luck in the splits.
- The summary table shows mean and spread, and the box plot shows all fold scores. `tick_labels` names the boxes (the old `labels` argument was renamed).

Use the same `cv` object for every model so they see identical folds. If two models' fold scores overlap heavily, pick the simpler one.

---

## Calibration

A model is calibrated when "70% probability" really means 70% of those cases are positive. Trees, SVMs and boosted models are often miscalibrated.

```python
from sklearn.calibration import CalibrationDisplay, CalibratedClassifierCV

CalibrationDisplay.from_predictions(y_test, y_prob, n_bins=10, strategy="uniform", name="Random forest")

calibrated = CalibratedClassifierCV(
    RandomForestClassifier(n_estimators=200, random_state=42),
    method="isotonic",          # "sigmoid" (Platt scaling) for small data, "isotonic" for larger
    cv=5,
).fit(X_train, y_train)
brier_score_loss(y_test, calibrated.predict_proba(X_test)[:, 1])
```

**How it works**

- `CalibrationDisplay` bins predictions by probability and plots the actual share of positives in each bin. A calibrated model lies on the diagonal.
- `CalibratedClassifierCV` learns a correction on top of the model using cross-validation: `"sigmoid"` (Platt scaling) fits an S-curve and suits small data, `"isotonic"` fits any increasing curve and needs more data.
- The Brier score (mean squared error of probabilities) should drop after calibration.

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

**How it works**

- `permutation_importance` shuffles one feature at a time on the test set and measures how much the average-precision score drops; bigger drops mean the model relies on that feature more.
- `n_repeats=10` repeats each shuffle to average out randomness.
- `PartialDependenceDisplay` with `kind="both"` shows the average effect of a feature (the thick line) and individual rows (thin lines), revealing whether the effect is the same for everyone.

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

**How it works**

- **SHAP** explains each prediction as a sum of contributions, one per feature, relative to the average prediction.
- `shap.Explainer(model, X_train)` picks a suitable algorithm and uses the training data as the background.
- The **beeswarm** plot shows every row: features ranked by importance, position showing whether they push the prediction up or down, colour showing the feature's value. The **bar** plot shows average importance.
- The **waterfall** plot explains one prediction step by step, ideal for telling someone why their case was scored as it was.
- `show=False` lets you save or adjust the figure before it appears.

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

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It trains a model on an imbalanced problem and gives you its validation and test predictions.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

eX, ey = make_classification(n_samples=4000, n_features=12, n_informative=5, weights=[0.9, 0.1],
                             flip_y=0.02, random_state=3)
eX_tr, eX_rest, ey_tr, ey_rest = train_test_split(eX, ey, test_size=0.5, stratify=ey, random_state=3)
eX_val, eX_te, ey_val, ey_te = train_test_split(eX_rest, ey_rest, test_size=0.5, stratify=ey_rest, random_state=3)
clf = LogisticRegression(max_iter=1000).fit(eX_tr, ey_tr)
p_val = clf.predict_proba(eX_val)[:, 1]
p_te = clf.predict_proba(eX_te)[:, 1]
ey_val.mean().round(3)
```

**How it works**

- About 10% of cases are positive, like fraud, churn or disease. Half the rows train the model, a quarter are validation (for choosing a threshold) and a quarter are test (for the final number).
- `p_val` and `p_te` are predicted probabilities of the positive class. The exercises turn them into decisions.

### 1. Metrics from the confusion matrix

Using the default threshold of 0.5 on `p_val`, compute the confusion-matrix counts `tn, fp, fn, tp`, then `precision` and `recall` from those counts by hand.

<details>
<summary>Solution</summary>

```python
from sklearn.metrics import confusion_matrix

pred_val = (p_val >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(ey_val, pred_val).ravel()
precision = tp / (tp + fp)
recall = tp / (tp + fn)
(tn, fp, fn, tp), round(precision, 3), round(recall, 3)
```

**How it works**

- `confusion_matrix(...).ravel()` returns the four counts in the order true negatives, false positives, false negatives, true positives (for labels 0 and 1).
- Precision: of the cases we flagged, how many were right. Recall: of the real positives, how many we caught.
- With 10% positives, accuracy can be above 90% while recall is poor. The counts show you what accuracy hides.

</details>

```python
# Check your answer
from sklearn.metrics import precision_score, recall_score
assert tn + fp + fn + tp == len(ey_val)
assert np.isclose(precision, precision_score(ey_val, pred_val)) and np.isclose(recall, recall_score(ey_val, pred_val))
print("✓ Correct")
```

### 2. A threshold for a recall target

The business needs to catch at least 80% of positives. On the validation set, find the highest threshold that still gives recall ≥ 0.8, and store it in `thr_80`. Then store the precision at that threshold in `prec_at_80`.

<details>
<summary>Solution</summary>

```python
from sklearn.metrics import precision_recall_curve

prec, rec, thr = precision_recall_curve(ey_val, p_val)
ok = rec[:-1] >= 0.8                  # the last precision/recall pair has no threshold
thr_80 = thr[ok].max()
prec_at_80 = prec[:-1][ok][thr[ok].argmax()]
round(thr_80, 3), round(prec_at_80, 3)
```

**How it works**

- `precision_recall_curve` tries every useful threshold and returns precision and recall for each. Raising the threshold flags fewer cases: precision goes up, recall goes down.
- The highest threshold that still meets the recall target gives you the best precision you can get at that recall.
- Choose the threshold on validation data, then report test-set metrics at that threshold. Tuning it on the test set makes the reported numbers too good.

</details>

```python
# Check your answer
assert recall_score(ey_val, (p_val >= thr_80).astype(int)) >= 0.8
assert recall_score(ey_val, (p_val >= thr_80 + 1e-6).astype(int)) < 0.8 or thr_80 >= p_val.max(), "Pick the highest threshold that keeps recall ≥ 0.8"
assert np.isclose(prec_at_80, precision_score(ey_val, (p_val >= thr_80).astype(int)))
print("✓ Correct")
```

### 3. A threshold that minimises cost

A missed positive costs 50 and a false alarm costs 5. Try thresholds from 0.01 to 0.99 in steps of 0.01 on the validation set and store the cheapest in `best_thr`. Then store the total cost on the test set at that threshold in `test_cost`.

<details>
<summary>Solution</summary>

```python
def total_cost(y_true, prob, threshold, fn_cost=50, fp_cost=5):
    pred = prob >= threshold
    fn = ((y_true == 1) & ~pred).sum()
    fp = ((y_true == 0) & pred).sum()
    return fn * fn_cost + fp * fp_cost

thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
costs = [total_cost(ey_val, p_val, t) for t in thresholds]
best_thr = thresholds[int(np.argmin(costs))]
test_cost = total_cost(ey_te, p_te, best_thr)
best_thr, test_cost, total_cost(ey_te, p_te, 0.5)
```

**How it works**

- When errors have different prices, the right threshold minimises the total cost, not the error count. A false negative ten times as costly as a false positive pushes the threshold well below 0.5.
- In theory the best threshold is `fp_cost / (fp_cost + fn_cost)`, about 0.09 here, if the probabilities are well calibrated. Searching on validation data works even when they aren't.
- Comparing `test_cost` with the cost at 0.5 shows the business what the threshold choice is worth.

</details>

```python
# Check your answer
assert best_thr < 0.5, "Expensive misses should push the threshold below 0.5"
assert test_cost < total_cost(ey_te, p_te, 0.5), "The tuned threshold should cost less than 0.5 on the test set"
print("✓ Correct")
```

### 4. ROC AUC versus PR AUC

Compute the test-set ROC AUC (`roc_auc`) and average precision (`pr_auc`) for `p_te`. Then do the same for random scores from `np.random.default_rng(0).random(len(ey_te))`, as `roc_random` and `pr_random`.

<details>
<summary>Solution</summary>

```python
from sklearn.metrics import average_precision_score, roc_auc_score

random_scores = np.random.default_rng(0).random(len(ey_te))
roc_auc, pr_auc = roc_auc_score(ey_te, p_te), average_precision_score(ey_te, p_te)
roc_random, pr_random = roc_auc_score(ey_te, random_scores), average_precision_score(ey_te, random_scores)
pd.DataFrame({"ROC AUC": [roc_auc, roc_random], "PR AUC": [pr_auc, pr_random]}, index=["model", "random"]).round(3)
```

**How it works**

- A random model scores about 0.5 ROC AUC whatever the class balance, but its PR AUC is about the positive rate, 0.1 here.
- That makes PR AUC the more honest summary on imbalanced data: it shows how far the model is above "random" in terms of the positives you care about.
- Report ROC AUC when both classes matter equally, PR AUC (average precision) when positives are rare and are the point of the model.

</details>

```python
# Check your answer
assert abs(roc_random - 0.5) < 0.08 and abs(pr_random - ey_te.mean()) < 0.06, "Random scores: ROC near 0.5, PR AUC near the positive rate"
assert roc_auc > 0.8 and pr_auc > 3 * ey_te.mean()
print("✓ Correct")
```

### 5. Regression metrics

For `y_true` and `y_pred` below, compute `mae`, `rmse` and `r2` with scikit-learn, and `mape` by hand. Then explain why MAPE misleads here.

```text
y_true = [3, 120, 95, 1, 210, 60]
y_pred = [8, 110, 100, 6, 190, 65]
```

<details>
<summary>Solution</summary>

```python
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

y_true = np.array([3, 120, 95, 1, 210, 60])
y_pred = np.array([8, 110, 100, 6, 190, 65])
mae = mean_absolute_error(y_true, y_pred)
rmse = root_mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / y_true))
round(mae, 2), round(rmse, 2), round(r2, 3), round(mape, 2)
```

**How it works**

- MAE is the average miss in the target's own units: about 8.3. RMSE squares the errors first, so the single miss of 20 pulls it up to 10.
- R² compares the model with always predicting the mean. 0.98 means it explains almost all of the variation.
- MAPE comes out around 1.16 (116%) because the misses of 5 on true values of 3 and 1 count as 167% and 500%. When the target can be near zero, MAPE punishes small cases absurdly. Use MAE, or weighted MAPE (`sum |error| / sum |y|`).

</details>

```python
# Check your answer
assert np.isclose(mae, 50 / 6) and np.isclose(rmse, np.sqrt(np.mean((y_true - y_pred) ** 2)))
assert r2 > 0.95 and mape > 1.0, "MAPE should be above 100% here, driven by the tiny true values"
print("✓ Correct")
```
