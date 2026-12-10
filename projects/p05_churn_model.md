# Project: Customer Churn Model

> Predict which subscribers of a broadband company will cancel next month, pick the decision threshold by what a retention offer costs and earns, and explain the model to the business. Uses stage 5 end to end: framing, baselines, pipelines, cross-validation, boosting, thresholds and interpretation.

---

## What You'll Build

The retention team can call about 20% of customers each month and offer a discount. They ask for a list of who to call. You'll deliver:

1. A model that ranks customers by churn risk, compared honestly against simple baselines.
2. A threshold chosen by profit, not by habit.
3. An explanation of what drives churn that the team can act on.
4. A saved model with its metadata, ready for the Ship the Churn Model project in stage 7.

Plan on 8 to 12 hours. Read the ML Project Workflow sheet first if you haven't.

---

## Step 1: Frame the Problem

```text
Prediction:   will this customer cancel within the next 30 days? (yes = 1)
When:         on the 1st of each month, using only data known on that day
Who:          all active subscribers
Action:       the top-risk customers get a call and a 3-month discount
Costs:        a call plus discount costs ₹600; a saved customer is worth about ₹6,000 in margin;
              about 30% of called customers who would have left are persuaded to stay
Main metric:  profit from the call list; also PR AUC and recall in the top 20%
```

**How it works**

- Writing this down before touching data prevents the most expensive mistakes: predicting the wrong thing, or using information that won't exist at prediction time.
- The costs turn "which threshold?" into a calculation you can defend in Step 8.
- PR AUC suits the rare positive class, and "recall in the top 20%" matches the team's real capacity.

---

## Step 2: Load and Explore the Data

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def make_customers(n=6000, seed=5):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 73, n),
        "contract": rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20]),
        "internet": rng.choice(["fiber", "dsl", "none"], n, p=[0.45, 0.40, 0.15]),
        "payment": rng.choice(["upi-autopay", "card", "cash"], n, p=[0.4, 0.35, 0.25]),
        "monthly_charge": rng.normal(850, 250, n).clip(250, 2000).round(0),
        "support_calls_90d": rng.poisson(1.2, n),
        "usage_change_pct": rng.normal(0, 18, n).round(1),
        "has_tv_pack": rng.random(n) < 0.35,
    })
    logit = (-2.2 + 1.5 * (df["contract"] == "month-to-month") - 0.8 * (df["contract"] == "two-year")
             - 0.03 * df["tenure_months"] + 0.45 * df["support_calls_90d"] + 0.6 * (df["internet"] == "fiber")
             + 0.5 * (df["payment"] == "cash") + 0.0012 * (df["monthly_charge"] - 850)
             - 0.03 * df["usage_change_pct"] - 0.3 * df["has_tv_pack"])
    df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    for col in ["contract", "internet", "payment"]:
        df[col] = df[col].astype("category")
    return df

customers = make_customers()
print(f"{len(customers):,} customers, churn rate {customers['churned'].mean():.1%}")
customers.groupby("contract", observed=True)["churned"].agg(["mean", "size"]).round(3)
```

**How it works**

- Each row is one customer on the 1st of the month, with features known on that day and whether they left within 30 days. `make_customers` is reused in the Ship the Churn Model project.
- The churn rate is about 21%, typical for a monthly subscription. It's imbalanced, but not extremely.
- Churn by contract type is the first thing a telecom analyst checks. Month-to-month customers leave several times as often as two-year customers.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
customers.groupby(pd.cut(customers["tenure_months"], [0, 6, 12, 24, 48, 72]), observed=True)["churned"].mean() \
         .plot.bar(ax=axes[0], color="tab:blue", title="Churn rate by tenure (months)")
customers.groupby("support_calls_90d")["churned"].mean().head(7).plot.bar(ax=axes[1], color="tab:orange",
                                                                        title="Churn rate by support calls")
customers.boxplot(column="usage_change_pct", by="churned", ax=axes[2])
axes[2].set_title("Usage change vs churn"); fig.suptitle("")
for ax in axes: ax.tick_params(axis="x", labelrotation=0)
fig.tight_layout(); plt.show()
```

**How it works**

- Churn falls steadily with tenure, rises with each support call, and churners' usage was already dropping. These patterns become features and, later, explanations.
- Plot rates, not counts. Fewer customers have five support calls, but a much higher share of them leave.

---

## Step 3: Split Once, Up Front

```python
FEATURES = [c for c in customers.columns if c != "churned"]
X, y = customers[FEATURES], customers["churned"]
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=0)
len(X_train), len(X_val), len(X_test)
```

**How it works**

- 60% train, 20% validation (for comparing models and choosing the threshold), 20% test (opened once, at the end).
- In a real churn project, split by time instead: train on earlier months and test on the latest one, because that's how the model will be used.

---

## Step 4: Baselines First

```python
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def evaluate(name, scores, y_true=y_val):
    top = np.argsort(-scores)[: int(0.2 * len(scores))]
    return {"model": name, "PR AUC": average_precision_score(y_true, scores),
            "ROC AUC": roc_auc_score(y_true, scores), "recall@20%": y_true.to_numpy()[top].sum() / y_true.sum()}

CAT = ["contract", "internet", "payment"]
NUM = [c for c in FEATURES if c not in CAT]
logreg = make_pipeline(
    ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)]),
    LogisticRegression(max_iter=2000),
).fit(X_train, y_train)

rule = ((X_val["contract"] == "month-to-month") * 2 + (X_val["tenure_months"] < 12) + (X_val["support_calls_90d"] >= 3)).astype(float)
results = [
    evaluate("dummy (churn rate)", DummyClassifier(strategy="prior").fit(X_train, y_train).predict_proba(X_val)[:, 1]),
    evaluate("rule: contract + tenure + calls", rule.to_numpy() + np.random.default_rng(0).random(len(rule)) * 0.01),
    evaluate("logistic regression", logreg.predict_proba(X_val)[:, 1]),
]
pd.DataFrame(results).set_index("model").round(3)
```

**How it works**

- The dummy model gives every customer the same score, so its PR AUC equals the churn rate. That's the floor.
- The hand-written rule is what the team might already do. If your model can't beat a rule a manager could write on a whiteboard, it isn't worth deploying. The tiny random number only breaks ties.
- Logistic regression is the strong simple baseline: fast, explainable, and often hard to beat on clean tabular data.
- "recall@20%" asks: if we call the top 20% by score, what share of all churners do we reach?

---

## Step 5: A Gradient-Boosted Model

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

hgb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=15, l2_regularization=1.0,
                                     early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
                                     categorical_features="from_dtype", random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
cv_compare = pd.DataFrame({
    "logistic regression": cross_val_score(logreg, X_train, y_train, cv=cv, scoring="average_precision"),
    "gradient boosting": cross_val_score(hgb, X_train, y_train, cv=cv, scoring="average_precision"),
})
cv_compare.agg(["mean", "std"]).round(3)
```

**How it works**

- `HistGradientBoostingClassifier` is scikit-learn's fast boosting model. It reads pandas `category` columns directly (`categorical_features="from_dtype"`) and handles missing values, so it needs no preprocessing pipeline.
- Built-in early stopping holds back 15% of the training data and stops adding trees when that score stops improving.
- Cross-validated PR AUC with its spread tells you whether boosting really beats logistic regression or just got a lucky split. When the gap is within the spread, the simpler model is a fine choice.

---

## Step 6: Tune a Little

```python
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV

search = RandomizedSearchCV(
    hgb,
    {"learning_rate": loguniform(0.02, 0.2), "max_leaf_nodes": randint(7, 40),
     "min_samples_leaf": randint(10, 80), "l2_regularization": loguniform(0.01, 10)},
    n_iter=15, scoring="average_precision", cv=cv, random_state=0, n_jobs=-1,
).fit(X_train, y_train)
cv_scores = {"logistic regression": cv_compare["logistic regression"].mean(), "gradient boosting (tuned)": search.best_score_}
models = {"logistic regression": logreg, "gradient boosting (tuned)": search.best_estimator_}
best_name = max(cv_scores, key=cv_scores.get)
best_model = models[best_name]
print({k: round(v, 3) for k, v in cv_scores.items()}, "->", best_name)
pd.DataFrame(results + [evaluate("gradient boosting (tuned)", search.best_estimator_.predict_proba(X_val)[:, 1])]).set_index("model").round(3)
```

**How it works**

- A random search over sensible ranges finds good settings in a fraction of the time a full grid would take. Fifteen tries is enough to see whether tuning matters at all.
- Learning rate and tree size are the settings that matter most for boosting. `loguniform` samples small values as often as large ones, which suits rates that span an order of magnitude.
- The winner is picked by cross-validated PR AUC on the training data, not by preference. On this data the logistic regression wins, even against tuned boosting. That's common when effects are roughly additive; boosting earns its keep when the data has interactions and thresholds.
- Gains from tuning are usually small next to gains from better features. Keep the simpler model unless the complex one is clearly better.

```python
# Check your answer
val_table = pd.DataFrame(results + [evaluate("chosen", best_model.predict_proba(X_val)[:, 1])]).set_index("model")
assert best_name == max(cv_scores, key=cv_scores.get), "Pick the model with the best cross-validated score"
assert val_table.loc["chosen", "PR AUC"] > val_table.loc["rule: contract + tenure + calls", "PR AUC"], "The model should beat the rule"
assert val_table.loc["chosen", "PR AUC"] > 2 * y_val.mean(), "PR AUC should be well above the churn rate"
print("✓ Correct")
```

---

## Step 7: Choose the Threshold by Profit

```python
COST_PER_CALL, VALUE_SAVED, SAVE_RATE = 600, 6000, 0.30

def profit(y_true, scores, threshold):
    called = scores >= threshold
    saved = (called & (y_true == 1)).sum() * SAVE_RATE
    return saved * VALUE_SAVED - called.sum() * COST_PER_CALL

p_val = best_model.predict_proba(X_val)[:, 1]
grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
profits = pd.Series([profit(y_val.to_numpy(), p_val, t) for t in grid], index=grid)
best_threshold = float(profits.idxmax())

ax = (profits / 1e3).plot(figsize=(7, 3.5), title="Validation profit by threshold")
ax.axvline(best_threshold, color="tab:orange", linestyle="--")
ax.set(xlabel="Threshold", ylabel="Profit (₹ thousand)"); plt.show()
print(f"best threshold {best_threshold}, calls {int((p_val >= best_threshold).sum())} of {len(p_val)}")
```

**How it works**

- Each call costs ₹600. A call to a real churner earns 30% × ₹6,000 = ₹1,800 on average. So calling is worth it when the churn probability is above 600 / 1,800 = 0.33. The search lands right next to it, because logistic regression gives well-calibrated probabilities.
- The profit curve is flat near its peak, so a range of thresholds is nearly as good. Show the business the curve, not just the number.
- If the team can only make a fixed number of calls, take the top N by score instead, and use the curve to argue for more or fewer calls.

---

## Step 8: Open the Test Set Once

```python
p_test = best_model.predict_proba(X_test)[:, 1]
final = evaluate(best_name, p_test, y_test)
final["profit at threshold (₹)"] = profit(y_test.to_numpy(), p_test, best_threshold)
final["profit calling everyone (₹)"] = profit(y_test.to_numpy(), p_test, 0.0)
pd.Series(final).drop("model")
```

**How it works**

- The test set has been untouched by every decision so far, so this is your honest estimate of performance on next month's customers.
- Comparing with "call everyone" shows the value of the model in money, which is the number the business will remember.
- If the test result is much worse than validation, something leaked or the split was unlucky. Investigate; don't re-tune on the test set.

```python
# Check your answer
assert final["profit at threshold (₹)"] > final["profit calling everyone (₹)"], "Targeting should beat calling everyone"
assert final["recall@20%"] > 0.35
print("✓ Correct")
```

---

## Step 9: Explain the Model

```python
from sklearn.inspection import permutation_importance, partial_dependence

imp = permutation_importance(best_model, X_val, y_val, scoring="average_precision", n_repeats=10, random_state=0)
importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values()

pdp = partial_dependence(best_model, X_val.astype({"support_calls_90d": float}), ["support_calls_90d"],
                         kind="average", response_method="predict_proba")
calls_effect = pd.Series(pdp["average"][0], index=pdp["grid_values"][0]).round(3)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
importance.plot.barh(ax=axes[0], color="tab:blue", title="Drop in PR AUC when a feature is shuffled")
calls_effect.plot(ax=axes[1], marker="o", title="Average predicted churn by support calls")
axes[1].set(xlabel="Support calls in the last 90 days", ylabel="Predicted churn probability")
fig.tight_layout(); plt.show()
importance.sort_values(ascending=False).head(5).round(4)
```

**How it works**

- Permutation importance shuffles one column and measures how much the validation score drops. It works for any model and measures importance on data the model hasn't trained on.
- Partial dependence shows how the average predicted probability changes as one feature changes, holding the rest of the data as it is. Here, each extra support call raises predicted churn: a concrete thing the team can act on (call customers after their second ticket).
- `partial_dependence` refuses integer columns (it would have to round its grid), hence the `astype(float)` copy.
- These are associations the model learned, not proof of cause. A discount might not fix churn caused by bad service. Say so when you present.

---

## Step 10: Save the Model

```python
import json, joblib, sklearn, tempfile
from pathlib import Path

model_dir = Path(tempfile.mkdtemp()) / "churn-model-1.0.0"
model_dir.mkdir()
joblib.dump(best_model, model_dir / "model.joblib")
(model_dir / "model.json").write_text(json.dumps({
    "version": "1.0.0", "features": FEATURES, "categorical": CAT, "threshold": best_threshold,
    "metrics_test": {k: round(float(v), 4) for k, v in final.items() if k != "model"},
    "sklearn_version": sklearn.__version__, "trained_rows": len(X_train),
}, indent=2))
sorted(p.name for p in model_dir.iterdir())
```

**How it works**

- The model file and a metadata file travel together: features in order, the business threshold, test metrics and the library version. The Ship the Churn Model project loads both.
- Writing test metrics into the metadata means anyone can later compare a new version against this one.
- Use a folder per version (`churn-model-1.0.0`), so rolling back means pointing at the previous folder.

---

## Make It Yours

- Split by time: generate two "months" of customers with a slightly different churn pattern, train on the first and test on the second.
- Add SHAP explanations for individual customers, so the caller can see why each person is on the list.
- Calibrate the probabilities with `CalibratedClassifierCV` and check whether the profit threshold moves.

## Put It in Your Portfolio

Use the real IBM Telco Customer Churn dataset (on Kaggle) for your published version. Lead the README with the profit comparison and the call-list recommendation, then the model comparison table, then the drivers chart. This one project, done well, covers what most data science interviews ask about.
