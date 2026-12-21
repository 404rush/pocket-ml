# Project: Ship the Churn Model

> Take the model from the Customer Churn Model project and turn it into something a company could run: a reproducible training script with experiment tracking, a validated and tested API, a nightly batch job, a container, a CI pipeline and a drift report. Uses stage 7: FastAPI, pydantic, pandera, MLflow, Docker, tests and monitoring.

---

## What You'll Build

```text
churn-service/
├── src/churn/
│   ├── data.py          # schema and data loading
│   ├── train.py         # trains, evaluates, saves the model and logs to MLflow
│   ├── api.py           # FastAPI app: /health, /predict, /predict/batch
│   ├── batch.py         # nightly scoring job
│   └── monitor.py       # drift report
├── tests/               # data, model and API tests
├── models/              # saved model versions (not in Git)
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

Each step below is one of those files. Here every step runs in one place so you can follow it; in your repository, split them as shown. Plan on 8 to 12 hours, and do the Customer Churn Model project first.

---

## Step 1: The Data Contract

```python
import json, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

def make_customers(n=6000, seed=5, shift=0.0):
    """The data from the Customer Churn Model project. `shift` simulates a later month where usage drops and calls rise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 73, n),
        "contract": rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20]),
        "internet": rng.choice(["fiber", "dsl", "none"], n, p=[0.45, 0.40, 0.15]),
        "payment": rng.choice(["upi-autopay", "card", "cash"], n, p=[0.4, 0.35, 0.25]),
        "monthly_charge": rng.normal(850, 250, n).clip(250, 2000).round(0),
        "support_calls_90d": rng.poisson(1.2 + 1.5 * shift, n),
        "usage_change_pct": rng.normal(-12 * shift, 18, n).round(1),
        "has_tv_pack": rng.random(n) < 0.35,
    })
    logit = (-2.2 + 1.5 * (df["contract"] == "month-to-month") - 0.8 * (df["contract"] == "two-year")
             - 0.03 * df["tenure_months"] + 0.45 * df["support_calls_90d"] + 0.6 * (df["internet"] == "fiber")
             + 0.5 * (df["payment"] == "cash") + 0.0012 * (df["monthly_charge"] - 850)
             - 0.03 * df["usage_change_pct"] - 0.3 * df["has_tv_pack"])
    df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df

FEATURES = ["tenure_months", "contract", "internet", "payment", "monthly_charge",
            "support_calls_90d", "usage_change_pct", "has_tv_pack"]
CAT = ["contract", "internet", "payment"]
NUM = [c for c in FEATURES if c not in CAT]

customer_schema = pa.DataFrameSchema({
    "tenure_months": pa.Column(int, pa.Check.in_range(1, 120)),
    "contract": pa.Column(str, pa.Check.isin(["month-to-month", "one-year", "two-year"])),
    "internet": pa.Column(str, pa.Check.isin(["fiber", "dsl", "none"])),
    "payment": pa.Column(str, pa.Check.isin(["upi-autopay", "card", "cash"])),
    "monthly_charge": pa.Column(float, pa.Check.in_range(0, 10_000)),
    "support_calls_90d": pa.Column(int, pa.Check.ge(0)),
    "usage_change_pct": pa.Column(float, pa.Check.in_range(-100, 1000)),
    "has_tv_pack": pa.Column(bool),
}, coerce=True)

work = Path(tempfile.mkdtemp())
customer_schema.validate(make_customers(200)[FEATURES]).shape
```

**How it works**

- The data contract says what valid input looks like, in code. The training script, the batch job and the tests all use the same schema, so they can't drift apart.
- `coerce=True` converts types before checking, so a CSV that loads `tenure_months` as float still passes, while a negative tenure or an unknown contract type fails.
- `make_customers` is the churn project's generator with a `shift` knob, which Step 8 uses to fake a month where behaviour changes.

---

## Step 2: A Reproducible Training Script

```python
import mlflow
import sklearn
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def build_model(alpha=1.0):
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return make_pipeline(pre, LogisticRegression(alpha=alpha, max_iter=2000))

def train(df, out_dir, version, alpha=1.0, threshold=0.32, seed=0):
    X = customer_schema.validate(df[FEATURES])
    y = df["churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    model = build_model(alpha).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    metrics = {"pr_auc": average_precision_score(y_te, p), "roc_auc": roc_auc_score(y_te, p),
               "churn_rate": float(y_te.mean())}

    out = Path(out_dir) / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    meta = {"version": version, "features": FEATURES, "threshold": threshold, "alpha": alpha,
            "metrics": {k: round(v, 4) for k, v in metrics.items()}, "sklearn": sklearn.__version__,
            "train_rows": len(X_tr), "reference": X_tr.describe(include="all").to_dict()}
    (out / "model.json").write_text(json.dumps(meta, indent=2, default=str))
    X_tr.to_parquet(out / "reference.parquet")             # kept for drift checks

    with mlflow.start_run(run_name=version):
        mlflow.log_params({"alpha": alpha, "threshold": threshold, "rows": len(X_tr)})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out / "model.json"))
    return out, metrics

mlflow.set_tracking_uri(f"sqlite:///{work / 'mlflow.db'}")
mlflow.set_experiment("churn-service")
model_dir, train_metrics = train(make_customers(), work / "models", "1.0.0")
{k: round(v, 3) for k, v in train_metrics.items()}
```

**How it works**

- `train` does everything from validated data to a saved, versioned model folder in one call, so anyone can rebuild version 1.0.0 with one command.
- Logistic regression is used because it won the model comparison in the churn project. Shipping the simplest model that wins is the normal choice.
- The folder holds the model, its metadata (features, threshold, metrics, library version) and a sample of the training data, which the drift report compares against later.
- MLflow records every run's settings and metrics in a small database, so "which run produced the model in production?" has an answer.

---

## Step 3: The API

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

class Customer(BaseModel):
    tenure_months: int = Field(ge=1, le=120)
    contract: Literal["month-to-month", "one-year", "two-year"]
    internet: Literal["fiber", "dsl", "none"]
    payment: Literal["upi-autopay", "card", "cash"]
    monthly_charge: float = Field(ge=0, le=10_000)
    support_calls_90d: int = Field(ge=0)
    usage_change_pct: float = Field(ge=-100, le=1000)
    has_tv_pack: bool

class Prediction(BaseModel):
    churn_probability: float
    call_customer: bool
    model_version: str

def create_app(model_path):
    model = joblib.load(Path(model_path) / "model.joblib")
    meta = json.loads((Path(model_path) / "model.json").read_text())
    app = FastAPI(title="Churn API", version=meta["version"])

    def score(rows):
        X = pd.DataFrame([r.model_dump() for r in rows])[meta["features"]]
        return model.predict_proba(X)[:, 1]

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": meta["version"]}

    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer):
        p = float(score([customer])[0])
        return Prediction(churn_probability=round(p, 4), call_customer=p >= meta["threshold"], model_version=meta["version"])

    @app.post("/predict/batch", response_model=list[Prediction])
    def predict_batch(customers: list[Customer]):
        if len(customers) > 1000:
            raise HTTPException(status_code=413, detail="send at most 1000 customers per request")
        return [Prediction(churn_probability=round(float(p), 4), call_customer=p >= meta["threshold"],
                           model_version=meta["version"]) for p in score(customers)]
    return app

api = create_app(model_dir)
```

**How it works**

- `Literal[...]` and `Field(...)` turn the data contract into request validation. A wrong contract type or a negative charge gets a 422 response with a clear message, and never reaches the model.
- `create_app(model_path)` builds the app around one model folder. Tests point it at a test model; production points it at the live one. The model loads once at startup, not per request.
- `response_model` documents the output and checks it, and FastAPI publishes all of this as interactive docs at `/docs`.
- The batch endpoint caps the request size, so one huge request can't take the service down.

---

## Step 4: Test the API

```python
from fastapi.testclient import TestClient

client = TestClient(api)
good = {"tenure_months": 3, "contract": "month-to-month", "internet": "fiber", "payment": "cash",
        "monthly_charge": 1400, "support_calls_90d": 4, "usage_change_pct": -30, "has_tv_pack": False}
loyal = {**good, "tenure_months": 60, "contract": "two-year", "payment": "upi-autopay", "support_calls_90d": 0,
         "usage_change_pct": 5, "has_tv_pack": True}

def test_health():
    assert client.get("/health").json() == {"status": "ok", "model_version": "1.0.0"}

def test_predict_ranks_risk_sensibly():
    risky, safe = client.post("/predict", json=good).json(), client.post("/predict", json=loyal).json()
    assert risky["churn_probability"] > 0.5 > safe["churn_probability"]
    assert risky["call_customer"] and not safe["call_customer"]

def test_rejects_bad_input():
    assert client.post("/predict", json={**good, "contract": "lifetime"}).status_code == 422
    assert client.post("/predict", json={**good, "tenure_months": 0}).status_code == 422
    assert client.post("/predict", json={k: v for k, v in good.items() if k != "payment"}).status_code == 422

def test_batch_matches_single():
    batch = client.post("/predict/batch", json=[good, loyal]).json()
    assert [b["churn_probability"] for b in batch] == [client.post("/predict", json=c).json()["churn_probability"] for c in (good, loyal)]
    assert client.post("/predict/batch", json=[good] * 1001).status_code == 413

for test in (test_health, test_predict_ranks_risk_sensibly, test_rejects_bad_input, test_batch_matches_single):
    test()
print("API tests pass")
```

**How it works**

- `TestClient` sends real HTTP requests to the app in memory, so the tests check validation, serialisation and the model together, without starting a server.
- The behaviour test checks that a customer with every risk factor scores higher than a loyal one. It catches a model trained on shuffled columns, which accuracy-style tests can miss.
- "Batch matches single" guards against the two endpoints drifting apart, a common bug when one gets changed and the other doesn't.
- In the repository these live in `tests/test_api.py` and run with `pytest`.

---

## Step 5: The Nightly Batch Job

```python
from datetime import datetime, timezone

def score_file(model_path, in_csv, out_csv):
    model = joblib.load(Path(model_path) / "model.joblib")
    meta = json.loads((Path(model_path) / "model.json").read_text())
    raw = pd.read_csv(in_csv)
    try:
        X = customer_schema.validate(raw[meta["features"]], lazy=True)
    except pa.errors.SchemaErrors as err:
        bad_rows = sorted(set(err.failure_cases["index"].dropna().astype(int)))
        print(f"{len(bad_rows)} invalid rows skipped: {bad_rows[:10]}")
        raw = raw.drop(index=bad_rows)
        X = customer_schema.validate(raw[meta["features"]])
    p = model.predict_proba(X)[:, 1]
    out = raw.assign(churn_probability=p.round(4), call_customer=p >= meta["threshold"],
                     model_version=meta["version"], scored_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    out.sort_values("churn_probability", ascending=False).to_csv(out_csv, index=False)
    return len(out), int(out["call_customer"].sum())

tonight = make_customers(500, seed=11).drop(columns="churned").assign(customer_id=lambda d: range(1, len(d) + 1))
tonight.loc[[3, 7], "contract"] = "lifetime"                # two broken rows from upstream
tonight.to_csv(work / "tonight.csv", index=False)
score_file(model_dir, work / "tonight.csv", work / "call_list.csv")
```

**How it works**

- Most churn models run as a nightly or weekly job, not an API: score everyone, sort by risk, hand the list to the retention team.
- Invalid rows are skipped and reported instead of crashing the whole job, so 498 customers still get scored when 2 rows are broken. Whether to skip or stop is a business decision; write it down.
- The output is sorted by risk and stamped with the model version and time, so the team works top-down and you can trace every call back to a model.

```python
# Check your answer
call_list = pd.read_csv(work / "call_list.csv")
assert len(call_list) == 498 and call_list["churn_probability"].is_monotonic_decreasing
assert set(call_list["model_version"].astype(str)) == {"1.0.0"}
print("✓ Correct")
```

---

## Step 6: A Quality Gate for New Models

```python
def evaluate_model(model_path, df):
    model = joblib.load(Path(model_path) / "model.joblib")
    p = model.predict_proba(customer_schema.validate(df[FEATURES]))[:, 1]
    return {"pr_auc": average_precision_score(df["churned"], p), "roc_auc": roc_auc_score(df["churned"], p),
            "churn_rate": float(df["churned"].mean())}

def quality_gate(candidate_dir, production_dir, holdout, max_drop=0.02):
    cand = evaluate_model(candidate_dir, holdout)
    prod = evaluate_model(production_dir, holdout)
    checks = {
        "beats the churn-rate baseline": cand["pr_auc"] > 1.5 * cand["churn_rate"],
        "not worse than production": cand["pr_auc"] >= prod["pr_auc"] - max_drop,
        "ROC AUC above 0.75": cand["roc_auc"] > 0.75,
    }
    return all(checks.values()), checks

retrained_dir, _ = train(make_customers(seed=6), work / "models", "1.1.0")
broken_dir, _ = train(make_customers(seed=6).assign(churned=lambda d: d["churned"].sample(frac=1, random_state=0).to_numpy()),
                      work / "models", "1.1.1-broken")
holdout = make_customers(3000, seed=31)                  # recent labelled data neither model trained on
quality_gate(retrained_dir, model_dir, holdout), quality_gate(broken_dir, model_dir, holdout)[0]
```

**How it works**

- A retrained model only replaces production if it passes the gate: better than a trivial baseline, not meaningfully worse than the current model, and above an absolute floor.
- Both models are scored on the same fresh holdout. Comparing the metrics each model recorded on its own test split would be comparing noise: with 1,200 test rows, PR AUC moves by several points from the split alone.
- The broken candidate is trained on shuffled labels, which simulates a bug in the label pipeline. Its scores collapse and the gate rejects it before any customer is affected.
- In CI, the gate runs after training and fails the build if any check is false.

```python
# Check your answer
assert quality_gate(retrained_dir, model_dir, holdout)[0] is True, "A normal retrain should pass"
assert quality_gate(broken_dir, model_dir, holdout)[0] is False, "A model trained on shuffled labels must be rejected"
print("✓ Correct")
```

---

## Step 7: Container and CI

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY models/1.0.0/ models/1.0.0/
ENV MODEL_PATH=models/1.0.0
EXPOSE 8000
CMD ["uvicorn", "churn.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
```

**How it works**

- Requirements are installed before the code is copied, so rebuilding after a code change reuses the cached library layer.
- The model folder is copied in and named by version, and `MODEL_PATH` tells the app which one to load. In `api.py`, `app = create_app(os.environ["MODEL_PATH"])` creates the app uvicorn serves.
- Baking the model into the image makes each image one exact, testable unit. The alternative, loading from a model registry at startup, makes swapping models faster but adds a moving part.

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -r requirements.txt pytest
      - run: python -m churn.train --out models --version ci   # trains a fresh model
      - run: python -m churn.gate models/ci models/1.0.0 data/holdout.csv   # fails the build if the gate fails
      - run: pytest -q
      - run: docker build -t churn-api:${{ github.sha }} .
```

**How it works**

- Every push trains a model from scratch, runs the quality gate and the tests, then builds the image. If any step fails, nothing gets deployed.
- Training in CI proves the model can be rebuilt from code and data, which is what "reproducible" means in practice.
- Tagging the image with the commit hash links every running container to the exact code that built it. A deploy job would push it to a registry and roll it out.

---

## Step 8: Watch for Drift

```python
def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(expected, edges)[0] / len(expected), 1e-6, None)
    a = np.clip(np.histogram(actual, edges)[0] / len(actual), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))

def drift_report(model_path, live):
    ref = pd.read_parquet(Path(model_path) / "reference.parquet")
    model = joblib.load(Path(model_path) / "model.joblib")
    rows = []
    for col in NUM:
        rows.append({"feature": col, "psi": psi(ref[col].astype(float), live[col].astype(float))})
    for col in CAT:
        e = ref[col].value_counts(normalize=True)
        a = live[col].value_counts(normalize=True).reindex(e.index, fill_value=0)
        rows.append({"feature": col, "psi": float(np.sum((a - e) * np.log(np.clip(a, 1e-6, None) / e)))})
    rows.append({"feature": "PREDICTION", "psi": psi(model.predict_proba(ref)[:, 1], model.predict_proba(live[FEATURES])[:, 1])})
    report = pd.DataFrame(rows).set_index("feature").round(3)
    report["status"] = pd.cut(report["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "watch", "ALERT"])
    return report

same_month = drift_report(model_dir, make_customers(3000, seed=21))
changed_month = drift_report(model_dir, make_customers(3000, seed=22, shift=1.0))
pd.concat({"normal month": same_month["status"], "changed month": changed_month["status"]}, axis=1)
```

**How it works**

- The population stability index compares each feature's distribution this month with the training data. Below 0.1 is stable, 0.1 to 0.25 is worth watching, and above 0.25 is an alert.
- The changed month has more support calls and falling usage, as after a service outage. Both features raise alerts, and so does the prediction distribution: the model now predicts much more churn.
- Drift doesn't prove the model is wrong, but it's the earliest warning you get. Real churn labels arrive 30 days later, and that's when you measure accuracy again and decide whether to retrain.

```python
# Check your answer
assert (same_month["status"] == "stable").all(), "A normal month should show no drift"
assert changed_month.loc["support_calls_90d", "status"] == "ALERT" and changed_month.loc["PREDICTION", "status"] != "stable"
print("✓ Correct")
```

---

## Step 9: Write the Runbook

```text
# Churn service runbook

Owner:          data science team (#churn-model)
What it does:   scores active customers nightly at 02:00; API for the CRM at /predict
Model:          models/<version>, logistic regression; threshold 0.32 (profit-based, see the churn project)

If the nightly job fails:   check the log for "invalid rows"; if > 5% of rows, stop and contact data engineering
If drift shows ALERT:       check upstream changes and outages; compare next month's real churn with predictions
To retrain:                 python -m churn.train --version X.Y.Z; quality gate must pass; open a PR
To roll back:               set MODEL_PATH to the previous version folder and redeploy
```

**How it works**

- A model in production is a service someone has to support at 2 a.m. The runbook says what it does, who owns it and what to do when something breaks.
- Rolling back is one setting because every version lives in its own folder. Design for rollback before you need it.

---

## Make It Yours

- Deploy the container to a free tier such as Render, Railway or Google Cloud Run, and put the URL in your README.
- Add request logging (inputs, prediction, latency, model version) and build the drift report from the logs instead of a simulated month.
- Register models in MLflow's model registry and load the "production" alias at startup instead of a folder path.

## Put It in Your Portfolio

This project is what separates "trained a model" from "shipped a model", and ML engineering interviews ask about exactly these pieces. Publish the repository with the layout from the top of this page, a live `/docs` link, the CI badge, and a short section on how you'd detect and handle drift.
