# Deploying Models & MLOps Cheat Sheet

> Getting a model out of the notebook and keeping it healthy: saving it properly, serving predictions with FastAPI, Docker, experiment tracking with MLflow, validating data, testing and monitoring drift.

---

## Setup

```python
# pip install fastapi uvicorn httpx mlflow pandera scikit-learn joblib
import json
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=2000, n_features=4, n_informative=3, n_redundant=0, random_state=7)
FEATURES = ["tenure_months", "monthly_spend", "support_calls", "logins_per_week"]
data = pd.DataFrame(X, columns=FEATURES).assign(churned=y)
train, test = train_test_split(data, test_size=0.2, stratify=data["churned"], random_state=7)
```

**How it works**

- We use a small churn-prediction dataset with four named features. Naming them matters here: the service, the validation rules and the monitoring all refer to features by name.
- The rest of the sheet follows one model from training to a running service and then to monitoring, which is the life of a real production model.

---

## The Path to Production

| Stage | Question | Tools in this sheet |
|-------|----------|---------------------|
| Package | Can someone else load and run it? | joblib, metadata file |
| Track | Which data, code and settings produced it? | MLflow |
| Serve | How do other systems get predictions? | FastAPI, batch scoring |
| Ship | Will it run the same on a server? | Docker, pinned requirements |
| Validate | Is the incoming data what we expect? | pandera |
| Test | Does the code still do what we think? | pytest-style tests, CI |
| Monitor | Is it still accurate as the world changes? | drift checks (PSI, KS) |

---

## Save the Model With Its Metadata

```python
import joblib, sklearn
from datetime import datetime, timezone
from pathlib import Path
from sklearn.metrics import roc_auc_score

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[FEATURES], train["churned"])
test_auc = roc_auc_score(test["churned"], model.predict_proba(test[FEATURES])[:, 1])

artifacts = Path("artifacts"); artifacts.mkdir(exist_ok=True)
joblib.dump(model, artifacts / "model.joblib")
meta = {
    "model_version": "1.0.0",
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "features": FEATURES,
    "threshold": 0.5,
    "test_roc_auc": round(test_auc, 4),
    "sklearn_version": sklearn.__version__,
    "training_rows": len(train),
}
(artifacts / "model_meta.json").write_text(json.dumps(meta, indent=2))
```

**How it works**

- Save the **whole pipeline** (scaler plus model), not just the model. Otherwise the server would have to repeat your preprocessing exactly, and small differences cause silent errors.
- The metadata file records everything needed to use and trust the model later: the feature names and their order, the decision threshold, the test score, the training size and the library version.
- The scikit-learn version matters because joblib files are only reliably loadable with the same version. Pin it in the server's `requirements.txt`.
- A version number (`1.0.0`) lets you say exactly which model made a prediction when someone asks about it months later.

---

## Experiment Tracking with MLflow

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")        # local file; a tracking server in a team
mlflow.set_experiment("churn")

for alpha in [100.0, 10.0, 1.0]:
    with mlflow.start_run(run_name=f"logreg_alpha={alpha}"):
        candidate = make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, max_iter=1000))
        candidate.fit(train[FEATURES], train["churned"])
        auc = roc_auc_score(test["churned"], candidate.predict_proba(test[FEATURES])[:, 1])
        mlflow.log_param("alpha", alpha)
        mlflow.log_metric("test_roc_auc", auc)
        mlflow.set_tag("features", ",".join(FEATURES))

runs = mlflow.search_runs(experiment_names=["churn"], order_by=["metrics.test_roc_auc DESC"])
runs[["tags.mlflow.runName", "params.alpha", "metrics.test_roc_auc"]].head(3)
```

**How it works**

- After a few days of experiments nobody remembers which settings gave the best score. **Experiment tracking** records every run automatically.
- `set_tracking_uri` says where to store runs. A local SQLite file is enough to learn; teams point it at a shared MLflow server.
- Each `start_run()` block is one experiment. `log_param` stores settings, `log_metric` stores results and `set_tag` adds notes. `mlflow.sklearn.log_model(candidate, name="model")` would also store the model itself.
- `search_runs` returns all runs as a pandas DataFrame, so you can sort and compare them in code. Running `mlflow ui` in the terminal opens a dashboard with charts of the same data.
- In a team, MLflow's **model registry** marks which version is in production, so deploying a new model is a recorded, reversible step.

---

## Serve Predictions with FastAPI

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

class Customer(BaseModel):
    tenure_months: float
    monthly_spend: float
    support_calls: float = Field(ge=-10, le=10)
    logins_per_week: float

class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    model_version: str

app = FastAPI(title="Churn model")
loaded_model = joblib.load(artifacts / "model.joblib")        # load once, at startup
loaded_meta = json.loads((artifacts / "model_meta.json").read_text())

@app.get("/health")
def health():
    return {"status": "ok", "model_version": loaded_meta["model_version"]}

@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])[loaded_meta["features"]]
    prob = float(loaded_model.predict_proba(row)[0, 1])
    if not np.isfinite(prob):
        raise HTTPException(status_code=500, detail="Model returned an invalid score")
    return Prediction(churn_probability=round(prob, 4),
                      will_churn=prob >= loaded_meta["threshold"],
                      model_version=loaded_meta["model_version"])
```

**How it works**

- **FastAPI** turns Python functions into a web API. Other systems (a website, a CRM, a mobile app) send customer data over HTTP and get a prediction back.
- The `Customer` class, built with **Pydantic**, defines the exact input. FastAPI checks every request against it and returns a clear `422` error for missing fields, wrong types or values outside a `Field` range, before your code runs.
- The model and metadata load **once** when the service starts, not on every request, which would be very slow.
- `@app.get("/health")` is a simple endpoint that load balancers and monitoring tools call to check the service is alive and which model version is running.
- `/predict` puts the fields in the **same order** as training (`[loaded_meta["features"]]`), applies the saved threshold, and returns the version with every prediction so results can be traced.
- FastAPI also generates interactive documentation at `/docs` automatically.

---

## Test the API Without a Server

```python
from fastapi.testclient import TestClient

client = TestClient(app)
client.get("/health").json()                     # {'status': 'ok', 'model_version': '1.0.0'}

good = {"tenure_months": 0.5, "monthly_spend": -1.2, "support_calls": 2.0, "logins_per_week": 0.3}
resp = client.post("/predict", json=good)
resp.status_code, resp.json()["model_version"]  # (200, '1.0.0')

bad = {"tenure_months": "twelve", "monthly_spend": 1.0, "support_calls": 99, "logins_per_week": 0.1}
client.post("/predict", json=bad).status_code    # 422: rejected before reaching the model
```

**How it works**

- `TestClient` calls your API in-process, exactly as a real HTTP client would, but without starting a server. That makes it ideal for automated tests.
- A valid request returns status `200` and the prediction. The bad request has text where a number belongs and an out-of-range value, so it gets `422 Unprocessable Entity` and the model never sees it.

Run it for real (from a file `app.py` containing the code above):

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 2
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"tenure_months": 0.5, "monthly_spend": -1.2, "support_calls": 2, "logins_per_week": 0.3}'
```

**How it works**

- `uvicorn` is the web server that runs FastAPI in production. `--workers 2` starts two processes so it can handle requests in parallel.
- `curl` sends a request from the terminal; any language that can make HTTP requests can use your model the same way.

---

## Batch Scoring

```python
def score_batch(input_path, output_path, model_path=artifacts / "model.joblib"):
    meta = json.loads((Path(model_path).parent / "model_meta.json").read_text())
    batch = pd.read_parquet(input_path)
    missing = set(meta["features"]) - set(batch.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    scorer = joblib.load(model_path)
    out = batch.assign(
        churn_probability=scorer.predict_proba(batch[meta["features"]])[:, 1].round(4),
        model_version=meta["model_version"],
        scored_at=pd.Timestamp.now(tz="UTC"),
    )
    out.to_parquet(output_path, index=False)
    return len(out)

test.drop(columns="churned").to_parquet("customers_today.parquet")
score_batch("customers_today.parquet", "scores_today.parquet")          # 400 rows scored
```

**How it works**

- Many models don't need a live API. A **batch job** scores everyone once a night (or hour) and writes the results to a file or table that other teams read. It's simpler, cheaper and easier to debug.
- The function checks that every required column is present before loading the model, and fails with a message that names the missing ones.
- Each output row records the model version and the time it was scored, so every number can be traced back.
- A scheduler (cron, Airflow, Prefect, a cloud scheduler) runs this script on a timetable.

---

## Docker

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY artifacts/ artifacts/

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

**How it works**

- A **Dockerfile** is the recipe for an image: your code, the model file, Python and every library packed into one unit that runs the same on your laptop, a colleague's machine and a cloud server.
- `FROM python:3.12-slim` starts from a small official Python image.
- Copying `requirements.txt` and installing **before** copying the code lets Docker reuse the installed libraries when only your code changes, so rebuilds take seconds.
- `EXPOSE` documents the port the app listens on. `CMD` is the command the container runs on start: the uvicorn server, listening on `0.0.0.0` so connections from outside the container reach it.

```bash
docker build -t churn-api:1.0.0 .
docker run -p 8000:8000 churn-api:1.0.0
```

**How it works**

- `docker build` follows the Dockerfile in the current folder (`.`) and names the image with `-t`.
- Tag images with the model version (`churn-api:1.0.0`) so you can roll back to an earlier one by running the old tag.
- `docker run -p 8000:8000` connects port 8000 on your machine to port 8000 in the container, so `http://localhost:8000/docs` opens the API.
- Cloud services such as Cloud Run, AWS App Runner and Azure Container Apps run these images directly.

---

## Validate Incoming Data

```python
import pandera.pandas as pa

schema = pa.DataFrameSchema({
    "tenure_months":   pa.Column(float, pa.Check.in_range(-10, 10)),
    "monthly_spend":   pa.Column(float, pa.Check.in_range(-10, 10)),
    "support_calls":   pa.Column(float, pa.Check.in_range(-10, 10)),
    "logins_per_week": pa.Column(float, nullable=False),
}, strict=False)

schema.validate(test[FEATURES])                                  # passes, returns the data

broken = test[FEATURES].head(5).copy()
broken.loc[broken.index[0], "monthly_spend"] = 500.0             # an impossible value
try:
    schema.validate(broken, lazy=True)
except pa.errors.SchemaErrors as err:
    problems = err.failure_cases[["column", "check", "failure_case"]]
problems
```

**How it works**

- Models fail quietly on bad input: a column in the wrong units or full of nulls still produces numbers, just wrong ones. **Data validation** catches this before predictions are made or before retraining.
- A pandera `DataFrameSchema` lists each column's type and rules (`in_range`, not null). `strict=False` allows extra columns.
- `validate` returns the data unchanged when everything passes and raises an error when something doesn't.
- `lazy=True` collects **every** problem instead of stopping at the first, and `failure_cases` lists the column, the rule and the bad value, which is exactly what you want in an alert.
- Run the same checks on training data, batch inputs and (lightweight versions) in the API.

---

## Test ML Code

```python
def make_features(df):
    out = df.copy()
    out["calls_per_month"] = out["support_calls"] / out["tenure_months"].abs().clip(lower=0.1)
    return out

def test_feature_has_no_infinities():
    edge = pd.DataFrame({"support_calls": [3.0], "tenure_months": [0.0]})
    assert np.isfinite(make_features(edge)["calls_per_month"]).all()

def test_prediction_is_a_probability():
    probs = model.predict_proba(test[FEATURES])[:, 1]
    assert ((probs >= 0) & (probs <= 1)).all()

def test_model_beats_baseline():
    assert meta["test_roc_auc"] > 0.7, "Model is not much better than random guessing"

def test_same_input_same_output():
    row = test[FEATURES].head(1)
    assert model.predict_proba(row)[0, 1] == joblib.load(artifacts / "model.joblib").predict_proba(row)[0, 1]

for t in [test_feature_has_no_infinities, test_prediction_is_a_probability,
          test_model_beats_baseline, test_same_input_same_output]:
    t()                                         # pytest finds and runs test_* functions automatically
```

**How it works**

- ML code needs tests like any other code. These four check common failure points: feature code dividing by zero, outputs that aren't valid probabilities, a model that's no better than chance, and a saved model that behaves differently from the trained one.
- Put them in `tests/test_model.py` and run `pytest`. It finds every function starting with `test_` and reports failures with the values involved.
- Edge cases (a customer with 0 months of tenure) are where feature code breaks. Write a test for each one you discover.
- Run the tests in CI (next section) so a change can't be merged if it breaks them.

---

## Continuous Integration

```yaml
# .github/workflows/model-ci.yml
name: model-ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -r requirements.txt
      - run: pytest -q
      - run: docker build -t churn-api:${{ github.sha }} .
```

**How it works**

- **Continuous integration** runs your tests automatically on every push and pull request, on a clean machine. If anything fails, GitHub marks the change red and you see it before it reaches production.
- This workflow installs the pinned requirements, runs `pytest`, then builds the Docker image to prove it still builds.
- Tagging the image with `github.sha` (the commit ID) ties every image to the exact code that produced it.
- A deployment step (pushing the image to a registry and updating the service) usually follows, often only on the `main` branch.

---

## Monitor Drift

```python
from scipy.stats import ks_2samp

def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(((a - e) * np.log(a / e)).sum())

rng = np.random.default_rng(1)
live_same = train["monthly_spend"].sample(500, random_state=1)
live_shifted = train["monthly_spend"].sample(500, random_state=1) + 0.8     # customers now spend more

psi(train["monthly_spend"], live_same), psi(train["monthly_spend"], live_shifted)   # small vs large
ks_2samp(train["monthly_spend"], live_shifted).pvalue < 0.01                       # True: distribution changed

report = pd.DataFrame({
    "feature": FEATURES,
    "psi": [psi(train[f], test[f]) for f in FEATURES],
}).assign(status=lambda d: np.select([d.psi > 0.25, d.psi > 0.1], ["alert", "watch"], "ok"))
report
```

**How it works**

- A model is trained on the past. When customers, prices or products change, the input data **drifts** and accuracy drops, often without any error message.
- The **Population Stability Index (PSI)** compares a feature's distribution now with its training distribution: it bins the training values into deciles, then measures how differently live data falls into those bins.
- Common rules of thumb: PSI below 0.1 means stable, 0.1 to 0.25 is worth watching, above 0.25 is a significant shift. Shifting spend by 0.8 pushes PSI far above the unshifted sample.
- The Kolmogorov-Smirnov test (`ks_2samp`) asks whether two samples come from the same distribution. With large samples it flags tiny shifts too, so use PSI or effect size to judge whether a shift matters.
- The report table checks every feature and labels it `ok`, `watch` or `alert`. Run it on a schedule and alert someone on `alert`.
- Drift in inputs is an early warning. The real test is performance on new labelled data, once outcomes (did the customer actually churn?) arrive. Track that too, and retrain when it falls below an agreed level.

---

## Common Mistakes

- **Training-serving skew**: preprocessing written twice (in the notebook and in the API) that slowly drifts apart. Ship the whole pipeline as one object.
- Loading the model on every request instead of once at startup.
- No version on the model or the predictions, so nobody can tell which model made a decision.
- Unpinned library versions, so a rebuild months later can't load the model or behaves differently.
- Shipping without input validation, so garbage data produces confident garbage predictions.
- Deploying and walking away. Monitor input drift and real performance, and plan how and when to retrain.
- Secrets and API keys baked into Docker images or code. Pass them as environment variables at runtime.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It trains a small model to deploy.

```python
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ex_rng = np.random.default_rng(24)
COLS = ["tenure_months", "monthly_spend", "support_calls"]
live = pd.DataFrame({
    "tenure_months": ex_rng.integers(1, 72, 1000),
    "monthly_spend": ex_rng.gamma(3, 300, 1000).round(2),
    "support_calls": ex_rng.poisson(1.5, 1000),
})
live_y = (ex_rng.random(1000) < 1 / (1 + np.exp(0.05 * live["tenure_months"] - 0.6 * live["support_calls"]))).astype(int)
churn_model = make_pipeline(StandardScaler(), LogisticRegression()).fit(live[COLS], live_y)
work = Path(tempfile.mkdtemp())
```

**How it works**

- `churn_model` predicts churn from three columns: customers with short tenure and many support calls are more likely to leave.
- `work` is a temporary folder that stands in for your model store or output bucket.

### 1. Save the model with its metadata

Save `churn_model` to `work / "model.joblib"` and write `work / "model.json"` with the model `version` `"1.0.0"`, the `features` list, a `threshold` of 0.4 and the training row count `n_train`. Then write `load_model(folder)` that loads both and raises `ValueError` if the saved feature list doesn't match `COLS`.

<details>
<summary>Solution</summary>

```python
joblib.dump(churn_model, work / "model.joblib")
(work / "model.json").write_text(json.dumps(
    {"version": "1.0.0", "features": COLS, "threshold": 0.4, "n_train": len(live)}, indent=2))

def load_model(folder):
    folder = Path(folder)
    meta = json.loads((folder / "model.json").read_text())
    if meta["features"] != COLS:
        raise ValueError(f"model expects {meta['features']}, the code sends {COLS}")
    return joblib.load(folder / "model.joblib"), meta

loaded_model, meta = load_model(work)
meta
```

**How it works**

- The model file alone doesn't say which columns it expects, in which order, or which threshold the business agreed. The metadata file records all of that next to it.
- Checking the feature list when loading turns a silent bug (columns in the wrong order give nonsense predictions) into a clear error at startup.
- Real projects add the training data version, the metrics and the library versions, or let MLflow store them.

</details>

```python
# Check your answer
assert (work / "model.joblib").exists() and json.loads((work / "model.json").read_text())["threshold"] == 0.4
m, md = load_model(work)
assert md["version"] == "1.0.0" and np.allclose(m.predict_proba(live[COLS][:5]), churn_model.predict_proba(live[COLS][:5]))
bad = work / "bad"; bad.mkdir(exist_ok=True)
(bad / "model.json").write_text(json.dumps({**md, "features": COLS[::-1]}))
try:
    load_model(bad); raise AssertionError("A different feature list should raise ValueError")
except ValueError:
    pass
print("✓ Correct")
```

### 2. Serve it with FastAPI

Build `api`, a FastAPI app with a `POST /predict` endpoint. It takes a JSON body with the three features (tenure 1 to 120, spend 0 or more, support calls 0 or more) and returns `churn_probability` and `will_churn` (probability ≥ the threshold from `meta`) along with the model `version`.

<details>
<summary>Solution</summary>

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

class Customer(BaseModel):
    tenure_months: int = Field(ge=1, le=120)
    monthly_spend: float = Field(ge=0)
    support_calls: int = Field(ge=0)

api = FastAPI(title="Churn API")

@api.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])[COLS]
    prob = float(loaded_model.predict_proba(row)[0, 1])
    return {"churn_probability": round(prob, 4), "will_churn": prob >= meta["threshold"], "version": meta["version"]}
```

**How it works**

- The pydantic model is the contract: FastAPI rejects requests with missing fields, wrong types or values outside the limits with a 422 error before your code runs.
- `[COLS]` puts the columns in the order the model was trained with, whatever order the JSON used.
- Returning the version with every prediction means you can trace any decision back to the model that made it.

</details>

```python
# Check your answer
from fastapi.testclient import TestClient
client = TestClient(api)
ok = client.post("/predict", json={"tenure_months": 3, "monthly_spend": 900, "support_calls": 6})
assert ok.status_code == 200 and ok.json()["will_churn"] is True and ok.json()["version"] == "1.0.0"
assert client.post("/predict", json={"tenure_months": 0, "monthly_spend": 900, "support_calls": 1}).status_code == 422, "tenure 0 should be rejected"
assert client.post("/predict", json={"tenure_months": 12}).status_code == 422, "Missing fields should be rejected"
print("✓ Correct")
```

### 3. Score a batch file

Write `score_file(in_path, out_path)` that reads a CSV of customers, adds `churn_probability`, `will_churn`, `model_version` and `scored_at` (current UTC time), and writes the result to `out_path`. Run it on `live.head(50)` saved as `work / "today.csv"`.

<details>
<summary>Solution</summary>

```python
from datetime import datetime, timezone

def score_file(in_path, out_path):
    df = pd.read_csv(in_path)
    prob = loaded_model.predict_proba(df[COLS])[:, 1]
    out = df.assign(
        churn_probability=prob.round(4),
        will_churn=prob >= meta["threshold"],
        model_version=meta["version"],
        scored_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    out.to_csv(out_path, index=False)
    return len(out)

live.head(50).to_csv(work / "today.csv", index=False)
score_file(work / "today.csv", work / "today_scored.csv")
```

**How it works**

- Batch scoring is often all a project needs: a scheduled job scores yesterday's customers and a dashboard or CRM reads the file.
- Selecting `df[COLS]` ignores any extra columns in the input, such as an id or a name, and fails loudly if one of the model's columns is missing.
- Writing the version and a UTC timestamp on every row lets you compare predictions across model versions later.

</details>

```python
# Check your answer
scored = pd.read_csv(work / "today_scored.csv")
assert len(scored) == 50 and {"churn_probability", "will_churn", "model_version", "scored_at"} <= set(scored.columns)
assert scored["model_version"].astype(str).eq("1.0.0").all()
print("✓ Correct")
```

### 4. Reject bad data before scoring

Write a pandera `DataFrameSchema` called `customer_schema` for the three columns (tenure an integer from 1 to 120, spend a float of 0 or more, support calls an integer of 0 or more, no missing values). Validate the bad batch below with `lazy=True` and store the number of failure cases in `n_failures`.

```text
bad_batch = pd.DataFrame({"tenure_months": [12, 0, 40], "monthly_spend": [250.0, -5.0, None], "support_calls": [1, 2, -1]})
```

<details>
<summary>Solution</summary>

```python
import pandera.pandas as pa

customer_schema = pa.DataFrameSchema({
    "tenure_months": pa.Column(int, pa.Check.in_range(1, 120)),
    "monthly_spend": pa.Column(float, pa.Check.ge(0)),
    "support_calls": pa.Column(int, pa.Check.ge(0)),
})

bad_batch = pd.DataFrame({"tenure_months": [12, 0, 40], "monthly_spend": [250.0, -5.0, None], "support_calls": [1, 2, -1]})
try:
    customer_schema.validate(bad_batch, lazy=True)
    n_failures = 0
except pa.errors.SchemaErrors as err:
    n_failures = len(err.failure_cases)
    print(err.failure_cases[["column", "check", "failure_case"]])
n_failures
```

**How it works**

- A schema states what valid input looks like. Columns don't allow missing values unless you pass `nullable=True`.
- `lazy=True` collects every problem instead of stopping at the first, so one run gives the data team the full list: tenure 0, spend −5, a missing spend and −1 support calls.
- Validate at the start of every batch job and in the API. Bad input should be rejected loudly instead of turning into confident nonsense predictions.

</details>

```python
# Check your answer
assert n_failures == 4, f"Expected 4 failures (tenure 0, spend -5, missing spend, calls -1), got {n_failures}"
assert len(customer_schema.validate(live.astype({"monthly_spend": float}))) == len(live), "Good data should pass"
print("✓ Correct")
```

### 5. Detect drift

Write `psi(expected, actual, bins=10)`, the population stability index between a training column and a live column, using bins from the training column's quantiles. Store the PSI for `monthly_spend` between `live` and `shifted` (below) in `psi_spend`, and between `live` and itself in `psi_same`.

```text
shifted = live.assign(monthly_spend=live["monthly_spend"] * 1.5)
```

<details>
<summary>Solution</summary>

```python
def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)     # avoid log(0)
    return float(np.sum((a - e) * np.log(a / e)))

shifted = live.assign(monthly_spend=live["monthly_spend"] * 1.5)
psi_spend = psi(live["monthly_spend"], shifted["monthly_spend"])
psi_same = psi(live["monthly_spend"], live["monthly_spend"])
round(psi_spend, 3), round(psi_same, 3)
```

**How it works**

- Quantile bins put 10% of the training data in each bin. PSI then measures how far the live share in each bin has moved from 10%.
- Common rule of thumb: below 0.1 is stable, 0.1 to 0.25 is worth watching, above 0.25 means the inputs have changed enough to check the model.
- Drift in an input doesn't always hurt accuracy, but it's the earliest warning you get, often weeks before the true labels arrive.

</details>

```python
# Check your answer
assert psi_same < 1e-6, "A column compared with itself should give 0"
assert psi_spend > 0.25, f"A 50% rise in spend should count as major drift, got {psi_spend:.3f}"
print("✓ Correct")
```
