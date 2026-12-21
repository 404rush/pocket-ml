# Scikit-learn Cheat Sheet

> The core estimators, pipelines, cross-validation and tuning tools for classic ML. Written for scikit-learn 1.5+.

---

## Setup

```python
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression, make_blobs

X, y = make_classification(n_samples=600, n_features=8, n_informative=5,
                           weights=[0.7, 0.3], random_state=42)
X = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])

X_reg, y_reg = make_regression(n_samples=400, n_features=6, noise=10, random_state=42)

# A mixed-type frame for the pipeline examples
rng = np.random.default_rng(42)
people = pd.DataFrame({
    "age":    rng.integers(18, 70, 500).astype(float),
    "income": rng.normal(50_000, 15_000, 500),
    "city":   rng.choice(["Delhi", "Mumbai", "Pune"], 500),
    "plan":   rng.choice(["basic", "pro"], 500),
})
people.loc[rng.choice(500, 40, replace=False), "age"] = np.nan
churn = ((people["income"] < 45_000) ^ (rng.random(500) < 0.15)).astype(int)
```

**How it works**

- `make_classification` and `make_regression` generate fake datasets with a known amount of signal, perfect for trying models. `weights=[0.7, 0.3]` makes the classes imbalanced, like most real problems.
- Wrapping `X` in a DataFrame gives the features names, which makes importance plots and debugging easier.
- `people` is a small mixed table with numbers, text categories and some missing ages, the kind of data the pipeline section handles.
- The `churn` target is built from income plus 15% random flips (`^` is "exclusive or"), so there's real but imperfect signal to learn.

---

## The Estimator API

Every model and transformer shares the same methods.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X, y)                  # learn from data
model.predict(X[:5])             # labels
model.predict_proba(X[:5])       # class probabilities (most classifiers)
model.decision_function(X[:5])   # raw scores (linear models, SVMs)
model.score(X, y)                # accuracy for classifiers, R² for regressors
model.get_params()               # hyperparameters
model.set_params(alpha=2.0)
model.classes_, model.coef_, model.intercept_   # learned attributes end with "_"

# Transformers: fit learns, transform applies
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(X)
scaler.transform(X)
StandardScaler().fit_transform(X)    # both at once, on training data only
```

**How it works**

- Every scikit-learn model follows the same pattern: create it with settings (`LogisticRegression(max_iter=1000)`), then `fit(X, y)` to learn from data.
- `predict` returns class labels, `predict_proba` returns a probability per class, and `decision_function` returns raw scores.
- `score` gives a default metric: accuracy for classifiers and R² for regressors.
- `get_params` and `set_params` read and change settings, and anything ending in an underscore (`coef_`, `classes_`) was **learned** during `fit`.
- Transformers such as `StandardScaler` use `fit` (learn the means and standard deviations) and `transform` (apply them). `fit_transform` does both, and should only ever be called on training data.

---

## Train / Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y,            # keep the class ratio in both parts
)

# Three-way split: train / validation / test (60 / 20 / 20)
X_tmp, X_test2, y_tmp, y_test2 = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
```

**How it works**

- `train_test_split` holds back 20% of the rows as a **test set** the model never sees during training, so you can measure how well it generalises.
- `random_state=42` makes the split reproducible, and `stratify=y` keeps the same class balance in both parts, important when one class is rare.
- The three-way split first carves off 20% for testing, then splits the remaining 80% into 60% training and 20% validation (`0.25 × 0.8 = 0.2`). Use the validation set to compare models and tune settings, and keep the test set for one final check.

---

## Always Start With a Baseline

```python
from sklearn.dummy import DummyClassifier, DummyRegressor

DummyClassifier(strategy="most_frequent").fit(X_train, y_train).score(X_test, y_test)
DummyRegressor(strategy="mean").fit(X_reg, y_reg).score(X_reg, y_reg)   # R² = 0
```

**How it works**

- A **dummy model** ignores the features: `most_frequent` always predicts the commonest class and `mean` always predicts the average.
- Its score is the bar any real model must clear. With 70% of rows in one class, a dummy already gets 70% accuracy, so a model at 72% has learned almost nothing.

If your model barely beats this, something is wrong with the features or the setup.

---

## Classification Models

```python
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier)
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neural_network import MLPClassifier

classifiers = {
    "logreg":   LogisticRegression(alpha=1.0, max_iter=1000),
    "tree":     DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42),
    "forest":   RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    "extra":    ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    "hgb":      HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200, random_state=42),
    "svc":      SVC(C=1.0, kernel="rbf", random_state=42),
    "knn":      KNeighborsClassifier(n_neighbors=15),
    "nb":       GaussianNB(),
    "mlp":      MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
}
for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    print(f"{name:7s} {clf.score(X_test, y_test):.3f}")
```

**How it works**

- Every classifier shares the same `fit` / `score` interface, so we can store them in a dictionary and compare them in one loop.
- The settings shown are sensible starting points: `max_depth` and `min_samples_leaf` stop a single tree from memorising the data, `n_estimators` is the number of trees in a forest, and `n_jobs=-1` uses all CPU cores.
- `SVC` gives scores, not probabilities. If you need probabilities, wrap it: `CalibratedClassifierCV(SVC(), ensemble=False)` (scikit-learn 1.9 deprecated the old `probability=True`). `hidden_layer_sizes=(64, 32)` gives the neural network two layers.
- The printed numbers are test accuracy. Treat a single split as a rough first look and confirm with cross-validation before choosing a model.

---

## Regression Models

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

regressors = {
    "linear": LinearRegression(),
    "ridge":  Ridge(alpha=1.0),                 # L2: shrinks all coefficients
    "lasso":  Lasso(alpha=0.1),                 # L1: pushes some coefficients to exactly 0
    "enet":   ElasticNet(alpha=0.1, l1_ratio=0.5),
    "huber":  HuberRegressor(),                 # robust to outliers in y
    "forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "hgb":    HistGradientBoostingRegressor(random_state=42),
    "svr":    SVR(C=100, epsilon=1.0),
    "knn":    KNeighborsRegressor(n_neighbors=10),
}
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, random_state=42)
for name, reg in regressors.items():
    print(f"{name:7s} R²={reg.fit(Xr_train, yr_train).score(Xr_test, yr_test):.3f}")
```

**How it works**

- The same loop pattern compares regressors, scored with R² (1 is perfect, 0 is no better than predicting the mean).
- Ridge, Lasso and ElasticNet add **regularisation**: a penalty on large coefficients that reduces overfitting. `alpha` sets its strength, and Lasso can push useless features' coefficients to exactly zero.
- `HuberRegressor` is less affected by outliers in the target.
- On this simulated linear data the linear models score best; on real data with curves and interactions, tree ensembles usually win.

---

## Which Model When?

| Model | Needs scaling | Good for | Watch out for |
|-------|:---:|----------|---------------|
| Linear / Logistic | Yes | Baselines, interpretability, wide sparse data | Non-linear patterns |
| Ridge / Lasso | Yes | Many correlated features | Picking `alpha` (use `RidgeCV`, `LassoCV`) |
| Decision tree | No | Explaining rules | Overfits easily |
| Random forest | No | Strong default, little tuning | Large models, slow predictions |
| HistGradientBoosting | No | Best sklearn model for tabular data, handles NaN | Needs some tuning |
| SVM (RBF) | Yes | Small to medium data, clear margins | Slow beyond ~50k rows |
| KNN | Yes | Simple, local patterns | Slow predictions, curse of dimensionality |
| Naive Bayes | No | Text, very fast baselines | Independence assumption |
| MLP | Yes | Non-linear, medium data | Tuning, prefer PyTorch/Keras for real deep learning |

For tabular data, gradient boosting (sklearn's `HistGradientBoosting*`, XGBoost, LightGBM, CatBoost) usually wins. See the Boosting sheet.

---

## Clustering

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

X_blobs, _ = make_blobs(n_samples=500, centers=4, cluster_std=0.8, random_state=42)

kmeans = KMeans(n_clusters=4, n_init="auto", random_state=42).fit(X_blobs)
kmeans.labels_, kmeans.cluster_centers_, kmeans.inertia_

# Choose k: elbow (inertia) and silhouette (higher is better, range -1..1)
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init="auto", random_state=42).fit(X_blobs)
    print(k, round(km.inertia_), round(silhouette_score(X_blobs, km.labels_), 3))

DBSCAN(eps=0.5, min_samples=5).fit_predict(X_blobs)      # -1 = noise, finds k itself
AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X_blobs)
GaussianMixture(n_components=4, random_state=42).fit(X_blobs).predict_proba(X_blobs)  # soft clusters
```

**How it works**

- `make_blobs` creates 4 clearly separated groups for practising clustering.
- `KMeans` needs the number of clusters up front. `n_init="auto"` restarts it several times and keeps the best result.
- The loop tries k from 2 to 7 and prints inertia (always falls as k grows) and the **silhouette score** (higher is better), which peaks at the true k.
- `DBSCAN` finds clusters by density and labels outliers `-1`. Agglomerative clustering merges points bottom-up, and a Gaussian mixture gives soft, probabilistic membership. The Unsupervised Learning sheet covers all of them in depth.

Scale features before KMeans, DBSCAN and agglomerative clustering. They all use distances.

---

## Preprocessing (quick reference)

```python
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                   OneHotEncoder, OrdinalEncoder, LabelEncoder,
                                   PolynomialFeatures, FunctionTransformer)
from sklearn.impute import SimpleImputer

StandardScaler()                                   # mean 0, std 1
MinMaxScaler()                                     # range [0, 1]
RobustScaler()                                     # median / IQR, resists outliers
OneHotEncoder(handle_unknown="ignore")             # nominal categories
OrdinalEncoder(categories=[["low", "mid", "high"]])  # ordered categories
LabelEncoder()                                     # target labels only, not features
SimpleImputer(strategy="median")
PolynomialFeatures(degree=2, include_bias=False)
FunctionTransformer(np.log1p)                      # wrap any function
```

**How it works**

- A quick tour of the most used preprocessing tools, each with one line on what it does.
- Scalers put features on similar ranges; encoders turn categories into numbers; `SimpleImputer` fills missing values.
- `LabelEncoder` is only for the **target** column. For features use `OneHotEncoder` or `OrdinalEncoder`.
- `FunctionTransformer(np.log1p)` wraps any function so it can sit inside a pipeline. The Data Preprocessing sheet explains when to use each.

Full details are in the Data Preprocessing sheet.

---

## Pipelines & ColumnTransformer

A pipeline fits preprocessing only on training folds, which prevents data leakage.

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector

num_cols = ["age", "income"]
cat_cols = ["city", "plan"]

preprocess = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

clf = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=1000)),
])

P_train, P_test, c_train, c_test = train_test_split(people, churn, stratify=churn, random_state=42)
clf.fit(P_train, c_train)
clf.score(P_test, c_test)

# Select columns by dtype instead of by name
ColumnTransformer([
    ("num", StandardScaler(), make_column_selector(dtype_include="number")),
    ("cat", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
])

# Inspect the fitted pieces
clf.named_steps["prep"].get_feature_names_out()
clf[:-1].transform(P_test)[:2]        # everything except the model
clf.set_output(transform="pandas")    # transformers return DataFrames (needs sparse_output=False above)
```

**How it works**

- A `ColumnTransformer` applies different preprocessing to different columns: numbers get imputed then scaled, categories get one-hot encoded.
- `make_pipeline` chains steps and names them automatically; `Pipeline` lets you name them yourself (`"prep"`, `"model"`).
- The full pipeline behaves like one model: `fit` learns the medians, scaling and categories from **training data only**, then trains the classifier. That's what prevents data leakage.
- `handle_unknown="ignore"` stops prediction from crashing on a category never seen in training.
- `make_column_selector` picks columns by type instead of by name, so new columns are handled automatically.
- `named_steps` and slicing (`clf[:-1]`) reach into the pipeline to inspect or reuse parts, and `set_output(transform="pandas")` makes transformers return DataFrames with column names.

---

## Cross-Validation

```python
from sklearn.model_selection import (cross_val_score, cross_validate, cross_val_predict,
                                     KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit)

scores = cross_val_score(clf, people, churn, cv=5, scoring="roc_auc")
print(f"{scores.mean():.3f} ± {scores.std():.3f}")

res = cross_validate(clf, people, churn, cv=5,
                     scoring=["accuracy", "f1", "roc_auc"], return_train_score=True)
res["test_roc_auc"], res["train_roc_auc"]          # a big gap means overfitting

oof = cross_val_predict(clf, people, churn, cv=5, method="predict_proba")[:, 1]  # out-of-fold predictions
```

**How it works**

- **Cross-validation** splits the training data into 5 parts, trains on 4 and scores on the 5th, five times over. The mean and spread are much more reliable than one split.
- `cross_validate` returns several metrics at once, and `return_train_score=True` lets you compare training and validation scores: a big gap means overfitting.
- `cross_val_predict` returns an out-of-fold prediction for every row (each made by a model that never saw that row), useful for threshold tuning and error analysis.
- The table shows which splitter suits which data. Picking the wrong one (like shuffled folds on time series) gives scores that are too optimistic.

| Splitter | Use when |
|----------|----------|
| `KFold(shuffle=True)` | Regression, i.i.d. rows |
| `StratifiedKFold` | Classification (default for `cv=int` with classifiers) |
| `GroupKFold` | Several rows per user / patient. Keeps a group in one fold |
| `TimeSeriesSplit` | Ordered data. Always trains on the past, tests on the future |

---

## Hyperparameter Tuning

Name pipeline parameters as `step__param`.

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import loguniform, randint

grid = GridSearchCV(
    clf,
    param_grid={"model__alpha": [0.1, 1, 10, 100]},
    cv=5, scoring="roc_auc", n_jobs=-1,
)
grid.fit(P_train, c_train)
grid.best_params_, grid.best_score_
best = grid.best_estimator_          # refit on all training data
pd.DataFrame(grid.cv_results_)[["params", "mean_test_score", "rank_test_score"]]

# Random search: better than grid when there are many parameters
hgb = HistGradientBoostingClassifier(random_state=42)
rand = RandomizedSearchCV(
    hgb,
    param_distributions={
        "learning_rate": loguniform(0.01, 0.3),
        "max_leaf_nodes": randint(8, 64),
        "min_samples_leaf": randint(5, 50),
        "l2_regularization": loguniform(1e-4, 1),
    },
    n_iter=20, cv=5, scoring="roc_auc", random_state=42, n_jobs=-1,
)
rand.fit(X_train, y_train)
rand.best_params_
```

**How it works**

- `GridSearchCV` tries every value you list, scoring each with cross-validation. Pipeline settings are named `step__parameter`, so `model__alpha` reaches the `alpha` of the step called `model`.
- `best_params_` and `best_score_` report the winner, and `best_estimator_` is already refitted on all the training data, ready to use. `cv_results_` holds every result for comparison.
- `RandomizedSearchCV` samples settings from distributions instead of trying all combinations. `loguniform(0.01, 0.3)` spreads samples evenly across orders of magnitude, the right way to search learning rates.
- With many settings, random search finds good values in far fewer tries than a grid.

For bigger searches, look at Optuna.

---

## Feature Importance & Selection

```python
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import SelectKBest, f_classif, RFECV, SelectFromModel

forest = RandomForestClassifier(n_estimators=300, random_state=42).fit(X_train, y_train)

# Impurity importance: fast, but biased toward high-cardinality features
pd.Series(forest.feature_importances_, index=X.columns).sort_values(ascending=False)

# Permutation importance on held-out data: slower, more trustworthy
perm = permutation_importance(forest, X_test, y_test, n_repeats=10, random_state=42)
pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)

SelectKBest(f_classif, k=5).fit(X_train, y_train).get_feature_names_out()
RFECV(LogisticRegression(max_iter=1000), cv=5).fit(X_train, y_train).support_
SelectFromModel(LogisticRegression(l1_ratio=1.0, alpha=10.0)).fit(X_train, y_train).get_feature_names_out()
```

**How it works**

- `feature_importances_` from a tree model is fast, but it favours features with many unique values and is measured on training data.
- **Permutation importance** shuffles one feature at a time on the test set and measures how much the score drops. It's slower but reflects what the model really relies on.
- `SelectKBest` keeps the top features by a statistical test, `RFECV` repeatedly removes the weakest feature and uses cross-validation to choose how many to keep, and `SelectFromModel` with an L1-penalised model keeps features with non-zero coefficients.

---

## Custom Transformer

```python
from sklearn.base import BaseEstimator, TransformerMixin

class ClipOutliers(BaseEstimator, TransformerMixin):
    def __init__(self, q=0.01):
        self.q = q
    def fit(self, X, y=None):
        self.low_ = np.quantile(X, self.q, axis=0)
        self.high_ = np.quantile(X, 1 - self.q, axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.low_, self.high_)

make_pipeline(ClipOutliers(0.02), StandardScaler(), LogisticRegression()).fit(X_train, y_train)
```

**How it works**

- Inheriting from `BaseEstimator` and `TransformerMixin` makes your class work inside pipelines, grid search and cross-validation, and gives you `fit_transform` for free.
- `__init__` only stores settings. `fit` learns from data and saves the results in attributes ending in `_` (the 1st and 99th percentile of each column), then returns `self`.
- `transform` applies what was learned, clipping values to those limits.
- Because the limits are learned in `fit`, they come from training data only, so the transformer is leak-free inside a pipeline.

---

## Saving & Loading

```python
import joblib

joblib.dump(clf, "model.joblib")        # save the whole pipeline, not just the model
loaded = joblib.load("model.joblib")
loaded.predict(P_test[:3])
```

**How it works**

- `joblib.dump` saves the whole fitted pipeline (preprocessing and model) to one file, and `joblib.load` restores it ready to predict.
- Saving the pipeline rather than just the model means new data gets exactly the same preprocessing.
- Joblib files run code when loaded, so only load files you trust, and load them with the same scikit-learn version. The Deploying Models sheet covers versioning and serving.

Load only files you trust (joblib uses pickle). Save with the same scikit-learn version you will load with.

---

## Scoring Strings

| Task | `scoring=` |
|------|-----------|
| Binary classification | `"accuracy"`, `"balanced_accuracy"`, `"f1"`, `"precision"`, `"recall"`, `"roc_auc"`, `"average_precision"`, `"neg_log_loss"` |
| Multiclass | `"f1_macro"`, `"f1_weighted"`, `"roc_auc_ovr"`, `"accuracy"` |
| Regression | `"r2"`, `"neg_mean_absolute_error"`, `"neg_root_mean_squared_error"`, `"neg_mean_absolute_percentage_error"` |
| Clustering (with true labels) | `"adjusted_rand_score"`, `"normalized_mutual_info_score"` |

Errors are negated (`neg_`) so that higher is always better. `from sklearn.metrics import get_scorer_names` lists them all.

---

## Common Mistakes

- **Fitting a scaler or imputer on the full dataset before splitting.** Put preprocessing in a `Pipeline`.
- Tuning hyperparameters on the test set. Tune with CV on training data, touch the test set once.
- Forgetting `stratify=y` on imbalanced classification splits.
- Shuffled K-fold on time series. Use `TimeSeriesSplit`.
- Using `LabelEncoder` on input features. It is for targets. Use `OrdinalEncoder` or `OneHotEncoder`.
- Not scaling features for distance-based or gradient-based models (KNN, SVM, logistic regression, MLP).

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It loads the wine dataset that ships with scikit-learn: 178 wines, 13 chemical measurements, 3 grape varieties.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

wine = load_wine(as_frame=True)
wX, wy = wine.data, wine.target
wX_tr, wX_te, wy_tr, wy_te = train_test_split(wX, wy, test_size=0.25, stratify=wy, random_state=1)
wX.shape, wy.value_counts().sort_index().tolist()
```

**How it works**

- `load_wine` works offline. The 13 features are on very different scales (proline runs into the thousands, hue is around 1), which matters for some models.
- The 75/25 stratified split keeps the three classes in the same proportions in both parts.

### 1. A scaled k-nearest neighbours model

Build `knn`, a pipeline that standardises the features and then fits `KNeighborsClassifier(n_neighbors=5)`. Fit it on the training set and store its test accuracy in `knn_acc`. Also store the accuracy of the same classifier without scaling in `knn_raw_acc`.

<details>
<summary>Solution</summary>

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(wX_tr, wy_tr)
knn_acc = knn.score(wX_te, wy_te)
knn_raw_acc = KNeighborsClassifier(n_neighbors=5).fit(wX_tr, wy_tr).score(wX_te, wy_te)
round(knn_raw_acc, 3), round(knn_acc, 3)
```

**How it works**

- k-NN classifies a wine by its nearest neighbours, and "nearest" is measured in raw units. Without scaling, proline (hundreds to thousands) decides almost every distance on its own.
- Standardising puts every feature on the same scale, so all 13 measurements count. Test accuracy jumps from about 64% to about 93%.
- Distance-based models (k-NN, SVM, k-means) and gradient-based ones (linear models, neural nets) need scaling. Tree models don't.

</details>

```python
# Check your answer
assert knn_acc > 0.9, f"With scaling, k-NN should reach above 90%, got {knn_acc:.3f}"
assert knn_acc - knn_raw_acc > 0.1, "Scaling should make a large difference for k-NN"
print("✓ Correct")
```

### 2. Compare three models with cross-validation

Use 5-fold stratified cross-validation on the training set to compare a scaled logistic regression, a random forest (`random_state=0`) and the scaled k-NN. Store a DataFrame `cv_table` indexed by model name with columns `mean` and `std`, and the best model's name in `best_name`.

<details>
<summary>Solution</summary>

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

candidates = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "forest": RandomForestClassifier(n_estimators=300, random_state=0),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
cv_table = pd.DataFrame({
    name: (lambda s: {"mean": s.mean(), "std": s.std()})(cross_val_score(m, wX_tr, wy_tr, cv=cv))
    for name, m in candidates.items()
}).T.sort_values("mean", ascending=False)
best_name = cv_table.index[0]
cv_table.round(3)
```

**How it works**

- Each model is trained and scored five times on different folds, so you see both the average and how much it varies. One train/test split can make a weak model look strong by luck.
- Using the same `cv` object for every model means they're all tested on exactly the same folds, a fair comparison.
- All three score within a few points of each other here. When the gap is smaller than the `std`, prefer the simpler or faster model.

</details>

```python
# Check your answer
assert set(cv_table.index) == {"logreg", "forest", "knn"} and {"mean", "std"} <= set(cv_table.columns)
assert best_name == cv_table["mean"].idxmax() and cv_table["mean"].max() > 0.95
print("✓ Correct")
```

### 3. Tune the regularisation

Use `GridSearchCV` with 5 folds to tune `alpha` in `[0.1, 1, 10, 100]` for the scaled logistic regression. Store the fitted search as `search` and its best `alpha` in `best_alpha`.

<details>
<summary>Solution</summary>

```python
from sklearn.model_selection import GridSearchCV

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
search = GridSearchCV(pipe, {"logisticregression__alpha": [0.1, 1, 10, 100]}, cv=5, scoring="accuracy")
search.fit(wX_tr, wy_tr)
best_alpha = search.best_params_["logisticregression__alpha"]
best_alpha, round(search.best_score_, 3), round(search.score(wX_te, wy_te), 3)
```

**How it works**

- Pipeline parameters are named `<step>__<parameter>`. `make_pipeline` names each step after its class in lower case, hence `logisticregression__alpha`.
- `alpha` is the regularisation strength: large values keep the weights small (simpler model), small values let the model fit the training data harder. Since scikit-learn 1.10 it replaces the old `C`, with `alpha = 1 / C`.
- After the search, `search` is refitted on the whole training set with the best `alpha`, so you can score or predict with it directly.

</details>

```python
# Check your answer
assert best_alpha in [0.1, 1, 10, 100]
assert np.isclose(search.best_score_, search.cv_results_["mean_test_score"].max())
assert search.score(wX_te, wy_te) > 0.9
print("✓ Correct")
```

### 4. Write a custom transformer

Write `LogTransformer`, a scikit-learn transformer that applies `np.log1p` to every column. It must work inside a pipeline and support `get_feature_names_out`. Use it in `log_pipe` before the scaler and the logistic regression, and fit it.

<details>
<summary>Solution</summary>

```python
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin

class LogTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return np.log1p(np.asarray(X, dtype=float))

log_pipe = make_pipeline(LogTransformer(), StandardScaler(), LogisticRegression(max_iter=2000)).fit(wX_tr, wy_tr)
round(log_pipe.score(wX_te, wy_te), 3), log_pipe[0].get_feature_names_out()[:3]
```

**How it works**

- `BaseEstimator` gives you `get_params` and `set_params`, which grid search and cloning need. `TransformerMixin` adds `fit_transform`.
- `OneToOneFeatureMixin` provides `get_feature_names_out` for transformers that keep one output column per input column.
- `fit` learns nothing here, but it must exist and return `self`. A transformer that learns something, such as a clipping threshold, stores it in `fit` with a trailing underscore (`self.upper_`).
- `log1p` (log of 1 + x) handles zeros, and compresses skewed measurements such as proline and magnesium.

</details>

```python
# Check your answer
from sklearn.base import clone
lt = LogTransformer().fit(wX_tr)
assert np.allclose(lt.transform(wX_tr.head(2)), np.log1p(wX_tr.head(2).to_numpy()))
assert list(lt.get_feature_names_out()) == list(wX.columns), "Feature names should pass through"
clone(log_pipe)                                    # fails if get_params doesn't work
assert log_pipe.score(wX_te, wy_te) > 0.9
print("✓ Correct")
```

### 5. Save the model and load it back

Save `search.best_estimator_` to a file with `joblib` in a temporary folder, load it into `loaded`, and confirm it predicts exactly the same as the original on the test set.

<details>
<summary>Solution</summary>

```python
import joblib
import tempfile
from pathlib import Path

model_path = Path(tempfile.mkdtemp()) / "wine_logreg.joblib"
joblib.dump(search.best_estimator_, model_path)
loaded = joblib.load(model_path)
(loaded.predict(wX_te) == search.predict(wX_te)).all(), model_path.stat().st_size
```

**How it works**

- `joblib.dump` saves the whole fitted pipeline, scaler included, so whoever loads it gets the exact same preprocessing.
- Only load files you trust: joblib and pickle can run code while loading.
- Record the scikit-learn version with the file. Loading a model saved by a different version can fail or behave differently.

</details>

```python
# Check your answer
assert (loaded.predict(wX_te) == search.best_estimator_.predict(wX_te)).all()
print("✓ Correct")
```
