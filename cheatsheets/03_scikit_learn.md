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
model.set_params(C=0.5)
model.classes_, model.coef_, model.intercept_   # learned attributes end with "_"

# Transformers: fit learns, transform applies
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(X)
scaler.transform(X)
StandardScaler().fit_transform(X)    # both at once, on training data only
```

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

---

## Always Start With a Baseline

```python
from sklearn.dummy import DummyClassifier, DummyRegressor

DummyClassifier(strategy="most_frequent").fit(X_train, y_train).score(X_test, y_test)
DummyRegressor(strategy="mean").fit(X_reg, y_reg).score(X_reg, y_reg)   # R² = 0
```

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
    "logreg":   LogisticRegression(C=1.0, max_iter=1000),
    "tree":     DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42),
    "forest":   RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    "extra":    ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    "hgb":      HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200, random_state=42),
    "svc":      SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
    "knn":      KNeighborsClassifier(n_neighbors=15),
    "nb":       GaussianNB(),
    "mlp":      MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
}
for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    print(f"{name:7s} {clf.score(X_test, y_test):.3f}")
```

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
    param_grid={"model__C": [0.01, 0.1, 1, 10]},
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
SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.1)).fit(X_train, y_train).get_feature_names_out()
```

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

---

## Saving & Loading

```python
import joblib

joblib.dump(clf, "model.joblib")        # save the whole pipeline, not just the model
loaded = joblib.load("model.joblib")
loaded.predict(P_test[:3])
```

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
