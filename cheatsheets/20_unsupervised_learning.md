# Unsupervised Learning Cheat Sheet

> Find structure in data without labels: clustering, choosing the number of clusters, explaining segments, dimensionality reduction and anomaly detection.

---

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)

# Customer data with three hidden segments
n = 600
segment = rng.choice(3, n, p=[0.5, 0.3, 0.2])
customers = pd.DataFrame({
    "annual_spend":  np.select([segment == 0, segment == 1], [rng.normal(500, 120, n), rng.normal(2500, 400, n)],
                               rng.normal(6000, 900, n)),
    "visits_per_month": np.select([segment == 0, segment == 1], [rng.normal(2, 0.7, n), rng.normal(6, 1.5, n)],
                                  rng.normal(3, 1, n)),
    "avg_basket":    np.select([segment == 0, segment == 1], [rng.normal(20, 5, n), rng.normal(35, 8, n)],
                               rng.normal(160, 30, n)),
})
X = StandardScaler().fit_transform(customers)

X_moons, _ = make_moons(n_samples=400, noise=0.07, random_state=42)    # non-round clusters
```

**How it works**

- Unsupervised learning has **no target column**. The algorithm looks for groups or patterns using only the features.
- We build a fake customer table with three segments hidden in it (low spenders, frequent mid spenders, rare big spenders). Because we know the truth, we can check whether the methods find it.
- `np.select` picks values from different distributions depending on each customer's segment.
- `StandardScaler` puts every column on the same scale (mean 0, standard deviation 1). Clustering uses distances, so without scaling `annual_spend` (thousands) would drown out `visits_per_month` (single digits).
- `make_moons` makes two curved, interlocking clusters, a shape that trips up KMeans and shows why other algorithms exist.

---

## Which Method?

| Goal | Method | Notes |
|------|--------|-------|
| Split customers into k round groups | KMeans | Fast, needs k, assumes similar-sized blobs |
| Clusters of any shape, find noise | DBSCAN / HDBSCAN | No k needed, sensitive to density settings |
| See how groups nest | Agglomerative + dendrogram | Good for small to medium data |
| Soft membership (60% A, 40% B) | Gaussian Mixture | Handles oval clusters, gives probabilities |
| Compress many features | PCA | Linear, fast, use before clustering or plotting |
| 2D picture of high-dimensional data | t-SNE / UMAP | For visualization only |
| Find unusual rows | Isolation Forest, LOF | Fraud, faults, data errors |

---

## KMeans

```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, n_init="auto", random_state=42)
labels = kmeans.fit_predict(X)

pd.Series(labels).value_counts().sort_index()      # customers per cluster
kmeans.cluster_centers_                            # centre of each cluster (scaled units)
kmeans.inertia_                                    # total squared distance to centres
kmeans.predict(X[:5])                              # assign new rows to existing clusters
```

**How it works**

- KMeans places `k` centres, assigns every point to its nearest centre, moves each centre to the mean of its points, and repeats until nothing changes.
- `n_init="auto"` runs the whole process several times from different random starts and keeps the best, because a bad start can give a poor result. `random_state` makes the run repeatable.
- `fit_predict` learns the centres and returns a cluster number for every row. The numbers are just names: cluster 2 isn't "more" than cluster 0.
- `inertia_` is how tightly points sit around their centres. Lower is tighter, but it always drops as `k` grows, so it can't choose `k` on its own.
- `predict` puts new customers into the clusters you already found, which is how segments are used in production.

---

## Choosing the Number of Clusters

```python
from sklearn.metrics import silhouette_score, davies_bouldin_score

rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init="auto", random_state=42).fit(X)
    rows.append({"k": k,
                 "inertia": km.inertia_,
                 "silhouette": silhouette_score(X, km.labels_),
                 "davies_bouldin": davies_bouldin_score(X, km.labels_)})
scores = pd.DataFrame(rows).round(3)
best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])   # 3 for this data

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
scores.plot(x="k", y="inertia", marker="o", ax=axes[0], title="Elbow: look for the bend")
scores.plot(x="k", y="silhouette", marker="o", ax=axes[1], title="Silhouette: higher is better")
fig.tight_layout()
```

**How it works**

- We fit KMeans for k = 2 to 7 and record three scores for each, then put them in a table.
- The **elbow method** plots inertia against k. Inertia always falls, but the drop slows sharply after the right k, making a bend like an elbow.
- The **silhouette score** (from -1 to 1) compares how close each point is to its own cluster versus the next nearest one. Higher is better; the peak is a good choice of k.
- **Davies-Bouldin** measures how much clusters overlap. Lower is better.
- Here the silhouette peaks at 3, matching the three segments we hid in the data. On real data the scores often disagree a little, so combine them with what makes business sense: five segments nobody can act on are worse than three clear ones.

---

## Explaining the Clusters

```python
km = KMeans(n_clusters=3, n_init="auto", random_state=42).fit(X)
profile = customers.assign(cluster=km.labels_)

summary = (profile.groupby("cluster")
           .agg(customers=("annual_spend", "size"),
                spend=("annual_spend", "mean"),
                visits=("visits_per_month", "mean"),
                basket=("avg_basket", "mean"))
           .round(1)
           .sort_values("spend"))
summary

names = {summary.index[0]: "Occasional", summary.index[1]: "Regulars", summary.index[2]: "Big spenders"}
profile["segment"] = profile["cluster"].map(names)

from sklearn.metrics import adjusted_rand_score
adjusted_rand_score(segment, km.labels_)         # ≈ 0.94: very close to the hidden truth
```

**How it works**

- Clusters are only useful once you can describe them. We attach the cluster number to the **original, unscaled** data and average each feature per cluster, so the numbers are in real units.
- Sorting by spend lets us give each cluster a human name ("Occasional", "Regulars", "Big spenders") that the marketing team can use.
- `map(names)` turns cluster numbers into those names for every customer.
- `adjusted_rand_score` compares two groupings, ignoring the label numbers: 1 means identical, 0 means random. You only get to use it when true labels exist (like here, or with a labelled sample), but it's a great sanity check.

---

## DBSCAN & HDBSCAN

```python
from sklearn.cluster import DBSCAN, HDBSCAN

km_moons = KMeans(n_clusters=2, n_init="auto", random_state=42).fit_predict(X_moons)
db_moons = DBSCAN(eps=0.2, min_samples=5).fit_predict(X_moons)
hdb_moons = HDBSCAN(min_cluster_size=20, copy=True).fit_predict(X_moons)

set(db_moons)                           # {0, 1} plus -1 if any points are noise
(db_moons == -1).sum()                  # number of noise points

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, lab, title in zip(axes, [km_moons, db_moons, hdb_moons], ["KMeans", "DBSCAN", "HDBSCAN"]):
    ax.scatter(X_moons[:, 0], X_moons[:, 1], c=lab, s=8, cmap="viridis")
    ax.set_title(title)
fig.tight_layout()
```

**How it works**

- KMeans assumes round clusters, so it slices the two moons straight down the middle. The plot makes this obvious.
- **DBSCAN** grows clusters from dense areas. A point with at least `min_samples` neighbours within distance `eps` is a core point, and everything connected through core points forms one cluster. Points that don't belong anywhere get the label `-1` (noise).
- DBSCAN finds the number of clusters itself and follows any shape, but `eps` must suit the scale of your (scaled) data. Try a few values.
- **HDBSCAN** tries many density levels at once, so you only set `min_cluster_size` (the smallest group you care about). It's usually the easier choice.
- Always look at how many points are labelled `-1`. A huge share means `eps` is too small.

---

## Hierarchical Clustering

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

sample = X[rng.choice(len(X), 80, replace=False)]
Z = linkage(sample, method="ward")                # merge history

fig, ax = plt.subplots(figsize=(10, 3.5))
dendrogram(Z, ax=ax, no_labels=True, color_threshold=10)
ax.set_title("Cut where the vertical lines are longest")

cut_labels = fcluster(Z, t=3, criterion="maxclust")          # cut into 3 clusters
agg = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X)
```

**How it works**

- Agglomerative clustering starts with every point as its own cluster and repeatedly merges the two closest clusters until only one remains.
- `linkage(..., method="ward")` records that merge history. Ward merges the pair that increases within-cluster variance the least, which gives compact clusters.
- The **dendrogram** draws the history as a tree. The height of each join is the distance at which two clusters merged; long vertical lines mean well-separated groups, so cutting across them gives a natural number of clusters.
- `fcluster(..., t=3, criterion="maxclust")` cuts the tree into 3 clusters, and `AgglomerativeClustering` does the same directly on the full data.
- It needs distances between all pairs of points, so it's slow on large data. Plot a sample, as here.

---

## Gaussian Mixture Models

```python
from sklearn.mixture import GaussianMixture

bics = {k: GaussianMixture(n_components=k, random_state=42).fit(X).bic(X) for k in range(1, 7)}
best = min(bics, key=bics.get)                    # lowest BIC: 3 here

gmm = GaussianMixture(n_components=best, covariance_type="full", random_state=42).fit(X)
probs = gmm.predict_proba(X)                      # membership probabilities per cluster
hard = gmm.predict(X)
uncertain = (probs.max(axis=1) < 0.8).sum()       # customers between segments
```

**How it works**

- A Gaussian mixture assumes the data comes from several overlapping bell-shaped (normal) clouds and estimates each cloud's centre and shape.
- Unlike KMeans, clusters can be stretched ovals (`covariance_type="full"`), and every point gets a **probability** of belonging to each cluster instead of a single label.
- **BIC** rewards fitting the data well but penalises extra clusters. The k with the lowest BIC is a principled choice; here it picks 3.
- Rows whose highest probability is below 0.8 sit between segments. Flagging them is useful when, say, a marketing action should only target clear-cut customers.

---

## Dimensionality Reduction

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.datasets import load_digits

digits = load_digits()                                   # 1,797 images of 8x8 pixels = 64 features
Xd = StandardScaler().fit_transform(digits.data)

pca = PCA().fit(Xd)
cum = np.cumsum(pca.explained_variance_ratio_)
n_95 = int(np.argmax(cum >= 0.95) + 1)                   # components needed for 95% of variance

X2_pca = PCA(n_components=2, random_state=42).fit_transform(Xd)
X2_tsne = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(Xd[:600])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(X2_pca[:, 0], X2_pca[:, 1], c=digits.target, cmap="tab10", s=6)
axes[0].set_title("PCA: fast, linear, keeps global layout")
axes[1].scatter(X2_tsne[:, 0], X2_tsne[:, 1], c=digits.target[:600], cmap="tab10", s=6)
axes[1].set_title("t-SNE: separates local groups")
fig.tight_layout()
```

**How it works**

- `load_digits` ships with scikit-learn: small images of handwritten digits, each flattened into 64 pixel features. We only use the labels to colour the plots, not to fit anything.
- Fitting `PCA()` with all components and taking the cumulative explained variance tells you how many components keep 95% of the information. Here 64 features shrink to about 40.
- PCA to 2 components gives a quick map of the data. It's linear and fast, and distances on the plot mean something.
- **t-SNE** arranges points so that neighbours stay neighbours, which separates the digit groups much more clearly. But cluster sizes and gaps between groups on a t-SNE plot aren't meaningful, and it can't transform new data, so use it to look, not as model input. UMAP (in the Feature Engineering sheet) is a faster alternative.

---

## Anomaly Detection

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

normal = rng.normal(0, 1, size=(500, 2))
odd = rng.uniform(-6, 6, size=(15, 2))
data = np.vstack([normal, odd])
is_odd = np.r_[np.zeros(500), np.ones(15)].astype(bool)

iso = IsolationForest(contamination=0.03, random_state=42).fit(data)
iso_flags = iso.predict(data) == -1               # True = anomaly
iso_scores = -iso.score_samples(data)             # higher = more unusual

lof_flags = LocalOutlierFactor(n_neighbors=20, contamination=0.03).fit_predict(data) == -1

caught = (iso_flags & is_odd).sum()               # how many planted anomalies were found
false_alarms = (iso_flags & ~is_odd).sum()

z = np.abs((data - data.mean(axis=0)) / data.std(axis=0))
simple_flags = (z > 3).any(axis=1)                # quick per-feature baseline
```

**How it works**

- We plant 15 unusual points among 500 normal ones so we can measure how many each method catches.
- **Isolation Forest** builds random trees that keep splitting the data. Unusual points are isolated in very few splits, so a short path means "anomaly". It works well on many features and large data.
- `contamination=0.03` tells it to flag about 3% of rows. Set it from how common anomalies really are, or use the raw `score_samples` and pick your own cut-off.
- **Local Outlier Factor** compares each point's local density with its neighbours'. It catches points that are odd **for their neighbourhood**, even inside the overall range.
- Counting `caught` and `false_alarms` is how you'd evaluate on a labelled sample before trusting the detector. The simple z-score rule is a useful baseline, but it only sees one feature at a time.

---

## Common Mistakes

- **Not scaling** before distance-based methods (KMeans, DBSCAN, hierarchical), so the column with the biggest numbers decides everything.
- Choosing k from inertia alone. It always decreases. Use the elbow together with silhouette or BIC, and with business sense.
- Treating cluster numbers as meaningful order or as stable labels. Re-running with another seed can swap them.
- Reading cluster sizes or distances off a t-SNE plot, or feeding t-SNE output to a model.
- Describing clusters with scaled values. Profile them on the original units so people can understand them.
- Leaving obvious data errors in before clustering. A few extreme values can grab a whole cluster.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_moons, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

ex_rng = np.random.default_rng(20)
blob_X, blob_true = make_blobs(n_samples=450, centers=[[20, 2], [60, 8], [35, 15]],
                               cluster_std=[4, 6, 5], random_state=20)
shoppers = pd.DataFrame(blob_X, columns=["spend_k", "visits"])           # spend in thousands, visits per month
moons_X, moons_true = make_moons(n_samples=300, noise=0.06, random_state=20)
digits_X = load_digits().data                                              # 1,797 images of 8 × 8 pixels
normal = ex_rng.normal(0, 1, size=(500, 4))
outliers = ex_rng.normal(0, 1, size=(10, 4)) + ex_rng.choice([-6, 6], size=(10, 4))
anomaly_X = np.vstack([normal, outliers])
is_outlier = np.r_[np.zeros(500, bool), np.ones(10, bool)]
```

**How it works**

- `shoppers` has three hidden groups with spend and visits on different scales. `blob_true` holds the real groups so you can score your clustering.
- `moons_X` is two interlocking half-moons, a shape k-means can't separate. `digits_X` has 64 pixel features for PCA. `anomaly_X` is 500 normal points plus 10 far-away ones.

### 1. Cluster the shoppers

Scale `shoppers` and run `KMeans(n_clusters=3, n_init=10, random_state=0)`. Store the labels in `km_labels` and the adjusted Rand index against `blob_true` in `km_ari`.

<details>
<summary>Solution</summary>

```python
from sklearn.cluster import KMeans

shop_scaled = StandardScaler().fit_transform(shoppers)
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(shop_scaled)
km_labels = km.labels_
km_ari = adjusted_rand_score(blob_true, km_labels)
round(km_ari, 3), np.bincount(km_labels)
```

**How it works**

- Without scaling, spend (tens) would dominate visits (single digits) in every distance, and k-means would split mostly on spend.
- `n_init=10` runs k-means from ten random starts and keeps the best, which avoids a bad local solution.
- The adjusted Rand index compares two groupings regardless of label numbers: 1 is a perfect match, 0 is chance. You only have true labels in exercises like this; in real projects you judge clusters by how useful they are.

</details>

```python
# Check your answer
assert len(km_labels) == 450 and len(set(km_labels)) == 3
assert km_ari > 0.8, f"Scaled k-means should recover the groups well, ARI {km_ari:.3f}"
print("✓ Correct")
```

### 2. Choose the number of clusters

Fit k-means for k = 2 to 7 on the scaled shoppers and store the silhouette score of each in a Series `sil` indexed by k. Store the k with the highest score in `best_k`.

<details>
<summary>Solution</summary>

```python
from sklearn.metrics import silhouette_score

sil = pd.Series({
    k: silhouette_score(shop_scaled, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(shop_scaled))
    for k in range(2, 8)
})
best_k = int(sil.idxmax())
sil.round(3)
```

**How it works**

- The silhouette compares how close each point is to its own cluster with how close it is to the nearest other cluster. It ranges from -1 to 1, higher is better.
- Unlike inertia, which always falls as k grows, the silhouette peaks at a sensible k, so you can pick the maximum.
- Treat it as a guide. If 4 clusters score almost as well and are easier to act on, the business may prefer 4.

</details>

```python
# Check your answer
assert list(sil.index) == list(range(2, 8))
assert best_k == 3, f"The data has three groups, got best_k = {best_k}"
print("✓ Correct")
```

### 3. Describe the segments in plain units

Build `profile`: one row per k-means cluster from exercise 1 with the mean `spend_k`, mean `visits` and the number of shoppers `n`, in the original units. Store the cluster number with the highest average spend in `top_cluster`.

<details>
<summary>Solution</summary>

```python
profile = (shoppers.assign(cluster=km_labels)
           .groupby("cluster")
           .agg(spend_k=("spend_k", "mean"), visits=("visits", "mean"), n=("spend_k", "size"))
           .round(1))
top_cluster = int(profile["spend_k"].idxmax())
profile
```

**How it works**

- Cluster centres from k-means are in scaled units, which nobody can read. Grouping the original data by label gives averages a marketing team understands.
- From here you name the segments ("big spenders", "frequent small buyers") and decide what to do for each.
- Always report segment sizes. A clear but tiny segment may not be worth a campaign.

</details>

```python
# Check your answer
assert profile["n"].sum() == 450 and set(profile.columns) >= {"spend_k", "visits", "n"}
assert profile.loc[top_cluster, "spend_k"] > 50, "The top cluster should average around 60k spend"
print("✓ Correct")
```

### 4. When k-means fails

Cluster `moons_X` with k-means (2 clusters) and with `DBSCAN(eps=0.2, min_samples=5)`. Store each method's adjusted Rand index against `moons_true` in `ari_kmeans` and `ari_dbscan`.

<details>
<summary>Solution</summary>

```python
from sklearn.cluster import DBSCAN

ari_kmeans = adjusted_rand_score(moons_true, KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(moons_X))
db_labels = DBSCAN(eps=0.2, min_samples=5).fit_predict(moons_X)
ari_dbscan = adjusted_rand_score(moons_true, db_labels)
round(ari_kmeans, 3), round(ari_dbscan, 3), set(db_labels)
```

**How it works**

- k-means assumes round clusters of similar size, so it cuts the two moons with a straight line.
- DBSCAN grows clusters from dense regions: points within `eps` of enough neighbours join the same cluster, whatever the shape. Points in sparse areas get the label `-1` (noise).
- `eps` depends on the scale of the data, so scale first in real projects and tune it with a k-distance plot.

</details>

```python
# Check your answer
assert ari_dbscan > 0.95 and ari_kmeans < 0.6, "DBSCAN should separate the moons; k-means shouldn't"
print("✓ Correct")
```

### 5. How many dimensions do you need?

Fit PCA on `digits_X` and store the number of components needed to keep at least 90% of the variance in `n_90`.

<details>
<summary>Solution</summary>

```python
from sklearn.decomposition import PCA

pca = PCA().fit(digits_X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
n_90 = int(np.argmax(cumulative >= 0.90) + 1)
n_90, cumulative[n_90 - 1].round(3)
```

**How it works**

- `explained_variance_ratio_` gives each component's share of the total variance, largest first. The running total shows how much you keep with the first n components.
- `argmax` on a boolean array finds the first `True`, and `+ 1` turns the position into a count.
- 21 of the 64 pixel features keep 90% of the information. `PCA(n_components=0.90)` does the same search for you.

</details>

```python
# Check your answer
assert n_90 == 21, f"Expected 21 components, got {n_90}"
print("✓ Correct")
```

### 6. Find the outliers

Use `IsolationForest(contamination=10/510, random_state=0)` on `anomaly_X`. Store a boolean array `flagged` (True for points the model calls anomalies) and the share of real outliers it caught in `caught`.

<details>
<summary>Solution</summary>

```python
from sklearn.ensemble import IsolationForest

iso = IsolationForest(contamination=10 / 510, random_state=0).fit(anomaly_X)
flagged = iso.predict(anomaly_X) == -1
caught = (flagged & is_outlier).sum() / is_outlier.sum()
flagged.sum(), caught
```

**How it works**

- An isolation forest splits the data at random. Unusual points get isolated after very few splits, so a short average path means "anomaly".
- `contamination` is your estimate of the share of anomalies, and it sets the cut-off. In real data you rarely know it, so rank by `score_samples` and review the top cases instead.
- Outliers here are far away on every feature, so the model catches them all. Real anomalies are subtler, which is why a human usually reviews what gets flagged.

</details>

```python
# Check your answer
assert flagged.dtype == bool and len(flagged) == 510
assert caught >= 0.9, f"Expected to catch at least 90% of the outliers, caught {caught:.0%}"
print("✓ Correct")
```
