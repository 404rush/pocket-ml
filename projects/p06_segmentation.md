# Challenge: Customer Segmentation

> Turn a year of transactions into customer features, find natural groups, check that they're stable, and hand marketing a table of named segments with what to do for each. Uses stage 5: feature building, scaling, k-means, choosing k and PCA.

---

## The Brief

A cosmetics shop wants to stop sending everyone the same emails. They give you a year of transactions and ask for "four or five customer types we can design campaigns for". Deliver:

1. One row of behaviour features per customer.
2. A segmentation with a justified number of segments, checked for stability.
3. A segment table in plain units, with a name and a suggested action for each.

Try each milestone first, then compare with the hidden solution and run the check. Plan on 4 to 6 hours.

---

## Setup

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

rng = np.random.default_rng(6)
types = {                       # visits per year, basket ₹ (mean), share of premium items, days since last visit (scale)
    "loyal_regular": (24, 900, 0.20, 10),
    "big_spender": (6, 4200, 0.75, 30),
    "bargain_hunter": (10, 450, 0.05, 25),
    "lapsed": (3, 1100, 0.25, 200),
}
rows = []
cust_type = rng.choice(list(types), 1500, p=[0.3, 0.15, 0.35, 0.2])
for cid, t in enumerate(cust_type):
    visits, basket, premium, recency_scale = types[t]
    n_tx = max(1, rng.poisson(visits))
    last = min(364, int(rng.exponential(recency_scale)))
    days = np.sort(np.concatenate([[365 - last], rng.integers(1, 366 - last, n_tx - 1)]))
    for d in days:
        rows.append((cid, pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(d) - 1),
                     round(rng.gamma(4, basket / 4), 2), rng.random() < premium))
tx = pd.DataFrame(rows, columns=["customer_id", "date", "amount", "premium"])
snapshot = pd.Timestamp("2025-01-01")
print(f"{len(tx):,} transactions from {tx['customer_id'].nunique():,} customers")
tx.head()
```

**How it works**

- 1,500 customers belong to four hidden behaviour types, which differ in how often they visit, how much they spend, how often they buy premium items and how recently they came.
- `tx` is what you'd really receive: one row per purchase, no labels. `cust_type` is kept only so the checks can score your work.
- `snapshot` is the day you run the analysis. Recency is measured from it.

---

## Milestone 1: One Row per Customer

Build `feat`, indexed by `customer_id`, with: `recency_days` (days from the last purchase to `snapshot`), `frequency` (number of purchases), `monetary` (total spend), `avg_basket` and `premium_share` (share of purchases that were premium).

<details>
<summary>Solution</summary>

```python
feat = tx.groupby("customer_id").agg(
    last_date=("date", "max"),
    frequency=("amount", "size"),
    monetary=("amount", "sum"),
    avg_basket=("amount", "mean"),
    premium_share=("premium", "mean"),
)
feat["recency_days"] = (snapshot - feat.pop("last_date")).dt.days
feat = feat[["recency_days", "frequency", "monetary", "avg_basket", "premium_share"]].round(2)
feat.describe().round(1)
```

**How it works**

- Recency, frequency and monetary value (RFM) are the classic retail features: when did they last buy, how often, and how much.
- Average basket and premium share describe how they shop, which separates a big spender from someone who simply visits a lot.
- `pop` removes the helper column as it's used, so the table holds only the features.

</details>

```python
# Check your answer
assert feat.shape == (1500, 5) and set(feat.columns) == {"recency_days", "frequency", "monetary", "avg_basket", "premium_share"}
assert feat["recency_days"].min() >= 1 and feat["premium_share"].between(0, 1).all()
print("✓ Correct")
```

---

## Milestone 2: Prepare the Features

The money and count features are heavily skewed. Create `X_seg`: `log1p` of `recency_days`, `frequency`, `monetary` and `avg_basket`, plus `premium_share` as it is, then standardise all five columns.

<details>
<summary>Solution</summary>

```python
skewed = ["recency_days", "frequency", "monetary", "avg_basket"]
X_log = feat.copy()
X_log[skewed] = np.log1p(X_log[skewed])
scaler = StandardScaler()
X_seg = scaler.fit_transform(X_log)
pd.DataFrame({"skew before": feat.skew(), "skew after": pd.DataFrame(X_seg, columns=feat.columns).skew()}).round(2)
```

**How it works**

- k-means uses distances, so a few customers who spent ₹2 lakh would otherwise dominate. The log pulls long right tails in.
- Standardising then gives each feature the same weight. Without it, `monetary` (thousands) would drown out `premium_share` (0 to 1).
- Comparing skewness before and after confirms the transform did its job.

</details>

```python
# Check your answer
assert X_seg.shape == (1500, 5) and np.allclose(X_seg.mean(axis=0), 0, atol=1e-9) and np.allclose(X_seg.std(axis=0), 1)
assert abs(pd.Series(X_seg[:, 2]).skew()) < abs(feat["monetary"].skew()), "The log should reduce the skew of monetary"
print("✓ Correct")
```

---

## Milestone 3: Choose the Number of Segments

Fit k-means for k = 2 to 8 (`n_init=10`, `random_state=0`). Store a DataFrame `k_table` indexed by k with `inertia` and `silhouette`, and pick `k_best` by the highest silhouette.

<details>
<summary>Solution</summary>

```python
k_rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_seg)
    k_rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X_seg, km.labels_)})
k_table = pd.DataFrame(k_rows).set_index("k")
k_best = int(k_table["silhouette"].idxmax())

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
k_table["inertia"].plot(ax=axes[0], marker="o", title="Inertia (look for the elbow)")
k_table["silhouette"].plot(ax=axes[1], marker="o", title="Silhouette (higher is better)")
fig.tight_layout(); plt.show()
k_best, k_table.round(3)
```

**How it works**

- Inertia always falls as k grows, so you look for the bend where adding a segment stops helping much.
- The silhouette peaks where segments are both tight and well separated, which makes it easier to read.
- Business sense has the final say. Marketing asked for four or five; if 4 and 5 score about the same, pick the one whose segments are easier to act on.

</details>

```python
# Check your answer
assert list(k_table.index) == list(range(2, 9)) and k_table["inertia"].is_monotonic_decreasing
assert k_best == 4, f"The data has four behaviour types; got k_best = {k_best}"
print("✓ Correct")
```

---

## Milestone 4: Describe and Name the Segments

Fit the final k-means with `k_best`, add the label to `feat` as `segment`, and build `profile`: the median of each feature per segment in the original units, plus `customers` and `share_of_revenue`. Then add a `name` to each segment with a rule you write from the profile.

<details>
<summary>Solution</summary>

```python
final_km = KMeans(n_clusters=k_best, n_init=10, random_state=0).fit(X_seg)
feat["segment"] = final_km.labels_
profile = feat.groupby("segment").median().round(1)
profile["customers"] = feat["segment"].value_counts().sort_index()
profile["share_of_revenue"] = (feat.groupby("segment")["monetary"].sum() / feat["monetary"].sum()).round(3)

def name_segment(r):
    if r["recency_days"] > 120:
        return "Lapsed"
    if r["avg_basket"] > 2500:
        return "Big spenders"
    if r["frequency"] >= 15:
        return "Loyal regulars"
    return "Bargain hunters"

profile["name"] = profile.apply(name_segment, axis=1)
profile.sort_values("share_of_revenue", ascending=False)
```

**How it works**

- Medians in original units ("visits 24 times a year, basket ₹900") are what a marketing team can understand. Scaled cluster centres are not.
- Revenue share next to customer share is often the most striking line in the deck: a small segment can bring in a large slice of revenue.
- The naming rule turns your reading of the profile into code, so the names update if next quarter's clusters shift.

</details>

```python
# Check your answer
assert sorted(profile["name"]) == ["Bargain hunters", "Big spenders", "Lapsed", "Loyal regulars"], f"Got {sorted(profile['name'])}"
assert adjusted_rand_score(cust_type, feat["segment"]) > 0.7, "The segments should match the hidden types well"
print("✓ Correct")
```

---

## Milestone 5: Are the Segments Stable?

Segments that change every time you re-run them can't support a campaign. Refit k-means 10 times on bootstrap samples of the customers (with `np.random.default_rng(i)` for i = 0 to 9), predict segments for all customers each time, and store the mean adjusted Rand index against `final_km.labels_` in `stability`.

<details>
<summary>Solution</summary>

```python
aris = []
for i in range(10):
    idx = np.random.default_rng(i).choice(len(X_seg), len(X_seg), replace=True)
    km_b = KMeans(n_clusters=k_best, n_init=10, random_state=i).fit(X_seg[idx])
    aris.append(adjusted_rand_score(final_km.labels_, km_b.predict(X_seg)))
stability = float(np.mean(aris))
round(stability, 3), round(min(aris), 3)
```

**How it works**

- Each bootstrap fit sees a slightly different set of customers. If the segments are real, every fit should assign customers in nearly the same way.
- The adjusted Rand index ignores label numbers, so "segment 2 became segment 0" doesn't count as a change.
- Above about 0.9 is stable. Low or erratic values mean the structure is weak, and you should say so instead of presenting confident personas.

</details>

```python
# Check your answer
assert len(aris) == 10 and stability > 0.85, f"These segments should be stable, got {stability:.3f}"
print("✓ Correct")
```

---

## Milestone 6: Show It and Recommend

Project the scaled features onto two principal components, plot customers coloured by segment name, and build `playbook`: one row per segment with its name, size, revenue share and a recommended action.

<details>
<summary>Solution</summary>

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=0)
coords = pca.fit_transform(X_seg)
names = feat["segment"].map(profile["name"])
fig, ax = plt.subplots(figsize=(7, 5.5))
for name, grp in pd.DataFrame(coords, columns=["pc1", "pc2"]).groupby(names.to_numpy()):
    ax.scatter(grp["pc1"], grp["pc2"], s=10, alpha=0.6, label=name)
ax.set(title=f"Customer segments ({pca.explained_variance_ratio_.sum():.0%} of variance shown)", xlabel="PC 1", ylabel="PC 2")
ax.legend(); plt.show()

actions = {
    "Loyal regulars": "Loyalty points and early access; avoid discounts they don't need",
    "Big spenders": "Premium launches and personal service; protect them from churn",
    "Bargain hunters": "Bundles and timed offers that raise basket size",
    "Lapsed": "Win-back email with a single strong offer; stop if no response",
}
playbook = profile[["name", "customers", "share_of_revenue", "frequency", "avg_basket", "recency_days"]].copy()
playbook["action"] = playbook["name"].map(actions)
playbook.sort_values("share_of_revenue", ascending=False).reset_index(drop=True)
```

**How it works**

- PCA squeezes five features into two so you can see the segments on a page. The title says how much of the variation the picture keeps, so nobody over-reads it.
- The playbook is the deliverable. Marketing needs names, sizes, money and a next step, not cluster numbers.
- Suggest measuring each action with a holdout group, so the campaigns can prove they work.

</details>

```python
# Check your answer
assert len(playbook) == 4 and playbook["action"].notna().all()
assert np.isclose(playbook["share_of_revenue"].sum(), 1, atol=0.01)
print("✓ Correct")
```

---

## Stretch Goals

- Try a Gaussian mixture model and compare its segments with k-means. Which customers sit between two segments?
- Re-run the segmentation on the first and second half of the year and track which customers moved between segments.
- Score new customers into the existing segments with `scaler.transform` and `final_km.predict`, without refitting.

## Put It in Your Portfolio

Use the real Online Retail II dataset from the UCI Machine Learning Repository. Show the playbook table first, then the evidence: the k choice, the stability score and the PCA picture. Mention one thing the segments can't tell you, such as why lapsed customers left.
