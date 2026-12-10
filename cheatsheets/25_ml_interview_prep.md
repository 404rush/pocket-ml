# ML Interview Prep Cheat Sheet

> What each round of a data science or ML interview tests, with worked coding and SQL questions, short answers to the concept questions that come up most, a system design framework, and a checklist for your portfolio.

---

## Setup

```python
import sqlite3
from collections import Counter, deque

import numpy as np
import pandas as pd

sales = pd.DataFrame({
    "category": ["books", "books", "books", "games", "games", "games", "toys", "toys"],
    "product":  ["novel", "atlas", "comic", "chess", "puzzle", "cards", "robot", "kite"],
    "revenue":  [1200, 800, 1500, 300, 950, 400, 2200, 150],
})
events = pd.DataFrame({
    "user_id": [1, 1, 2, 3, 3, 3, 4, 5, 5],
    "date": pd.to_datetime(["2024-05-01", "2024-05-02", "2024-05-01", "2024-05-02", "2024-05-03", "2024-05-05",
                            "2024-05-03", "2024-05-04", "2024-05-06"]),
})
conn = sqlite3.connect(":memory:")
pd.DataFrame({
    "name": ["Asha", "Ben", "Cara", "Dev", "Esha", "Farid", "Gita"],
    "dept": ["data", "data", "data", "eng", "eng", "eng", "sales"],
    "salary": [120, 150, 150, 140, 110, 125, 70],
}).to_sql("employees", conn, index=False)
pd.DataFrame({
    "user_id": [1, 1, 1, 1, 2, 2, 3, 3, 3],
    "login_date": ["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-05", "2024-05-01", "2024-05-03",
                   "2024-05-04", "2024-05-05", "2024-05-06"],
}).to_sql("logins", conn, index=False)
sql = lambda query: pd.read_sql(query, conn)
```

**How it works**

- `sales` and `events` are small tables for the pandas questions: products by category, and the days on which users were active.
- `employees` and `logins` sit in an in-memory SQLite database for the SQL questions. `sql()` runs a query and returns a DataFrame.
- Interview datasets are this small on purpose. Your interviewer wants to see how you reason, and that you check edge cases such as ties and gaps.

---

## How ML Interviews Work

| Round | What they test | How to prepare |
|-------|----------------|----------------|
| Recruiter screen | Motivation, background, salary range | A two-minute story of who you are and one project you're proud of |
| Coding (Python) | Clean, correct code with easy to medium problems | Lists, dicts, sets, sorting, two pointers, sliding windows |
| Data manipulation | pandas or SQL on a small table | groupby, merge, window functions, dates, ties and NULLs |
| ML concepts | Whether you understand what the tools do | The questions in this sheet, answered aloud in two minutes each |
| Statistics / product | A/B tests, metrics, experiment pitfalls | The Statistics for ML sheet and the A/B Test project |
| ML system design | Turning a vague problem into a working system | The framework below, practised on 3 to 4 classic problems |
| Take-home | A small project in a few hours or days | Your guided projects; the checklist below |
| Behavioural | Teamwork, ownership, conflict, learning from failure | Five STAR stories you can adapt |

Job titles vary. Data analysts get more SQL and business questions, data scientists more statistics and modelling, ML engineers more coding, deployment and system design.

---

## Coding Round: Python

Talk while you code: restate the problem, ask about edge cases (empty input, ties, duplicates), say the approach and its complexity, then write it and test it with a small example.

### First character that appears once

Return the first character in a string that appears exactly once, or `None`.

```python
def first_unique(s):
    counts = Counter(s)
    for ch in s:
        if counts[ch] == 1:
            return ch
    return None

first_unique("swiss"), first_unique("aabb")
```

**How it works**

- Two passes: count every character, then walk the string in order and return the first with a count of 1. That's O(n) time.
- A nested loop that counts each character again would be O(n²), which is the answer interviewers hope you'll improve on.
- Mention the edge cases out loud: an empty string and a string with no unique characters both return `None`.

### Moving average in one pass

Return the average of every window of `k` consecutive numbers.

```python
def moving_average(nums, k):
    if k <= 0 or k > len(nums):
        return []
    window = deque(nums[:k])
    total = sum(window)
    out = [total / k]
    for x in nums[k:]:
        total += x - window.popleft()
        window.append(x)
        out.append(total / k)
    return out

moving_average([1, 2, 3, 4, 5, 6], 3)
```

**How it works**

- Instead of summing each window from scratch (O(n·k)), keep a running total: add the new number and subtract the one that left. That's O(n).
- `deque.popleft()` removes from the front in constant time. A list's `pop(0)` shifts every element.
- The same sliding-window idea solves "longest substring without repeats", "max sum of k items" and rolling features.

---

## Coding Round: pandas

### Top 2 products in each category

```python
top2 = (sales.sort_values(["category", "revenue"], ascending=[True, False])
             .groupby("category")
             .head(2)
             .reset_index(drop=True))
top2
```

**How it works**

- Sort by category, then by revenue descending, so each category's best products come first. `groupby(...).head(2)` keeps the first two rows of each group.
- If ties matter, say so, and use `rank(method="dense")` to keep every product that shares second place.
- The SQL version uses `ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC) <= 2`.

### Day-1 retention

What share of users were active again the day after their first active day?

```python
first_day = events.groupby("user_id")["date"].min().rename("first_day")
e = events.join(first_day, on="user_id")
came_back = e.loc[e["date"] == e["first_day"] + pd.Timedelta(days=1), "user_id"].unique()
day1_retention = len(came_back) / events["user_id"].nunique()
sorted(came_back), day1_retention
```

**How it works**

- First find each user's first day, join it back to every event, then keep events exactly one day later.
- Users 1 and 3 came back the next day. User 5 came back after two days, which doesn't count for day-1 retention. So the answer is 2 of 5 users, 40%.
- Clarify definitions before you code: "the next calendar day" or "within 24 hours"? Interviewers often leave this vague on purpose.

---

## Coding Round: SQL

### Second-highest salary in each department

```python
sql("""
    SELECT dept, name, salary
    FROM (
        SELECT *, DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS rnk
        FROM employees
    )
    WHERE rnk = 2
    ORDER BY dept
""")
```

**How it works**

- `DENSE_RANK` gives tied salaries the same rank and doesn't skip numbers. In `data`, Ben and Cara both earn 150 (rank 1), so Asha at 120 is rank 2.
- With `ROW_NUMBER`, one of the tied 150s would be "second", which is the classic trap. Ask whether ties count.
- `sales` has only one person, so it has no second-highest salary and returns no row. Say what the business wants in that case.

### Users with three days in a row

Find users who logged in on at least three consecutive days.

```python
sql("""
    WITH numbered AS (
        SELECT user_id, DATE(login_date) AS d,
               julianday(login_date) - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY login_date) AS grp
        FROM logins
    )
    SELECT user_id, MIN(d) AS streak_start, COUNT(*) AS streak_days
    FROM numbered
    GROUP BY user_id, grp
    HAVING COUNT(*) >= 3
""")
```

**How it works**

- This is the "gaps and islands" trick. Subtracting a row number from a run of consecutive dates gives the same value for every date in the run, so that value labels the streak.
- User 1 logged in on the 1st, 2nd and 3rd (one streak), then the 5th (a new streak). User 3's 4th to 6th is the other three-day streak.
- `julianday` turns a date into a day number in SQLite. In PostgreSQL write `login_date - ROW_NUMBER() OVER (...) * INTERVAL '1 day'`.

---

## Implement It From Scratch

Some interviews ask you to code a simple model in NumPy to show you understand it. Logistic regression is the most common.

```python
def train_logreg(X, y, lr=0.1, epochs=500):
    X = np.column_stack([np.ones(len(X)), X])        # intercept column
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-X @ w))                 # predicted probabilities
        w -= lr * X.T @ (p - y) / len(y)             # gradient of the log loss
    return w

rng_lr = np.random.default_rng(0)
X_demo = rng_lr.normal(size=(400, 2))
y_demo = (X_demo[:, 0] - 2 * X_demo[:, 1] + rng_lr.normal(0, 0.5, 400) > 0).astype(int)
w_demo = train_logreg(X_demo, y_demo)
acc = ((1 / (1 + np.exp(-(w_demo[0] + X_demo @ w_demo[1:]))) > 0.5) == y_demo).mean()
w_demo.round(2), acc
```

**How it works**

- The sigmoid turns a linear score into a probability. The gradient of the log loss is `Xᵀ(p − y) / n`, which is the line inside the loop. Be ready to derive it.
- The learned weights point the same way as the true rule (positive for feature 1, about twice as negative for feature 2), and training accuracy is about 94%.
- Mention what you'd add for real use: feature scaling, L2 regularisation, a stopping rule, and a numerically stable sigmoid.

---

## ML Concept Questions

Answer each in under two minutes: a one-line definition, why it matters, and an example from your own work.

<details>
<summary>Answer: What is the bias-variance trade-off?</summary>

Bias is error from a model too simple to capture the pattern (underfitting: bad on training and test data). Variance is error from a model so flexible it learns noise (overfitting: great on training, worse on test). Adding complexity lowers bias and raises variance. You find the balance with validation data, regularisation and more data, which reduces variance without adding bias.

</details>

<details>
<summary>Answer: How do you detect and fix overfitting?</summary>

Detect it with a gap between training and validation scores, or a learning curve where validation loss rises while training loss keeps falling. Fix it with more data, simpler models, regularisation (L1, L2, dropout, smaller trees), early stopping, data augmentation, or fewer, better features. Always confirm the fix with cross-validation.

</details>

<details>
<summary>Answer: L1 versus L2 regularisation?</summary>

Both add a penalty on the size of the weights. L1 (lasso) penalises absolute values and pushes some weights exactly to zero, so it also selects features. L2 (ridge) penalises squares, shrinks all weights smoothly and handles correlated features better. Elastic net combines them. Scale features first, or the penalty treats them unfairly.

</details>

<details>
<summary>Answer: What is data leakage? Give examples.</summary>

Leakage is information in training that won't exist at prediction time, so validation scores look better than real performance. Examples: scaling or imputing with statistics from the whole dataset, features computed after the outcome (a "refund issued" flag in a churn model), random splits on time series, and the same customer in both train and test. Prevent it with pipelines, time-based splits, group splits, and asking "would I know this at prediction time?" for every feature.

</details>

<details>
<summary>Answer: How do you handle an imbalanced dataset?</summary>

First, pick a metric that reflects the rare class: PR AUC, recall at a fixed precision, or a cost-based metric, not accuracy. Then try class weights, tuning the decision threshold on validation data, or resampling inside the cross-validation loop. Often the threshold alone does most of the work. Check calibration if you need real probabilities.

</details>

<details>
<summary>Answer: Precision, recall, F1, ROC AUC: when do you use which?</summary>

Precision when false alarms are expensive (a team reviews every flag). Recall when misses are expensive (disease screening). F1 balances both when you have no cost information. ROC AUC measures ranking quality across thresholds, but looks flattering when positives are rare; PR AUC is more honest then. Best of all is the business cost of each error type.

</details>

<details>
<summary>Answer: Random forest versus gradient boosting?</summary>

Both are tree ensembles. A random forest trains deep trees in parallel on bootstrapped data and averages them, which mainly reduces variance; it's robust with little tuning. Gradient boosting trains shallow trees one after another, each fixing the previous errors, which reduces bias. It usually scores higher on tabular data, but needs early stopping and tuning, and can overfit noisy labels.

</details>

<details>
<summary>Answer: How does cross-validation work, and when is a plain k-fold wrong?</summary>

The data is split into k folds; the model trains on k−1 and is scored on the remaining fold, k times, and you average the scores. Plain k-fold is wrong for time series (use forward-chaining splits), for grouped data such as several rows per patient (use GroupKFold), and for imbalanced classes without stratification.

</details>

<details>
<summary>Answer: Which models need feature scaling?</summary>

Models that use distances or gradients: k-NN, SVMs, k-means, PCA, linear and logistic regression with regularisation, and neural networks. Tree models (decision trees, random forests, gradient boosting) split on one feature at a time and don't need it.

</details>

<details>
<summary>Answer: How do you deal with missing values?</summary>

First ask why they're missing: at random, or for a reason (a blank income may mean unemployed). Options: drop rows or columns with very little data, impute (median, most frequent, model-based) fitted on training data only, add a "was missing" flag so the model can learn from the pattern, or use a model that handles missing values natively, such as gradient boosting.

</details>

<details>
<summary>Answer: Explain gradient descent to a non-technical person.</summary>

The model starts with random settings and measures how wrong it is. It then works out which direction to nudge each setting to be a little less wrong, takes a small step, and repeats thousands of times, like walking downhill in fog by feeling the slope under your feet. The learning rate is the step size: too big and you overshoot, too small and you never arrive.

</details>

<details>
<summary>Answer: What is a p-value, and what is it not?</summary>

It's the probability of seeing a result at least as extreme as yours if the null hypothesis (no effect) were true. It is not the probability that the null is true, and it says nothing about how big or important the effect is. Report the effect size with a confidence interval, and decide the sample size and significance level before you look at the data.

</details>

<details>
<summary>Answer: Your A/B test shows a significant 2% lift. Would you ship it?</summary>

Check first: was the sample size fixed in advance, or did someone stop when the result looked good? Is the sample ratio as planned (a 50/50 split that came out 52/48 points to a bug)? Did any guardrail metric get worse (refunds, latency)? Does the confidence interval include effects too small to matter? Is the lift stable across segments and over time, given novelty effects? If all of that holds, ship it and keep monitoring.

</details>

---

## ML System Design

Use the same steps for any "design a system that…" question, and say them out loud.

| Step | Questions to answer |
|------|---------------------|
| 1. Clarify the goal | Who uses it? What decision does it drive? What does success look like as a business metric? |
| 2. Frame as ML | Classification, ranking, regression or retrieval? What is one example and its label? |
| 3. Data | Where do labels come from? How much? How fresh? Any privacy limits? |
| 4. Features | What's known at prediction time? User, item and context features; embeddings |
| 5. Model | Start with a simple baseline, then the model you'd actually use, and why |
| 6. Evaluation | Offline metric that tracks the business metric; time-based split; then an A/B test |
| 7. Serving | Batch or real time? Latency budget? Candidate generation then ranking for large catalogues |
| 8. Monitoring | Input drift, prediction drift, label feedback, retraining schedule, fallbacks |

Practise on: a feed or product recommender, fraud detection for payments, search ranking, demand forecasting, and spam or toxic content detection.

---

## Take-Home Assignments

- Read the brief twice and write down what's actually asked. Answer that first, then extras.
- Start with a baseline and a clean train/validation/test split, and say why you chose the metric.
- Keep the notebook runnable top to bottom, or put the code in a small package with a `README`.
- Lead the write-up with the result and the recommendation, then the method, then the limitations and next steps.
- Spend the last 20% of your time on clarity. A reviewer reads twenty of these; make yours easy to skim.

---

## Portfolio & Resume

A good portfolio project has:

- A real question with a clear answer ("Which customers will churn next month, and what would it save?"), not just "I trained XGBoost on Titanic".
- Messy, real data that you cleaned, with the cleaning explained.
- A baseline, a better model, and an honest comparison with error analysis.
- Something running: an API, a dashboard or a scheduled job, even a small one.
- A README that states the problem, the result, how to run it, and what you'd do next.

```text
# Project name: one line on what it does

## Problem      Who has this problem and why it matters
## Data         Source, size, what you cleaned
## Approach     Baseline, final model, why
## Results      The metric that matters, against the baseline; one chart
## Run it       Three commands from clone to result
## Limits       What it doesn't handle; what you'd try next
```

On a resume, write each bullet as action, method, result: "Built a churn model with LightGBM that flags 70% of churners in the top 20% of customers, cutting outreach cost by a third."

---

## Behavioural Questions

Answer with STAR: the Situation, your Task, the Action you took, and the Result (with a number if you can). Prepare five stories that cover: a project you're proud of, a failure and what you learned, a disagreement with a teammate, explaining something technical to a non-technical person, and learning a new tool quickly.

---

## Common Mistakes

- Starting to code before clarifying the question, the inputs and the edge cases.
- Coding in silence. Interviewers grade your reasoning, so think out loud.
- Using accuracy on an imbalanced problem, or not mentioning a baseline.
- Naming algorithms without saying why they fit this problem and what could go wrong.
- A portfolio of tutorial datasets with no question, no baseline and no write-up.
- Skipping behavioural prep. It's often the round that decides between two strong candidates.

---

## Exercises

These are mock interview questions. Set a timer for 20 minutes each, solve them without looking anything up, then open the solution. The check block under each coding question prints ✓ when your answer is right.

### 1. Group anagrams (Python)

Write `group_anagrams(words)` that groups words that are anagrams of each other. Return a list of groups, each sorted alphabetically, with the groups sorted by their first word.

<details>
<summary>Solution</summary>

```python
from collections import defaultdict

def group_anagrams(words):
    groups = defaultdict(list)
    for w in words:
        groups["".join(sorted(w))].append(w)
    return sorted(sorted(g) for g in groups.values())

group_anagrams(["listen", "silent", "enlist", "google", "inlets", "banana", "gogole"])
```

**How it works**

- Two words are anagrams exactly when their sorted letters are equal, so the sorted letters make a perfect dictionary key.
- One pass over the words, sorting each word of length m: O(n · m log m). Comparing every pair of words would be O(n² · m).
- `defaultdict(list)` creates an empty list the first time a key appears, which saves an `if key not in groups` check.

</details>

```python
# Check your answer
assert group_anagrams(["listen", "silent", "enlist", "google", "inlets", "banana", "gogole"]) == \
    [["banana"], ["enlist", "inlets", "listen", "silent"], ["gogole", "google"]]
assert group_anagrams([]) == []
print("✓ Correct")
```

### 2. Duplicate customers (pandas)

Customers signed up twice with the same email written differently. In `signups` below, normalise emails (lowercase, strip spaces, and for Gmail remove dots and anything after `+` in the name part), then store the number of distinct people in `n_people`.

```text
signups = pd.DataFrame({"email": ["Asha.K@gmail.com", " ashak@gmail.com", "asha.k+shop@gmail.com",
                                  "ben@work.io", "Ben@Work.io", "b.en@work.io", "cara@gmail.com"]})
```

<details>
<summary>Solution</summary>

```python
signups = pd.DataFrame({"email": ["Asha.K@gmail.com", " ashak@gmail.com", "asha.k+shop@gmail.com",
                                  "ben@work.io", "Ben@Work.io", "b.en@work.io", "cara@gmail.com"]})

def normalise(email):
    name, domain = email.strip().lower().split("@")
    if domain in ("gmail.com", "googlemail.com"):
        name = name.split("+")[0].replace(".", "")
        domain = "gmail.com"
    return f"{name}@{domain}"

signups["key"] = signups["email"].map(normalise)
n_people = signups["key"].nunique()
signups, n_people
```

**How it works**

- Lowercasing and stripping spaces handle the simple cases. Gmail ignores dots and anything after `+`, so those rules apply only to Gmail addresses.
- `b.en@work.io` stays separate: other providers treat dots as part of the name, so it may really be a different person. Saying this out loud is what the interviewer is looking for.
- In a real dedupe you'd also compare names, phones and addresses, and review borderline matches.

</details>

```python
# Check your answer
assert n_people == 4, f"Asha (3 rows), ben@work.io (2 rows), b.en@work.io and Cara: 4 people, got {n_people}"
print("✓ Correct")
```

### 3. Departments above the company average (SQL)

Using `employees`, return each department whose average salary is above the company-wide average, with columns `dept` and `avg_salary`, highest first. Store the result in `rich_depts`.

<details>
<summary>Solution</summary>

```python
rich_depts = sql("""
    SELECT dept, AVG(salary) AS avg_salary
    FROM employees
    GROUP BY dept
    HAVING AVG(salary) > (SELECT AVG(salary) FROM employees)
    ORDER BY avg_salary DESC
""")
rich_depts
```

**How it works**

- `HAVING` filters groups after aggregation, which `WHERE` can't do.
- The subquery computes the company average over all employees once. Note it differs from the average of department averages, because departments have different sizes. Mention which one the question means.

</details>

```python
# Check your answer
assert list(rich_depts["dept"]) == ["data", "eng"] and np.isclose(rich_depts["avg_salary"].iloc[0], 140)
print("✓ Correct")
```

### 4. k-means from scratch (NumPy)

Write `kmeans(X, k, n_iter=20, seed=0)` that returns `(centres, labels)`. Pick a random first centre, then each next centre as the point farthest from the centres chosen so far. Then alternate: assign each point to its nearest centre, and move each centre to the mean of its points.

<details>
<summary>Solution</summary>

```python
def kmeans(X, k, n_iter=20, seed=0):
    rng_km = np.random.default_rng(seed)
    centres = [X[rng_km.integers(len(X))]]
    while len(centres) < k:                                                # farthest-point start
        gaps = ((X[:, None, :] - np.array(centres)[None]) ** 2).sum(axis=2).min(axis=1)
        centres.append(X[gaps.argmax()])
    centres = np.array(centres)
    for _ in range(n_iter):
        dists = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)     # (n, k)
        labels = dists.argmin(axis=1)
        new = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres, labels

blob_rng = np.random.default_rng(1)
X_km = np.vstack([blob_rng.normal(c, 0.5, size=(100, 2)) for c in [(0, 0), (5, 5), (0, 6)]])
centres_km, labels_km = kmeans(X_km, 3)
np.sort(centres_km.round(1), axis=0)
```

**How it works**

- Starting centres far apart matters. With purely random starts, two centres can land in the same cluster and never leave, which is a local minimum. scikit-learn uses k-means++, a randomised version of the farthest-point idea, plus several restarts.
- Broadcasting computes every point-to-centre distance at once, and `argmin` assigns each point to its closest centre.
- Each centre then moves to the mean of its points. The loop stops early when the centres stop moving.
- Mention the other weaknesses: you have to choose k, scale the features first, and k-means assumes round clusters of similar size.

</details>

```python
# Check your answer
found = np.array(sorted(map(tuple, centres_km.round(0))))
assert np.allclose(found, [[0, 0], [0, 6], [5, 5]], atol=1), f"Centres should land near (0,0), (0,6) and (5,5), got {found.tolist()}"
assert len(set(labels_km)) == 3
print("✓ Correct")
```

### 5. How many users does the test need? (statistics)

The checkout converts at 5%. The team wants to detect an increase to 6% with 80% power at a 5% significance level, using a two-sided test. Store the users needed per group in `n_per_group`, rounded up to a whole number.

<details>
<summary>Solution</summary>

```python
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

effect = proportion_effectsize(0.06, 0.05)          # Cohen's h for 6% vs 5%
n_per_group = int(np.ceil(NormalIndPower().solve_power(effect_size=effect, alpha=0.05, power=0.8)))
round(effect, 4), n_per_group
```

**How it works**

- Small differences between small rates need large samples: detecting 5% → 6% takes roughly 8,000 users in each group.
- Power is the chance of detecting the effect if it's really there. At 80%, one real effect in five is missed.
- Say what drives the number: halving the detectable difference roughly quadruples the sample size. This is why teams agree on the minimum effect worth detecting before the test starts.

</details>

```python
# Check your answer
assert 7500 < n_per_group < 8500, f"Expected about 8,000 per group, got {n_per_group}"
print("✓ Correct")
```

### 6. "Our fraud model is 99.5% accurate." (concepts)

A colleague is proud of this number. What do you ask, and what would you measure instead?

<details>
<summary>Answer</summary>

- Ask for the fraud rate first. If 0.5% of transactions are fraud, predicting "not fraud" for everything is also 99.5% accurate, so the number says nothing.
- Measure recall (how much fraud is caught) and precision (how many flags are real) at the threshold the team uses, PR AUC for ranking quality, and ideally money: fraud losses prevented against the cost of reviewing false alarms.
- Ask how the data was split. Fraud changes over time, so the test set should come after the training period, and the same card or customer shouldn't appear on both sides.

</details>
