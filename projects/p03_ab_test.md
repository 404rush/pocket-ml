# Project: A/B Test Analysis

> Plan, check and analyse an experiment on a new checkout page, then write a decision the product team can act on. Uses stage 3: power, hypothesis tests, confidence intervals, the bootstrap and multiple testing.

---

## What You'll Build

An online shop tested a redesigned checkout page. Half the visitors saw the old page (`control`), half the new one (`treatment`). The product manager asks: "Did it work? Should we ship it?"

You'll size the test before it runs, check the data for the problems that invalidate tests, measure the effect on conversion and revenue with honest uncertainty, look at segments without fooling yourself, and write a short decision memo. Plan on 4 to 6 hours.

---

## Step 1: Size the Test Before It Runs

```python
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest, confint_proportions_2indep
from statsmodels.stats.multitest import multipletests

baseline, target = 0.080, 0.088          # 8% today; the smallest lift worth shipping is to 8.8% (+10%)
effect = proportion_effectsize(target, baseline)
n_needed = int(np.ceil(NormalIndPower().solve_power(effect_size=effect, alpha=0.05, power=0.8)))
n_needed
```

**How it works**

- The minimum detectable effect is a business decision: the smallest improvement worth the cost of shipping and maintaining the new page. Here that's 8% → 8.8%.
- With 5% significance and 80% power, the calculation says how many users each group needs. Running with fewer means a real 10% lift would often go undetected.
- Fixing the sample size up front, and analysing once when it's reached, is what makes the p-value valid. Step 7 shows what happens if you don't.

---

## Step 2: Load the Experiment Data

```python
rng = np.random.default_rng(3)
n_users = 2 * 19_000
log = pd.DataFrame({
    "user_id": np.arange(n_users),
    "group": rng.choice(["control", "treatment"], n_users),
    "device": rng.choice(["mobile", "desktop"], n_users, p=[0.65, 0.35]),
})
base = np.where(log["device"] == "mobile", 0.070, 0.098)
lift = np.where(log["group"] == "treatment", np.where(log["device"] == "mobile", 1.16, 1.03), 1.0)
log["converted"] = rng.random(n_users) < base * lift
log["revenue"] = np.where(log["converted"], rng.gamma(2.2, 900, n_users).round(2), 0.0)
log.groupby("group").agg(users=("user_id", "size"), conv_rate=("converted", "mean"), rev_per_user=("revenue", "mean"))
```

**How it works**

- Each row is one user: which page they saw, their device, whether they bought, and how much they spent (0 if they didn't buy).
- The generator hides a true effect that's bigger on mobile than on desktop. Your analysis has to find that without being told.
- Revenue is very skewed: most users spend nothing, and a few spend a lot. That matters for which test you use.

---

## Step 3: Check the Data Before the Result

```python
counts = log["group"].value_counts()
srm_p = stats.chisquare(counts.values).pvalue                   # expected: an even split
dupes = log["user_id"].duplicated().sum()
device_mix = pd.crosstab(log["group"], log["device"], normalize="index").round(3)

print(counts.to_dict(), f"sample ratio p = {srm_p:.3f}", f"duplicate users = {dupes}")
device_mix
```

**How it works**

- A sample ratio mismatch (SRM) test checks whether the split is as planned. A tiny p-value (below 0.001) means users were lost or misassigned in one group, often by a bug, and the results can't be trusted. Stop and investigate.
- Each user must appear once, in one group. Users in both groups blur the difference.
- The device mix should be the same in both groups. If it isn't, randomisation went wrong.
- These checks come first on purpose: once you've seen a nice result, it's tempting to skip them.

```python
# Check your answer
assert srm_p > 0.001, "No sample ratio mismatch expected in this data"
assert dupes == 0 and abs(device_mix.loc["control", "mobile"] - device_mix.loc["treatment", "mobile"]) < 0.02
print("✓ Correct")
```

---

## Step 4: The Main Result: Conversion

```python
conv = log.groupby("group")["converted"].agg(["sum", "count"])
x_t, n_t = conv.loc["treatment"]
x_c, n_c = conv.loc["control"]
rate_t, rate_c = x_t / n_t, x_c / n_c

z, p_conv = proportions_ztest([x_t, x_c], [n_t, n_c])
ci_low, ci_high = confint_proportions_2indep(x_t, n_t, x_c, n_c, compare="diff")
rel_lift = rate_t / rate_c - 1

print(f"control {rate_c:.2%}, treatment {rate_t:.2%}, lift {rel_lift:+.1%}")
print(f"difference {rate_t - rate_c:+.2%} points (95% CI {ci_low:+.2%} to {ci_high:+.2%}), p = {p_conv:.4f}")
```

**How it works**

- The two-proportion z-test asks whether the gap in conversion rates is bigger than chance would produce with this many users.
- The confidence interval for the difference is the most useful number for the decision: it shows the range of effects consistent with the data. If even the low end is worth shipping for, the decision is easy.
- Report both the absolute difference (percentage points) and the relative lift (%). "+0.8 points" and "+10%" describe the same change, and people mix them up constantly.

```python
# Check your answer
assert p_conv < 0.05 and ci_low > 0, "The new page should improve conversion"
assert 0.05 < rel_lift < 0.2
print("✓ Correct")
```

---

## Step 5: Revenue Per User

```python
rev_t = log.loc[log["group"] == "treatment", "revenue"].to_numpy()
rev_c = log.loc[log["group"] == "control", "revenue"].to_numpy()
welch = stats.ttest_ind(rev_t, rev_c, equal_var=False)

boot = np.random.default_rng(0)
diffs = np.array([boot.choice(rev_t, rev_t.size).mean() - boot.choice(rev_c, rev_c.size).mean()
                  for _ in range(3000)])
rev_ci = np.percentile(diffs, [2.5, 97.5])

print(f"revenue per user: control ₹{rev_c.mean():.2f}, treatment ₹{rev_t.mean():.2f}")
print(f"Welch p = {welch.pvalue:.4f}; bootstrap 95% CI for the difference: ₹{rev_ci[0]:.2f} to ₹{rev_ci[1]:.2f}")
```

**How it works**

- Revenue per user includes the zeros, so it combines "more people buy" and "buyers spend more" into the number the business cares about.
- With thousands of users the t-test is fine even for skewed data, thanks to the central limit theorem. The bootstrap gives a second opinion that assumes nothing about the shape.
- If conversion rises but revenue per user doesn't, the new page might be pulling in smaller orders. Always check the money metric, not only the click metric.

---

## Step 6: Segments, Carefully

```python
rows = []
for device, d in log.groupby("device"):
    c = d.groupby("group")["converted"].agg(["sum", "count"])
    _, p = proportions_ztest(c["sum"][["treatment", "control"]], c["count"][["treatment", "control"]])
    rates = c["sum"] / c["count"]
    rows.append({"device": device, "control": rates["control"], "treatment": rates["treatment"],
                 "lift": rates["treatment"] / rates["control"] - 1, "p_raw": p})
segments = pd.DataFrame(rows).set_index("device")
segments["p_holm"] = multipletests(segments["p_raw"], method="holm")[1]
segments.round(4)
```

**How it works**

- Every extra segment you test is another chance of a false positive. With 20 segments, one will look "significant" at 5% by luck alone.
- The Holm correction adjusts the p-values for the number of tests, so you can still look at segments without fooling yourself.
- Here the lift is clearly on mobile and much smaller on desktop. Treat segment results as ideas for the next test, especially when they weren't planned before the experiment.

```python
# Check your answer
assert segments.loc["mobile", "lift"] > segments.loc["desktop", "lift"], "The effect should be larger on mobile"
assert (segments["p_holm"] >= segments["p_raw"]).all()
print("✓ Correct")
```

---

## Step 7: Why You Mustn't Peek

```python
def peeking_false_positive_rate(n_sims=400, n_per_group=8000, looks=10, seed=1):
    sim = np.random.default_rng(seed)
    hits_once = hits_peeking = 0
    checkpoints = np.linspace(n_per_group / looks, n_per_group, looks).astype(int)
    for _ in range(n_sims):
        a = sim.random(n_per_group) < 0.08          # A/A test: no real difference
        b = sim.random(n_per_group) < 0.08
        ps = [proportions_ztest([a[:k].sum(), b[:k].sum()], [k, k])[1] for k in checkpoints]
        hits_once += ps[-1] < 0.05                  # analyse once at the end
        hits_peeking += min(ps) < 0.05              # stop at the first "significant" look
    return hits_once / n_sims, hits_peeking / n_sims

fp_once, fp_peeking = peeking_false_positive_rate()
fp_once, fp_peeking
```

**How it works**

- This simulates 400 tests where both groups are identical, so every "win" is a false positive.
- Analysing once at the end gives about the promised 5% (3% in this run of 400). Checking ten times and stopping at the first p < 0.05 gives several times as many false wins, close to 20%.
- If the team needs to monitor a test as it runs, use a method designed for it (sequential testing or a Bayesian approach) rather than repeated z-tests.

```python
# Check your answer
assert fp_once < 0.09 and fp_peeking > 1.5 * fp_once, "Peeking should inflate false positives"
print("✓ Correct")
```

---

## Step 8: Write the Decision

```python
memo = f"""Checkout redesign: ship it on mobile first.

Result: conversion went from {rate_c:.2%} to {rate_t:.2%} ({rel_lift:+.1%}; 95% CI {ci_low:+.2%} to {ci_high:+.2%} points, p = {p_conv:.3f}).
Revenue per user moved by ₹{rev_t.mean() - rev_c.mean():+.2f} (95% CI ₹{rev_ci[0]:.2f} to ₹{rev_ci[1]:.2f}){'.' if rev_ci[0] > 0 else ', so the revenue gain is not confirmed yet; keep tracking it after launch.'}
Most of the gain is on mobile ({segments.loc['mobile', 'lift']:+.0%}); desktop is {segments.loc['desktop', 'lift']:+.0%} and not clearly different from zero.
Checks passed: even split (p = {srm_p:.2f}), no duplicate users, same device mix in both groups.
Sample size of {n_needed:,} per group was set before the test; it was analysed once.
Next: ship to all mobile users, and run a follow-up desktop test aimed at a smaller lift."""
print(memo)
```

**How it works**

- The memo opens with the decision, then the evidence, then the checks, then the next step. Most readers stop after the first line, so put the answer there.
- Intervals, not just p-values, let the reader judge whether the effect is big enough to matter. Here conversion clearly rose, but the revenue interval still includes zero, and the memo says so plainly.
- Listing the checks you ran shows the result is trustworthy, and it answers the first question a careful reviewer will ask.

---

## Make It Yours

- Add a guardrail metric, such as the share of orders refunded within 30 days, and check that it didn't get worse.
- Use CUPED: adjust each user's revenue with their spend before the test to shrink the confidence interval.
- Analyse the same data with a Bayesian beta-binomial model and report the probability that treatment beats control.

## Put It in Your Portfolio

Interviewers for data science and product analytics roles ask about A/B tests more than almost anything else. Publish the notebook with the memo at the top, and include the peeking simulation. It shows you understand why the rules exist, not just what they are.
