# Statistics for ML Cheat Sheet

> Distributions, hypothesis tests, confidence intervals, A/B tests and regression inference with SciPy and statsmodels.

---

## Setup

```python
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
data = pd.Series(rng.normal(50, 10, 200))
group1 = rng.normal(50, 10, 80)
group2 = rng.normal(54, 10, 90)
group3 = rng.normal(52, 10, 70)
before = rng.normal(70, 8, 40)
after = before + rng.normal(2, 4, 40)
x = rng.normal(0, 1, 150)
y = 0.6 * x + rng.normal(0, 0.8, 150)
df = pd.DataFrame({
    "gender":   rng.choice(["F", "M"], 300),
    "purchase": rng.choice(["yes", "no"], 300, p=[0.3, 0.7]),
    "spend":    rng.gamma(2, 50, 300),
})
```

---

## Descriptive Statistics

```python
data.mean(), data.median(), data.mode()[0]
data.std(), data.var()             # pandas uses ddof=1 (sample). NumPy defaults to ddof=0
data.sem()                         # standard error of the mean = std / sqrt(n)
stats.iqr(data)                    # Q3 - Q1
data.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
stats.skew(data)                   # 0 = symmetric, > 0 = long right tail
stats.kurtosis(data)               # excess kurtosis: 0 for a normal distribution
stats.trim_mean(data, 0.1)         # mean without the top and bottom 10%
data.std() / data.mean()           # coefficient of variation
data.describe(percentiles=[0.1, 0.5, 0.9])
```

---

## Distributions

Every SciPy distribution has the same methods.

| Method | Meaning |
|--------|---------|
| `pdf(x)` / `pmf(k)` | Density (continuous) / probability (discrete) at a point |
| `cdf(x)` | P(X ≤ x) |
| `sf(x)` | P(X > x) = 1 − cdf. More accurate in the far tail |
| `ppf(q)` | Inverse CDF: the value with probability q below it |
| `rvs(size=, random_state=)` | Random samples |
| `fit(data)` | Estimate parameters from data |

```python
from scipy.stats import norm, t, chi2, binom, poisson, expon, uniform, lognorm, beta

norm.cdf(1.96)                     # 0.975
norm.ppf(0.975)                    # 1.96: the z for a 95% two-sided interval
norm(loc=100, scale=15).sf(130)    # P(IQ > 130) ≈ 0.023
t.ppf(0.975, df=10)                # 2.23: wider than 1.96 for small samples
binom.pmf(3, n=10, p=0.5)          # P(exactly 3 heads in 10 flips)
binom.cdf(3, n=10, p=0.5)          # P(at most 3)
poisson.pmf(2, mu=1.5)             # P(2 events) when the average is 1.5
expon(scale=10).cdf(5)             # P(wait < 5) when mean wait is 10
mu, sigma = norm.fit(data)         # estimate parameters

# 68-95-99.7 rule
[round(norm.cdf(k) - norm.cdf(-k), 4) for k in (1, 2, 3)]   # [0.6827, 0.9545, 0.9973]
```

| Distribution | Models | Example |
|--------------|--------|---------|
| Normal | Sums of many small effects | Heights, measurement error |
| Student's t | Means of small samples | Confidence intervals, t-tests |
| Binomial | Successes in n yes/no trials | Conversions out of n visitors |
| Poisson | Counts per interval | Orders per hour |
| Exponential | Time between events | Time to next order |
| Log-normal | Positive, right-skewed values | Income, prices |
| Beta | Probabilities between 0 and 1 | Conversion rate uncertainty |
| Chi-squared | Sums of squared normals | Variance and independence tests |

---

## Central Limit Theorem

Means of samples are close to normal even when the data is not.

```python
skewed = rng.exponential(scale=2, size=100_000)
sample_means = [rng.choice(skewed, 30).mean() for _ in range(2000)]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].hist(skewed, bins=60); axes[0].set_title("Data: exponential")
axes[1].hist(sample_means, bins=40); axes[1].set_title("Means of n=30: about normal")
fig.tight_layout()
```

---

## Hypothesis Testing in Five Steps

1. State H₀ (no effect) and H₁ (an effect).
2. Choose α before looking at the data (usually 0.05).
3. Pick a test that matches the data type and design (see the table at the end).
4. Compute the test statistic and p-value.
5. If p < α, reject H₀. Report the effect size and a confidence interval too.

**p-value:** if H₀ were true, the probability of a result at least this extreme.

It is **not** the probability that H₀ is true, and it says nothing about how big or important the effect is.

| | H₀ true | H₀ false |
|--|--|--|
| Reject H₀ | Type I error (α, false positive) | Correct (power = 1 − β) |
| Keep H₀ | Correct | Type II error (β, false negative) |

---

## Testing Normality

```python
stats.shapiro(data)                 # good up to a few thousand rows
stats.normaltest(data)              # D'Agostino K², needs n ≥ 20
stats.anderson(data, dist="norm", method="interpolate")   # method= needs SciPy 1.17+

# KS against a normal with parameters estimated from the data needs the Lilliefors correction
from statsmodels.stats.diagnostic import lilliefors
lilliefors(data)                    # (statistic, p-value)

fig, ax = plt.subplots(figsize=(5, 5))
stats.probplot(data, dist="norm", plot=ax)   # Q-Q plot: points on the line = normal
```

With large samples every test rejects normality for tiny deviations. Look at the Q-Q plot, and remember t-tests are robust to mild non-normality when n is large.

---

## Comparing Means

```python
stats.ttest_1samp(data, popmean=50)                 # is the mean 50?
stats.ttest_ind(group1, group2, equal_var=False)    # Welch's t-test: two independent groups (default choice)
stats.ttest_rel(before, after)                      # paired: same subjects measured twice
stats.ttest_ind(group1, group2, alternative="less") # one-sided: is mean1 < mean2?

stats.f_oneway(group1, group2, group3)              # one-way ANOVA: 3+ groups

# Which pairs differ after ANOVA?
res = stats.tukey_hsd(group1, group2, group3)
print(res)

# Effect size: Cohen's d with a pooled standard deviation
def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / pooled

cohens_d(group2, group1)     # |d| ≈ 0.2 small, 0.5 medium, 0.8 large
```

---

## Non-parametric Tests

No normality assumption. They compare ranks, not raw values.

```python
stats.mannwhitneyu(group1, group2, alternative="two-sided")   # 2 independent groups
stats.wilcoxon(before, after)                                 # paired
stats.kruskal(group1, group2, group3)                         # 3+ groups
stats.ks_2samp(group1, group2)                                # do two samples share a distribution?
```

---

## Categorical Data

```python
table = pd.crosstab(df["gender"], df["purchase"])
chi2_stat, p, dof, expected = stats.chi2_contingency(table)
print(f"χ² = {chi2_stat:.2f}, p = {p:.3f}, dof = {dof}")
(expected < 5).any()                             # if True, the chi-squared approximation is shaky

stats.fisher_exact([[8, 2], [1, 5]])             # exact test for small 2x2 tables
stats.chisquare([18, 22, 20, 40], f_exp=[25, 25, 25, 25])   # goodness of fit to expected counts

# Effect size: Cramér's V (0 = no association, 1 = perfect)
n = table.to_numpy().sum()
cramers_v = np.sqrt(chi2_stat / (n * (min(table.shape) - 1)))
```

---

## Correlation

```python
stats.pearsonr(x, y)          # linear relationship
stats.spearmanr(x, y)         # monotonic relationship, uses ranks, robust to outliers
stats.kendalltau(x, y)        # ranks, better with small samples and many ties
stats.pearsonr(x, y).confidence_interval(confidence_level=0.95)

pd.DataFrame({"x": x, "y": y}).corr(method="spearman")
```

Rough guide for |r|: below 0.3 weak, 0.3 to 0.7 moderate, above 0.7 strong. Correlation does not imply causation, and r near 0 does not rule out a non-linear relationship.

---

## Confidence Intervals

```python
# Mean (t-based)
n, mean, se = len(data), data.mean(), stats.sem(data)
stats.t.interval(0.95, df=n - 1, loc=mean, scale=se)

# Proportion
from statsmodels.stats.proportion import proportion_confint
proportion_confint(count=45, nobs=200, alpha=0.05, method="wilson")   # good default
proportion_confint(count=45, nobs=200, alpha=0.05, method="beta")     # Clopper-Pearson (exact, conservative)

# Bootstrap: any statistic, no distribution assumptions
res = stats.bootstrap((data.to_numpy(),), np.median, confidence_level=0.95,
                      n_resamples=5000, random_state=42)
res.confidence_interval

# Difference in means between two groups
res = stats.bootstrap((group2, group1), lambda a, b: np.mean(a) - np.mean(b),
                      n_resamples=5000, random_state=42)
res.confidence_interval
```

A 95% CI means: if you repeated the study many times, 95% of the intervals built this way would contain the true value.

---

## Multiple Testing

Running 20 tests at α = 0.05 gives about one false positive by chance.

```python
from statsmodels.stats.multitest import multipletests

p_values = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]
reject, p_adj, _, _ = multipletests(p_values, alpha=0.05, method="fdr_bh")   # Benjamini-Hochberg
multipletests(p_values, alpha=0.05, method="bonferroni")[0]                  # strictest
```

---

## A/B Testing

```python
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize, confint_proportions_2indep
from statsmodels.stats.power import NormalIndPower, TTestIndPower

# 1. Sample size BEFORE the test: detect 10% -> 12% conversion
effect = proportion_effectsize(0.12, 0.10)
n_per_group = NormalIndPower().solve_power(effect_size=effect, alpha=0.05, power=0.8)
print(f"Need {int(np.ceil(n_per_group))} users per group")

# Same idea for means
TTestIndPower().solve_power(effect_size=0.3, alpha=0.05, power=0.8)

# 2. Analyse AFTER collecting the planned sample
conv = np.array([130, 100])          # treatment, control
nobs = np.array([1000, 1000])
z, p = proportions_ztest(conv, nobs)
low, high = confint_proportions_2indep(conv[0], nobs[0], conv[1], nobs[1])   # CI for the difference
lift = (conv[0] / nobs[0]) / (conv[1] / nobs[1]) - 1
print(f"p = {p:.4f}, difference CI = [{low:.3f}, {high:.3f}], lift = {lift:.1%}")
```

### Bayesian A/B (Beta-Binomial)

```python
a = rng.beta(1 + conv[0], 1 + nobs[0] - conv[0], 100_000)   # posterior of treatment rate
b = rng.beta(1 + conv[1], 1 + nobs[1] - conv[1], 100_000)   # posterior of control rate
print(f"P(treatment beats control) = {(a > b).mean():.3f}")
print(f"Expected lift = {np.mean(a / b - 1):.1%}")
```

A/B rules: fix the sample size in advance, don't stop early when p dips below 0.05 ("peeking"), randomize at the user level, and check that both groups got the expected traffic split.

---

## Regression Inference with statsmodels

scikit-learn predicts. statsmodels also gives standard errors, p-values and confidence intervals for each coefficient.

```python
import statsmodels.formula.api as smf

reg = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200),
                    "group": rng.choice(["a", "b"], 200)})
reg["y"] = 2 + 1.5 * reg["x1"] - 0.5 * reg["x2"] + (reg["group"] == "b") * 0.8 + rng.normal(size=200)
reg["clicked"] = (reg["y"] + rng.normal(size=200) > 2).astype(int)

ols = smf.ols("y ~ x1 + x2 + C(group)", data=reg).fit()
print(ols.summary())
ols.params, ols.pvalues, ols.conf_int(), ols.rsquared_adj

logit = smf.logit("clicked ~ x1 + x2", data=reg).fit(disp=0)
np.exp(logit.params)                     # odds ratios

# Multicollinearity check: VIF > 5-10 is a warning sign
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
Xv = sm.add_constant(reg[["x1", "x2"]])
[variance_inflation_factor(Xv.values, i) for i in range(1, Xv.shape[1])]
```

---

## Bayes' Theorem

P(A | B) = P(B | A) · P(A) / P(B)

```python
prior = 0.001                   # 0.1% of people have the disease
sensitivity = 0.99              # P(positive | disease)
false_pos_rate = 0.05           # P(positive | healthy)

p_positive = sensitivity * prior + false_pos_rate * (1 - prior)
posterior = sensitivity * prior / p_positive
print(f"P(disease | positive) = {posterior:.1%}")   # about 1.9%: rare conditions mean many false alarms
```

---

## Key Formulas

| Formula | Meaning |
|---------|---------|
| P(A ∩ B) = P(A) · P(B ∣ A) | Multiplication rule |
| P(A ∪ B) = P(A) + P(B) − P(A ∩ B) | Addition rule |
| E[aX + b] = a·E[X] + b | Linearity of expectation |
| Var(X) = E[X²] − (E[X])² | Variance |
| Var(aX + b) = a²·Var(X) | Scaling a variable |
| Cov(X, Y) = E[XY] − E[X]·E[Y] | Covariance |
| r = Cov(X, Y) / (σₓ · σᵧ) | Pearson correlation |
| SE = σ / √n | Standard error of the mean |
| z = (x̄ − μ) / SE | z statistic |
| CI = x̄ ± z\* · SE | Confidence interval (large n) |

---

## Which Test?

| Question | Data | Parametric | Non-parametric |
|----------|------|-----------|----------------|
| Is the mean equal to a value? | 1 numeric sample | One-sample t-test | Wilcoxon signed-rank |
| Do 2 independent groups differ? | Numeric | Welch's t-test | Mann-Whitney U |
| Did the same subjects change? | Paired numeric | Paired t-test | Wilcoxon signed-rank |
| Do 3+ groups differ? | Numeric | One-way ANOVA (+ Tukey HSD) | Kruskal-Wallis |
| Are two categorical variables related? | Counts | Chi-squared | Fisher's exact (small counts) |
| Do two proportions differ? | Successes / trials | Two-proportion z-test | Fisher's exact |
| Are two numeric variables related? | Numeric pairs | Pearson | Spearman / Kendall |
| Does the data follow a distribution? | 1 sample | Shapiro-Wilk, Lilliefors | KS, Anderson-Darling |

---

## Common Mistakes

- Reading p > 0.05 as "no effect". It means the data couldn't rule out no effect. Check power.
- Reporting only p-values. Always add the effect size and a confidence interval.
- Running many tests (or peeking repeatedly) without correcting for it.
- Using an independent t-test on paired data, or the reverse.
- Treating statistical significance as practical importance. With huge n, trivial effects become "significant".
- Running a KS test against a normal whose mean and std came from the same data. Use Lilliefors.
