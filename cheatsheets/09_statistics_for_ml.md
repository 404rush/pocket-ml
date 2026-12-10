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

**How it works**

- `scipy.stats` holds distributions and statistical tests; `statsmodels` (used later) adds regression with p-values, power analysis and more.
- The sample data covers each kind of test below: one numeric sample, three groups with slightly different means, a before/after pair from the same 40 people, two related variables `x` and `y`, and a table of categories.
- `after` is built from `before` plus a small improvement, so it's genuinely **paired** data.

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

**How it works**

- Mean, median and mode describe the centre; when the mean is well above the median, the data has a long right tail.
- `std()` and `var()` describe spread. pandas divides by n − 1 (the sample formula) while NumPy divides by n unless you pass `ddof=1`, so the two can differ slightly.
- `sem()` is the standard error of the mean: how much the mean itself would vary between samples. Confidence intervals are built from it.
- `iqr`, quantiles and `trim_mean` are robust alternatives that outliers barely affect.
- Skewness measures lopsidedness and kurtosis measures how heavy the tails are (0 for a normal distribution in SciPy's convention).
- The coefficient of variation (std / mean) compares spread across variables measured in different units.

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

**How it works**

- Every SciPy distribution has the same methods (see the table above), so learning one teaches you all of them.
- `norm.cdf(1.96)` is the share of a standard normal below 1.96 (0.975), and `norm.ppf(0.975)` goes the other way, returning 1.96, the number behind 95% intervals.
- `norm(loc=100, scale=15).sf(130)` "freezes" a normal with mean 100 and standard deviation 15, then gives the share above 130 (about 2.3%).
- The t distribution's 2.23 for 10 degrees of freedom is wider than 1.96 because small samples are less certain.
- `binom` and `poisson` answer counting questions, `expon` waiting-time questions, and `fit` estimates a distribution's parameters from data.
- The last line checks the 68-95-99.7 rule: the share of a normal distribution within 1, 2 and 3 standard deviations.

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

**How it works**

- We draw 2,000 samples of 30 values each from a very skewed (exponential) population and record each sample's mean.
- The left histogram shows the skewed data; the right shows the sample means, which form a near-normal bell shape.
- That's the **Central Limit Theorem**, and it's why t-tests and confidence intervals for means work even when the raw data isn't normal, as long as samples aren't tiny.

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

**How it works**

- `shapiro`, `normaltest` and `anderson` test whether data looks normal; a small p-value means "probably not normal". `method="interpolate"` gives Anderson-Darling a p-value (SciPy 1.17+).
- `lilliefors` is the correct Kolmogorov-Smirnov test when the mean and standard deviation were estimated from the same data.
- `probplot` draws a **Q-Q plot**: points along the straight line mean normal; curves at the ends mean heavy or light tails. With big samples, trust the plot more than the tests, which flag tiny harmless deviations.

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

**How it works**

- `ttest_1samp` asks whether the mean differs from a given value (50).
- `ttest_ind(..., equal_var=False)` is **Welch's t-test** for two independent groups. It doesn't assume equal variances, so it's the safer default.
- `ttest_rel` is for paired data (the same people measured twice); it tests the average **difference**, which is much more sensitive than comparing two groups.
- `alternative="less"` makes a one-sided test, only when the direction was decided before seeing the data.
- `f_oneway` (ANOVA) tests whether any of 3+ group means differ, and `tukey_hsd` then tells you which pairs differ while controlling false positives.
- `cohens_d` measures the size of the difference in standard deviations, which tells you whether a significant result is big enough to matter.

---

## Non-parametric Tests

No normality assumption. They compare ranks, not raw values.

```python
stats.mannwhitneyu(group1, group2, alternative="two-sided")   # 2 independent groups
stats.wilcoxon(before, after)                                 # paired
stats.kruskal(group1, group2, group3)                         # 3+ groups
stats.ks_2samp(group1, group2)                                # do two samples share a distribution?
```

**How it works**

- These **non-parametric** tests compare ranks instead of raw values, so they don't need normality and resist outliers.
- `mannwhitneyu` replaces the independent t-test, `wilcoxon` the paired t-test and `kruskal` one-way ANOVA. `ks_2samp` checks whether two samples come from the same distribution, looking at the whole shape and not just the centre.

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

**How it works**

- `pd.crosstab` counts each combination of gender and purchase, the input for categorical tests.
- `chi2_contingency` tests whether the two variables are related. It also returns the counts **expected** if they were unrelated; when any expected count is below 5, the approximation is unreliable.
- `fisher_exact` is the exact alternative for small 2x2 tables.
- `chisquare` checks whether observed counts match expected ones (goodness of fit), for example whether traffic was split evenly.
- **Cramér's V** turns the chi-squared statistic into an effect size from 0 to 1.

---

## Correlation

```python
stats.pearsonr(x, y)          # linear relationship
stats.spearmanr(x, y)         # monotonic relationship, uses ranks, robust to outliers
stats.kendalltau(x, y)        # ranks, better with small samples and many ties
stats.pearsonr(x, y).confidence_interval(confidence_level=0.95)

pd.DataFrame({"x": x, "y": y}).corr(method="spearman")
```

**How it works**

- `pearsonr` measures linear association, `spearmanr` monotonic association using ranks (robust to outliers and curves) and `kendalltau` a rank measure that behaves well with ties and small samples.
- Each returns the coefficient and a p-value; `confidence_interval` adds a range for Pearson's r.
- `DataFrame.corr(method="spearman")` computes a whole correlation table at once.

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

**How it works**

- A t-based interval for the mean uses the sample mean, the standard error and the t distribution with n − 1 degrees of freedom.
- For a proportion (45 successes out of 200), the **Wilson** interval is a good default; `method="beta"` is the exact Clopper-Pearson interval, which is slightly wider.
- `stats.bootstrap` resamples the data thousands of times and recomputes the statistic, giving an interval for anything (here the median) without formulas or assumptions.
- The second bootstrap passes two samples and a function of both, giving an interval for the difference in means between groups.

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

**How it works**

- Each test at α = 0.05 has a 5% chance of a false positive, so testing many things finds "significant" results by chance alone.
- `multipletests` adjusts the p-values. `fdr_bh` (Benjamini-Hochberg) controls the share of false discoveries and is the usual choice; `bonferroni` is the strictest and suits a few critical tests.
- `reject` says which results survive correction, and `p_adj` holds the adjusted p-values.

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

**How it works**

- **Plan first**: `proportion_effectsize(0.12, 0.10)` converts the lift you want to detect into a standardised effect, and `solve_power` returns the users needed per group for 80% power at α = 0.05. Small lifts need large samples.
- `TTestIndPower` does the same calculation when comparing means.
- **Analyse after**: `proportions_ztest` compares the two conversion rates, `confint_proportions_2indep` gives a confidence interval for the difference, and lift is the relative improvement.
- Report all three: the p-value says whether the difference is likely real, the interval and lift say how big it is.

### Bayesian A/B (Beta-Binomial)

```python
a = rng.beta(1 + conv[0], 1 + nobs[0] - conv[0], 100_000)   # posterior of treatment rate
b = rng.beta(1 + conv[1], 1 + nobs[1] - conv[1], 100_000)   # posterior of control rate
print(f"P(treatment beats control) = {(a > b).mean():.3f}")
print(f"Expected lift = {np.mean(a / b - 1):.1%}")
```

**How it works**

- The Bayesian version models each conversion rate with a **Beta** distribution: start from Beta(1, 1), which is uniform, then add successes and failures.
- Drawing 100,000 samples from each posterior and comparing them directly answers the question people usually mean: "what's the probability the treatment is better?"
- The expected lift is the average of the ratio across those samples. Many teams find these numbers easier to act on than p-values.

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

**How it works**

- We build data with known effects (intercept 2, x1 1.5, x2 −0.5, group b +0.8), so you can check the output recovers them.
- The formula `"y ~ x1 + x2 + C(group)"` reads "y explained by x1, x2 and the category group"; `C()` creates dummy variables automatically.
- `summary()` prints coefficients with standard errors, p-values and confidence intervals, which scikit-learn doesn't provide.
- `smf.logit` fits logistic regression; exponentiating the coefficients gives **odds ratios** (1.5 means 50% higher odds per unit).
- `variance_inflation_factor` checks multicollinearity: values above 5 to 10 mean a feature is largely predictable from the others, which makes its coefficient unstable.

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

**How it works**

- Bayes' theorem updates a prior belief with evidence. Here the prior is 0.1% (how rare the disease is), and the test catches 99% of cases but has a 5% false-positive rate.
- `p_positive` is the total chance of a positive result, from real cases plus false alarms.
- The posterior is only about 1.9%: because the disease is so rare, false alarms from the 99.9% of healthy people far outnumber real cases. The same logic explains why fraud and rare-event models produce many false positives.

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

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import pandas as pd
from scipy import stats

ex_rng = np.random.default_rng(21)
delivery_days = ex_rng.gamma(shape=4, scale=1.2, size=60)          # skewed, like most waiting times
old_page = ex_rng.normal(118, 30, 150)                              # seconds on page, old design
new_page = ex_rng.normal(127, 34, 140)                              # new design
plan_by_region = pd.DataFrame({"basic": [120, 90, 60], "premium": [30, 45, 55]},
                              index=["north", "south", "west"])
```

**How it works**

- `delivery_days` is a skewed sample of 60 delivery times, `old_page` and `new_page` are time-on-page for two designs, and `plan_by_region` counts customers by region and plan.

### 1. A confidence interval for the mean

Compute a 95% confidence interval for the mean of `delivery_days` using the t distribution. Store it as a tuple `ci = (low, high)`.

<details>
<summary>Solution</summary>

```python
mean = delivery_days.mean()
sem = stats.sem(delivery_days)                     # standard error: std / sqrt(n)
ci = stats.t.interval(0.95, df=len(delivery_days) - 1, loc=mean, scale=sem)
round(mean, 2), tuple(round(v, 2) for v in ci)
```

**How it works**

- The standard error measures how much the sample mean would vary across repeated samples. It shrinks as the sample grows.
- The t distribution, with `n - 1` degrees of freedom, accounts for estimating the standard deviation from the same small sample.
- Report "4.8 days (95% CI 4.3 to 5.3)" instead of a bare 4.8. The interval tells the reader how precise the number is.

</details>

```python
# Check your answer
low, high = ci
expected = stats.t.interval(0.95, len(delivery_days) - 1, delivery_days.mean(), stats.sem(delivery_days))
assert np.allclose((low, high), expected), f"Expected about {np.round(expected, 2)}"
print("✓ Correct")
```

### 2. Did the new page keep people longer?

Use Welch's t-test to compare `new_page` with `old_page`. Store the p-value in `p_pages` and `True` or `False` in `significant` for the 0.05 level.

<details>
<summary>Solution</summary>

```python
t_stat, p_pages = stats.ttest_ind(new_page, old_page, equal_var=False)
significant = bool(p_pages < 0.05)
round(t_stat, 2), round(p_pages, 4), significant
```

**How it works**

- `equal_var=False` makes it Welch's test, which doesn't assume both groups have the same spread. Use it by default. It loses almost nothing when the spreads are equal.
- The p-value is the chance of seeing a difference at least this big if the designs were truly the same. Below 0.05 is the usual (arbitrary) cutoff.
- Always report the size of the difference too. A tiny difference can be "significant" with enough data and still not matter.

</details>

```python
# Check your answer
assert np.isclose(p_pages, stats.ttest_ind(new_page, old_page, equal_var=False).pvalue), "Use Welch's test (equal_var=False)"
assert significant == (p_pages < 0.05)
print("✓ Correct")
```

### 3. Is the plan choice related to the region?

Run a chi-square test of independence on `plan_by_region`. Store the p-value in `p_chi` and the expected counts table in `expected`.

<details>
<summary>Solution</summary>

```python
chi2, p_chi, dof, expected = stats.chi2_contingency(plan_by_region)
round(chi2, 2), round(p_chi, 5), dof
```

**How it works**

- The test compares the observed counts with the counts you'd expect if plan and region were unrelated. `expected` holds those counts.
- A small p-value says the share of premium customers differs by region. Here the west has far more premium customers than the north.
- The test is reliable when every expected count is at least 5. Check `expected` before trusting it.

</details>

```python
# Check your answer
assert np.isclose(p_chi, stats.chi2_contingency(plan_by_region)[1]) and p_chi < 0.001, "The p-value should be very small"
assert np.asarray(expected).shape == (3, 2) and (np.asarray(expected) >= 5).all()
print("✓ Correct")
```

### 4. A bootstrap interval for the median

Medians have no simple formula for a confidence interval. Bootstrap one: resample `delivery_days` with replacement 5,000 times using `np.random.default_rng(0)`, take each sample's median, and store the 2.5th and 97.5th percentiles as `boot_ci`.

<details>
<summary>Solution</summary>

```python
boot_rng = np.random.default_rng(0)
medians = np.array([
    np.median(boot_rng.choice(delivery_days, size=len(delivery_days), replace=True))
    for _ in range(5000)
])
boot_ci = tuple(np.percentile(medians, [2.5, 97.5]))
round(np.median(delivery_days), 2), tuple(round(v, 2) for v in boot_ci)
```

**How it works**

- Each resample is the same size as the data and drawn with replacement, so some values appear twice and some not at all. The spread of the 5,000 medians shows how much the median could vary.
- The middle 95% of those medians is the interval: the percentile bootstrap.
- The same recipe works for any statistic: a ratio, a model's AUC, the difference between two groups. `scipy.stats.bootstrap` does it in one call.

</details>

```python
# Check your answer
lo, hi = boot_ci
assert lo < np.median(delivery_days) < hi, "The interval should contain the sample median"
assert 0.3 < hi - lo < 3, f"Width {hi - lo:.2f} looks wrong. Did you resample with replacement, at the full sample size?"
print("✓ Correct")
```

### 5. An A/B test on conversion rates

Variant A converted 120 of 2,400 visitors and variant B 156 of 2,400. Run a two-proportion z-test. Store the p-value in `p_ab` and B's relative lift over A in `lift` (0.3 means 30% better).

<details>
<summary>Solution</summary>

```python
from statsmodels.stats.proportion import proportions_ztest

conversions, visitors = np.array([156, 120]), np.array([2400, 2400])
z, p_ab = proportions_ztest(conversions, visitors)
rate_b, rate_a = conversions / visitors
lift = rate_b / rate_a - 1
round(rate_a, 4), round(rate_b, 4), round(lift, 3), round(p_ab, 4)
```

**How it works**

- The z-test asks whether the gap between 5.0% and 6.5% is bigger than random variation would produce with 2,400 visitors in each group.
- The lift puts the result in business terms: "B converts 30% better than A".
- Decide the sample size before the test and don't stop early when the p-value dips below 0.05. Checking repeatedly inflates false positives.

</details>

```python
# Check your answer
assert np.isclose(lift, 0.3), f"6.5% / 5.0% - 1 = 0.3, got {lift}"
assert 0.02 < p_ab < 0.04, f"Expected a p-value near 0.026, got {p_ab:.4f}"
print("✓ Correct")
```
