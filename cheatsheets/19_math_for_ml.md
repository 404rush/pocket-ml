# Math for ML Cheat Sheet

> The linear algebra, calculus and probability behind machine learning, each written as NumPy code you can run and poke at.

---

## Setup

```python
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)
```

**How it works**

- Every idea below is a few lines of NumPy, so you can change a number and see what happens. Reading the math and running it side by side is the fastest way to learn it.
- `set_printoptions(precision=3, suppress=True)` prints 3 decimals and avoids scientific notation, which keeps the outputs readable.

---

## Vectors

```python
a = np.array([3.0, 4.0])
b = np.array([1.0, 2.0])

a + b                    # [4. 6.]   add element by element
2 * a                    # [6. 8.]   scale
a @ b                    # 11.0      dot product: 3*1 + 4*2
np.linalg.norm(a)        # 5.0       length: sqrt(3² + 4²)
a / np.linalg.norm(a)    # [0.6 0.8] unit vector, same direction, length 1

cos_sim = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))   # 0.984: angle between them
np.linalg.norm(a - b)    # 2.828     Euclidean distance between two points
np.abs(a - b).sum()      # 4.0       Manhattan distance
```

**How it works**

- A **vector** is a list of numbers. In ML, one row of your data (one customer, one image) is a vector, with one number per feature.
- The **dot product** `a @ b` multiplies matching entries and adds them up. A linear model's prediction is a dot product: weights `@` features.
- The **norm** is the vector's length (Pythagoras in any number of dimensions). Dividing by it gives a **unit vector**.
- **Cosine similarity** is the dot product of two unit vectors. It measures the angle, ignoring length: 1 means the same direction, 0 unrelated, -1 opposite. Search engines and embeddings use it to compare documents.
- **Euclidean distance** is the length of `a - b`. KNN and KMeans measure "closeness" this way, which is why feature scaling matters for them.

---

## Matrices

```python
X = np.array([[1.0, 2.0],
              [3.0, 4.0],
              [5.0, 6.0]])          # 3 rows (samples) x 2 columns (features)
w = np.array([0.5, -1.0])           # one weight per feature

X.shape                  # (3, 2)
X.T.shape                # (2, 3)    transpose: rows become columns
X @ w                    # [-1.5 -2.5 -3.5]  one prediction per row

A = np.array([[2.0, 1.0], [1.0, 3.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])
A @ B                    # matrix product: rows of A dotted with columns of B
A * B                    # element-wise product (a different thing!)
np.eye(2) @ A            # identity leaves A unchanged
np.linalg.inv(A) @ A     # inverse undoes A: gives the identity
np.linalg.det(A)         # 5.0  (0 would mean A has no inverse)
```

**How it works**

- A **matrix** is a grid of numbers. Your dataset `X` is a matrix with one row per sample and one column per feature, so `X.shape` is `(n_samples, n_features)`.
- `X @ w` computes a dot product of **every row** with `w` in one step. That's all predictions of a linear model at once.
- For `A @ B` to work, the inner sizes must match: `(3, 2) @ (2,)` works, `(3, 2) @ (3,)` doesn't. Shape errors are the most common bug in ML code, so check `.shape` often.
- `@` is matrix multiplication and `*` is element-wise. Mixing them up gives wrong numbers without any error when the shapes happen to match.
- The **inverse** of `A` undoes it (`inv(A) @ A` is the identity). A **determinant** of 0 means there's no inverse, which happens when features are perfectly correlated.

---

## Linear Regression with Linear Algebra

```python
n = 200
X = rng.normal(size=(n, 2))
true_w, true_b = np.array([3.0, -2.0]), 5.0
y = X @ true_w + true_b + rng.normal(0, 0.5, n)      # data with known answer + noise

Xb = np.c_[np.ones(n), X]                            # add a column of 1s for the intercept
w_hat = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)         # normal equation
w_hat                                                # close to [5, 3, -2]

w_lstsq, *_ = np.linalg.lstsq(Xb, y, rcond=None)     # same answer, more stable
residuals = y - Xb @ w_hat
r2 = 1 - (residuals ** 2).sum() / ((y - y.mean()) ** 2).sum()
```

**How it works**

- We make fake data where we **know** the true weights (3 and -2) and intercept (5), then check that the math recovers them. This is a great way to test any method.
- `np.c_[np.ones(n), X]` adds a column of ones, so the intercept becomes just another weight.
- Linear regression picks weights that minimise the squared errors. Setting the derivative to zero gives the **normal equation** `(XᵀX) w = Xᵀy`, which `np.linalg.solve` solves directly.
- `lstsq` solves the same problem in a numerically safer way. scikit-learn's `LinearRegression` does essentially this.
- R² compares the model's squared error to that of always predicting the mean: 1 is perfect, 0 is no better than the mean.

---

## Eigenvectors & PCA from Scratch

```python
cov_data = rng.multivariate_normal([0, 0], [[3, 2], [2, 2]], size=500)
centered = cov_data - cov_data.mean(axis=0)
C = np.cov(centered, rowvar=False)                  # 2x2 covariance matrix

eigvals, eigvecs = np.linalg.eigh(C)                # for symmetric matrices
order = np.argsort(eigvals)[::-1]                   # largest first
eigvals, eigvecs = eigvals[order], eigvecs[:, order]

explained = eigvals / eigvals.sum()                 # share of variance per direction
projected = centered @ eigvecs[:, :1]               # keep only the top direction (PCA to 1D)

U, S, Vt = np.linalg.svd(centered, full_matrices=False)   # SVD gives the same directions
np.allclose(np.abs(Vt[0]), np.abs(eigvecs[:, 0]))         # True
```

**How it works**

- The **covariance matrix** says how features vary together. Its diagonal holds the variances, and the off-diagonal holds how much two features move together.
- An **eigenvector** of a matrix is a direction it only stretches, never rotates; the **eigenvalue** is how much it stretches. For a covariance matrix, eigenvectors are the directions in which the data spreads out, and eigenvalues are how much variance lies along each.
- `eigh` is the version for symmetric matrices like covariance. We sort the results so the biggest variance comes first.
- `explained` is exactly what `PCA.explained_variance_ratio_` reports. Projecting onto the top eigenvectors (`centered @ eigvecs[:, :1]`) is PCA: fewer columns, most of the information.
- SVD finds the same directions without building the covariance matrix, and is what scikit-learn actually uses. Signs can flip between methods, so we compare absolute values.

---

## Derivatives & Gradients

```python
def f(x):
    return x ** 2 + 3 * x          # f'(x) = 2x + 3

def numeric_derivative(func, x, h=1e-5):
    return (func(x + h) - func(x - h)) / (2 * h)

numeric_derivative(f, 2.0)         # ≈ 7.0, matches 2*2 + 3

def g(v):                          # function of two variables
    x, y = v
    return x ** 2 + 2 * y ** 2

def numeric_gradient(func, v, h=1e-5):
    grad = np.zeros_like(v)
    for i in range(len(v)):
        step = np.zeros_like(v); step[i] = h
        grad[i] = (func(v + step) - func(v - step)) / (2 * h)
    return grad

numeric_gradient(g, np.array([1.0, 1.0]))   # ≈ [2, 4]: the slope in each direction
```

**How it works**

- A **derivative** is the slope of a function at a point: how much the output changes for a tiny change in the input.
- `numeric_derivative` estimates it by nudging `x` a tiny amount `h` both ways and measuring the change. At `x = 2` the exact answer is `2*2 + 3 = 7`, and the estimate matches.
- With several inputs, the **gradient** is the list of slopes, one per input. It points in the direction where the function increases fastest.
- Training a model means finding weights that make the loss small, so we go **against** the gradient. Deep learning libraries compute gradients exactly with automatic differentiation; numeric gradients like this one are how you test that they're right.

---

## Gradient Descent from Scratch

```python
X1 = rng.normal(size=(300, 1))
y1 = 4 * X1[:, 0] - 1 + rng.normal(0, 0.3, 300)

w, b = 0.0, 0.0
lr = 0.1                                       # learning rate: step size
history = []
for step in range(200):
    pred = w * X1[:, 0] + b
    error = pred - y1
    loss = (error ** 2).mean()                 # mean squared error
    grad_w = 2 * (error * X1[:, 0]).mean()     # d(loss)/dw
    grad_b = 2 * error.mean()                  # d(loss)/db
    w -= lr * grad_w                           # step downhill
    b -= lr * grad_b
    history.append(loss)

round(w, 2), round(b, 2)                       # close to (4, -1)
history[0] > history[-1]                       # True: the loss went down
```

**How it works**

- This is the whole idea behind training neural networks, written out by hand for a one-feature linear model.
- Each step: make predictions, measure the error, compute the **loss** (mean squared error), then compute how the loss changes with each parameter.
- The gradient formulas come from the chain rule: the loss is `mean((w*x + b - y)²)`, so its derivative with respect to `w` is `2 * mean(error * x)` and with respect to `b` is `2 * mean(error)`.
- `w -= lr * grad_w` moves the weight a small step downhill. The **learning rate** sets the step size: too small and training crawls, too big and the loss jumps around or explodes.
- After 200 steps `w` and `b` are close to the true 4 and -1. Swap the hand-written gradients for `loss.backward()` and this is a PyTorch training loop.

---

## Activation & Loss Functions

```python
z = np.array([-2.0, 0.0, 2.0])

sigmoid = 1 / (1 + np.exp(-z))                  # squashes to (0, 1): [0.119 0.5 0.881]
relu = np.maximum(0, z)                         # [0. 0. 2.]
tanh = np.tanh(z)                               # squashes to (-1, 1)

logits = np.array([2.0, 1.0, 0.1])
exp = np.exp(logits - logits.max())             # subtract max for numerical safety
softmax = exp / exp.sum()                       # [0.659 0.242 0.099], sums to 1

y_true, p = 1, 0.9
bce = -(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))   # 0.105: confident and right
bce_wrong = -np.log(0.1)                                     # 2.303: confident and wrong

target_class = 0
cross_entropy = -np.log(softmax[target_class])  # multiclass version: 0.417
```

**How it works**

- **Sigmoid** turns any number into a probability between 0 and 1. It's the last step of logistic regression and of binary classifiers.
- **ReLU** keeps positive values and zeros out negatives. It's the default activation inside neural networks because it's cheap and trains well.
- **Softmax** turns a list of scores (logits) into probabilities that add up to 1, one per class. Subtracting the maximum first doesn't change the result but stops `exp` from overflowing.
- **Binary cross-entropy** is the loss for yes/no predictions. It's small when you're confident and right (0.105), and large when you're confident and wrong (2.303). That heavy penalty is why models learn to be careful with probabilities.
- Multiclass **cross-entropy** is `-log` of the probability given to the correct class. It's what `nn.CrossEntropyLoss` and `sparse_categorical_crossentropy` compute.

---

## Probability Essentials

```python
coin = rng.integers(0, 2, size=10_000)          # simulate 10,000 coin flips
coin.mean()                                      # ≈ 0.5

rolls = rng.integers(1, 7, size=(100_000, 2)).sum(axis=1)   # two dice
(rolls == 7).mean()                              # ≈ 1/6 ≈ 0.167

heights = rng.normal(170, 10, 100_000)
heights.mean(), heights.std()                    # ≈ (170, 10)
((heights > 160) & (heights < 180)).mean()       # ≈ 0.68: within 1 std

values, probs = np.array([0, 10, 100]), np.array([0.7, 0.2, 0.1])
expected = (values * probs).sum()                # E[X] = 12.0
variance = ((values - expected) ** 2 * probs).sum()

p_rain, p_cloud_given_rain, p_cloud = 0.1, 0.9, 0.4
p_rain_given_cloud = p_cloud_given_rain * p_rain / p_cloud   # Bayes: 0.225
```

**How it works**

- **Simulation** answers probability questions without formulas: generate many random trials and count. With 10,000 coin flips the share of heads is very close to 0.5, and two dice sum to 7 about 1/6 of the time.
- The **normal distribution** has about 68% of values within one standard deviation of the mean. Many measurements and model errors look roughly like this.
- The **expected value** is the probability-weighted average, the long-run average outcome. **Variance** measures spread around it.
- **Bayes' rule** flips a conditional probability: from P(cloud | rain) to P(rain | cloud). Naive Bayes classifiers and much of statistics build on it. See the Statistics sheet for tests and intervals.

---

## Logs, Exponents & Why They Show Up

```python
np.log(np.e), np.log(1), np.exp(0)              # (1.0, 0.0, 1.0)
np.log(2 * 3), np.log(2) + np.log(3)            # equal: log turns products into sums
np.log1p(0), np.expm1(0)                        # accurate log(1+x) and exp(x)-1 near 0

tiny = np.full(1000, 0.01)
np.prod(tiny)                                   # 0.0: underflows
np.log(tiny).sum()                              # -4605.17: still usable

income = rng.lognormal(10, 1, 1000)
np.log(income).std() < income.std()             # True: logs compress big values
```

**How it works**

- `log` and `exp` undo each other. `log(a × b) = log a + log b`, which is the property ML relies on most.
- Multiplying many small probabilities (like the likelihood of a dataset) quickly becomes `0.0` because the number is too small to store. Adding their logs instead gives a normal-sized number. That's why models minimise **log loss** and statistics uses **log-likelihood**.
- `log1p` and `expm1` stay accurate for values near zero, and `log1p` also handles zeros in skewed features like counts and prices.
- Taking the log of a right-skewed feature (income, prices) pulls in extreme values, which often helps linear models.

---

## Notation Cheat Table

| Symbol | Read as | In NumPy |
|--------|---------|----------|
| xᵢ | the i-th element of x | `x[i]` |
| Σᵢ xᵢ | sum of all x | `x.sum()` |
| x̄ or μ | mean | `x.mean()` |
| σ, σ² | standard deviation, variance | `x.std()`, `x.var()` |
| ‖x‖ | length (L2 norm) | `np.linalg.norm(x)` |
| x · y or xᵀy | dot product | `x @ y` |
| Xᵀ | transpose | `X.T` |
| X⁻¹ | inverse | `np.linalg.inv(X)` |
| ∂L/∂w | how loss L changes with weight w | gradient |
| ∇L | gradient: all partial derivatives | array of slopes |
| argmin f(w) | the w that makes f smallest | what training finds |
| P(A ∣ B) | probability of A given B | conditional probability |
| E[X] | expected value | `(values * probs).sum()` |

---

## Common Mistakes

- Confusing `@` (matrix product) with `*` (element-wise). The shapes may still match, so there's no error, just wrong numbers.
- Ignoring shapes. Write the expected shape next to each line while you learn; most bugs show up there first.
- Computing `exp` of large numbers without subtracting the maximum, which overflows to `inf` and gives `nan` probabilities.
- Multiplying many probabilities instead of adding their logs.
- Using `np.linalg.inv(A) @ b` to solve equations. `np.linalg.solve(A, b)` is faster and more accurate.
- Picking a learning rate once and never checking the loss curve. If the loss goes up or jumps around, lower it.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import numpy as np

ex_rng = np.random.default_rng(11)
X_lin = ex_rng.normal(size=(500, 3))
true_w, true_b = np.array([2.0, -1.0, 0.5]), 3.0
y_lin = X_lin @ true_w + true_b + ex_rng.normal(0, 0.3, 500)
```

**How it works**

- `X_lin` has 500 rows and three features, and `y_lin` is a known linear function of them plus a little noise. Because you know the true weights `[2, -1, 0.5]` and intercept `3`, you can tell whether your code recovers them.

### 1. Cosine similarity

Write `cosine(a, b)` that returns the cosine of the angle between two vectors: 1 for the same direction, 0 for perpendicular, -1 for opposite.

<details>
<summary>Solution</summary>

```python
def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

cosine([1, 2, 3], [2, 4, 6]), cosine([1, 0], [0, 1])
```

**How it works**

- The dot product `a @ b` is large when the vectors point the same way. Dividing by both lengths removes the effect of size, leaving only direction.
- That's why `[1, 2, 3]` and `[2, 4, 6]` score exactly 1: one is the other doubled.
- Search engines and RAG systems compare text embeddings this way, because the direction of an embedding carries its meaning.

</details>

```python
# Check your answer
assert np.isclose(cosine([1, 2, 3], [2, 4, 6]), 1.0), "Parallel vectors should give 1"
assert np.isclose(cosine([1, 0], [0, 1]), 0.0), "Perpendicular vectors should give 0"
assert np.isclose(cosine([1, 1], [-2, -2]), -1.0), "Opposite vectors should give -1"
print("✓ Correct")
```

### 2. Linear regression with linear algebra

Fit `y_lin` on `X_lin` with an intercept using `np.linalg.lstsq`. Store the three feature weights in `w_hat` and the intercept in `b_hat`.

<details>
<summary>Solution</summary>

```python
X_design = np.column_stack([np.ones(len(X_lin)), X_lin])     # a column of 1s for the intercept
coef, *_ = np.linalg.lstsq(X_design, y_lin, rcond=None)
b_hat, w_hat = coef[0], coef[1:]
w_hat.round(3), round(b_hat, 3)
```

**How it works**

- A column of ones turns the intercept into one more weight, so the whole model is a single matrix product `X_design @ coef`.
- `lstsq` finds the `coef` that minimises the squared error. It's more stable than computing the normal equation `(XᵀX)⁻¹Xᵀy` by hand.
- The estimates land close to `[2, -1, 0.5]` and `3`, but not exactly, because of the noise in `y_lin`.

</details>

```python
# Check your answer
assert np.allclose(w_hat, [2.0, -1.0, 0.5], atol=0.05), f"Weights should be near [2, -1, 0.5], got {w_hat}"
assert abs(b_hat - 3.0) < 0.05, f"Intercept should be near 3, got {b_hat}"
print("✓ Correct")
```

### 3. A numerical gradient

Write `num_grad(f, x, h=1e-5)` that estimates the gradient of a function `f` at the point `x` (a NumPy array) using central differences.

<details>
<summary>Solution</summary>

```python
def num_grad(f, x, h=1e-5):
    x = np.asarray(x, float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = h
        grad[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad

f = lambda p: p[0] ** 2 + 3 * p[0] * p[1]      # gradient: [2x + 3y, 3x]
num_grad(f, np.array([1.0, 2.0]))
```

**How it works**

- A partial derivative asks how much `f` changes when you nudge one input. Nudging by `+h` and `-h` and dividing by `2h` is more accurate than a one-sided nudge.
- Looping over each input fills in one component of the gradient at a time.
- Deep learning frameworks compute exact gradients with autograd, but comparing against a numerical gradient is how you test a gradient you wrote by hand.

</details>

```python
# Check your answer
g = num_grad(lambda p: p[0] ** 2 + 3 * p[0] * p[1], np.array([1.0, 2.0]))
assert np.allclose(g, [8.0, 3.0], atol=1e-4), f"At (1, 2) the gradient is [8, 3], got {g}"
print("✓ Correct")
```

### 4. Gradient descent for linear regression

Fit the same model as exercise 2 with gradient descent on the mean squared error. Start all weights at zero, use a learning rate of 0.1 and 500 steps. Store the results in `w_gd` and `b_gd`.

<details>
<summary>Solution</summary>

```python
w_gd, b_gd, lr = np.zeros(3), 0.0, 0.1
n = len(X_lin)
for step in range(500):
    error = X_lin @ w_gd + b_gd - y_lin           # prediction minus target
    w_gd -= lr * (2 / n) * (X_lin.T @ error)     # gradient of the MSE for the weights
    b_gd -= lr * (2 / n) * error.sum()           # and for the intercept
w_gd.round(3), round(b_gd, 3)
```

**How it works**

- The MSE is `mean(error²)`, and its gradient with respect to the weights is `(2/n) · Xᵀ · error`. Each step moves the weights a little downhill.
- The learning rate sets the step size. Much bigger and the updates overshoot and blow up; much smaller and 500 steps aren't enough.
- The answer matches `lstsq` from exercise 2. Gradient descent earns its place on models with no closed-form solution, such as neural networks.

</details>

```python
# Check your answer
assert np.allclose(w_gd, w_hat, atol=1e-3) and abs(b_gd - b_hat) < 1e-3, "Should match the lstsq answer from exercise 2"
print("✓ Correct")
```

### 5. A softmax that doesn't overflow

Write `softmax(z)` that turns a 1-D array of scores into probabilities and works for large scores such as `[1000, 1001, 1002]` without returning `nan`.

<details>
<summary>Solution</summary>

```python
def softmax(z):
    z = np.asarray(z, float)
    e = np.exp(z - z.max())          # shifting doesn't change the result but keeps exp() small
    return e / e.sum()

softmax([1000, 1001, 1002]).round(3)
```

**How it works**

- `np.exp(1000)` overflows to infinity, and infinity divided by infinity is `nan`.
- Subtracting the largest score first makes the biggest exponent `exp(0) = 1`. The shift cancels out in the division, so the probabilities don't change.
- Every deep learning library does this inside its softmax and cross-entropy functions.

</details>

```python
# Check your answer
p = softmax([1000, 1001, 1002])
assert not np.isnan(p).any(), "Large scores must not give nan"
assert np.isclose(p.sum(), 1) and np.allclose(p, softmax([0, 1, 2])), "Shifting every score by the same amount must not change the result"
print("✓ Correct")
```

### 6. Bayes and a medical test

A disease affects 1% of people. A test catches 99% of real cases and gives a false positive for 5% of healthy people. Calculate `p_sick_given_pos`, the probability that someone who tests positive actually has the disease.

<details>
<summary>Solution</summary>

```python
prior, sensitivity, false_pos_rate = 0.01, 0.99, 0.05
p_pos = sensitivity * prior + false_pos_rate * (1 - prior)      # all the ways to test positive
p_sick_given_pos = sensitivity * prior / p_pos
round(p_sick_given_pos, 3)
```

**How it works**

- Bayes' theorem: P(sick | positive) = P(positive | sick) × P(sick) / P(positive).
- P(positive) adds up true positives (0.99 × 0.01) and false positives (0.05 × 0.99). There are far more healthy people, so false positives win.
- The answer, about 17%, surprises most people. The same effect makes precision low for any classifier on a rare class, even when accuracy looks excellent.

</details>

```python
# Check your answer
assert abs(p_sick_given_pos - 0.1667) < 0.001, f"Expected about 0.167, got {p_sick_given_pos}"
print("✓ Correct")
```
