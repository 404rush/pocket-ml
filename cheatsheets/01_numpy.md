# NumPy Cheat Sheet

> Fast arrays and vectorized math. Everything else in the Python ML stack is built on top of this.

---

## Setup

```python
import numpy as np

rng = np.random.default_rng(42)   # one seeded generator for the whole script
```

---

## Creating Arrays

```python
np.array([1, 2, 3])                 # 1D from a list
np.array([[1, 2], [3, 4]])          # 2D from nested lists
np.array([1, 2, 3], dtype=np.float32)

np.zeros((3, 4))                    # all zeros
np.ones((2, 3))                     # all ones
np.full((2, 3), 7)                  # all sevens
np.eye(3)                           # identity matrix
np.empty((2, 2))                    # uninitialized (fast, contains garbage)
np.zeros_like(np.ones((2, 3)))      # same shape and dtype as another array

np.arange(0, 20, 2)                 # [0, 2, 4, ..., 18]  (stop is excluded)
np.linspace(0, 1, 5)                # [0., 0.25, 0.5, 0.75, 1.]  (stop is included)
```

---

## Random Numbers

Use a `Generator` (`np.random.default_rng`). The old `np.random.rand` / `np.random.seed` style still works but is legacy.

```python
rng = np.random.default_rng(42)

rng.random((3, 4))                  # uniform [0, 1)
rng.normal(0, 1, size=(3, 4))       # normal(mean, std)
rng.integers(0, 10, size=(3, 4))    # ints in [0, 10)
rng.uniform(5, 10, size=3)          # uniform [5, 10)
rng.choice([10, 20, 30], size=5)    # sample with replacement
rng.choice(10, size=3, replace=False)  # sample without replacement
rng.permutation(10)                 # shuffled 0..9
rng.binomial(n=10, p=0.3, size=5)
rng.poisson(lam=3, size=5)
```

---

## Array Properties

```python
a = np.array([[1, 2, 3], [4, 5, 6]])

a.shape       # (2, 3)
a.ndim        # 2
a.size        # 6
a.dtype       # dtype('int64')
a.itemsize    # bytes per element
a.nbytes      # total bytes
a.T           # transpose, shape (3, 2)
```

---

## Data Types

```python
a.astype(np.float32)      # convert (always returns a copy)
a.astype(bool)

np.iinfo(np.int32).max    # 2147483647
np.finfo(np.float32).eps  # smallest step near 1.0

# Integer division and overflow are silent
np.array([7]) // 2              # array([3])
np.array([200], dtype=np.uint8) + np.uint8(100)   # wraps around to 44
```

| dtype | Use for |
|-------|---------|
| `float64` | Default for math and sklearn |
| `float32` | Deep learning, halves memory |
| `int64` | Counts, indices |
| `bool` | Masks |

---

## Reshaping

```python
a = np.arange(6)                # [0 1 2 3 4 5]

a.reshape(2, 3)                 # shape (2, 3)
a.reshape(3, -1)                # -1 means "work it out": (3, 2)
a.reshape(2, 3).flatten()       # back to 1D, always a copy
a.reshape(2, 3).ravel()         # back to 1D, a view when possible

a[np.newaxis, :].shape          # (1, 6)  row vector
a[:, np.newaxis].shape          # (6, 1)  column vector
np.expand_dims(a, axis=0).shape # (1, 6)
np.ones((1, 6, 1)).squeeze().shape  # (6,)  drops size-1 axes

np.ones((2, 3, 4)).transpose(2, 0, 1).shape  # (4, 2, 3)  reorder axes
np.moveaxis(np.ones((2, 3, 4)), -1, 0).shape # (4, 2, 3)
```

---

## Indexing & Slicing

```python
a = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

a[0]            # first row: [1 2 3]
a[:, 1]         # second column: [2 5 8]
a[1, 2]         # row 1, col 2: 6
a[-1]           # last row
a[0:2, 1:3]     # [[2 3] [5 6]]
a[::-1]         # rows reversed
a[:, ::2]       # every other column

# Boolean masks
a[a > 5]                    # [6 7 8 9]
a[(a > 2) & (a < 7)]        # use & | ~, not and / or / not
a[a % 2 == 0] = 0           # assign through a mask

# Fancy indexing (always returns a copy)
a[[0, 2]]                   # rows 0 and 2
a[[0, 2], [1, 2]]           # elements (0,1) and (2,2): [2 9]
a[np.ix_([0, 2], [0, 1])]   # rows 0,2 x cols 0,1 submatrix
```

---

## Views vs Copies

Slices are **views**: changing them changes the original.

```python
a = np.arange(5)
s = a[1:4]          # view
s[0] = 99
a                   # [ 0 99  2  3  4]  original changed

c = a[1:4].copy()   # independent copy
np.shares_memory(a, s), np.shares_memory(a, c)   # (True, False)
```

---

## Math Operations

```python
a = np.array([1.0, 4.0, 9.0])
b = np.array([2.0, 2.0, 3.0])

a + b, a - b, a * b, a / b      # element-wise
a ** 2                          # power
a // b, a % b                   # floor division, remainder
np.sqrt(a), np.exp(a), np.log(a), np.log1p(a), np.abs(a)
np.floor(a), np.ceil(a), np.round(a, 2)
np.maximum(a, 5)                # element-wise max against a scalar or array
np.sign(a - 4)

np.isclose(0.1 + 0.2, 0.3)      # True. Never compare floats with ==
np.allclose(a, a + 1e-10)       # True
```

---

## Aggregations & the `axis` Argument

`axis=0` collapses rows (one result per column). `axis=1` collapses columns (one result per row).

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])

a.sum()                 # 21
a.sum(axis=0)           # [5 7 9]   per column
a.sum(axis=1)           # [ 6 15]   per row
a.sum(axis=1, keepdims=True)   # shape (2, 1), handy for broadcasting back

a.mean(), np.median(a), a.std(), a.var()
a.min(), a.max(), a.argmin(), a.argmax()   # argmax is a flat index
np.unravel_index(a.argmax(), a.shape)      # (1, 2) as row, col
a.cumsum(), a.prod()
np.percentile(a, 75), np.quantile(a, [0.25, 0.75])
np.any(a > 5), np.all(a > 0)
np.count_nonzero(a > 2)
```

---

## Missing Values (NaN)

```python
x = np.array([1.0, np.nan, 3.0])

np.isnan(x)             # [False  True False]
np.nan == np.nan        # False, always use isnan
x.mean()                # nan
np.nanmean(x)           # 2.0  (also nansum, nanmax, nanstd, nanmedian)
np.nan_to_num(x, nan=0.0)
x[~np.isnan(x)]         # drop NaNs
```

---

## Broadcasting

Shapes are compared from the right. Two dimensions are compatible if they are equal or one of them is 1.

```python
col = np.array([[1], [2], [3]])     # (3, 1)
row = np.array([10, 20, 30, 40])    # (4,) treated as (1, 4)
col + row                           # (3, 4)
# [[11 21 31 41]
#  [12 22 32 42]
#  [13 23 33 43]]

# Standardize each column of a matrix
X = rng.normal(5, 2, size=(100, 3))
X_std = (X - X.mean(axis=0)) / X.std(axis=0)

# Pairwise distances without loops
P = rng.random((5, 2))
d = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=-1))   # (5, 5)
```

| Shapes | Result |
|--------|--------|
| `(3, 4)` and `(4,)` | `(3, 4)` |
| `(3, 1)` and `(1, 4)` | `(3, 4)` |
| `(3, 4)` and `(3,)` | Error. Use `(3, 1)` |

---

## Conditional Logic

```python
a = np.array([-2, -1, 0, 1, 2])

np.where(a > 0, a, 0)               # keep positives, else 0
np.where(a > 0)                     # indices where True: (array([3, 4]),)
np.clip(a, -1, 1)                   # [-1 -1  0  1  1]
np.select([a < 0, a == 0], ["neg", "zero"], default="pos")
```

---

## Linear Algebra

```python
A = np.array([[3.0, 1.0], [1.0, 2.0]])
v = np.array([9.0, 8.0])

A @ A                     # matrix multiply (same as np.matmul)
A @ v                     # matrix-vector product
np.dot(v, v)              # dot product of vectors
np.linalg.solve(A, v)     # solve Ax = v  -> [2. 3.]  (prefer over inv(A) @ v)
np.linalg.inv(A)          # inverse
np.linalg.det(A)          # determinant
np.linalg.norm(v)         # vector length (L2)
np.linalg.norm(A)         # Frobenius norm for matrices
vals, vecs = np.linalg.eig(A)       # eigen-decomposition
vals, vecs = np.linalg.eigh(A)      # faster, for symmetric matrices
U, S, Vt = np.linalg.svd(A)         # singular value decomposition
np.linalg.matrix_rank(A)
coef, *_ = np.linalg.lstsq(np.c_[np.ones(3), [1, 2, 3]], [2, 4, 6.1], rcond=None)  # least squares
```

---

## Stacking & Splitting

```python
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])

np.vstack([a, b])                   # (4, 2)  stack rows
np.hstack([a, b])                   # (2, 4)  stack columns
np.concatenate([a, b], axis=0)      # same as vstack
np.stack([a, b])                    # (2, 2, 2)  new axis
np.c_[[1, 2], [3, 4]]               # columns side by side

np.split(np.arange(9), 3)           # 3 equal parts
np.array_split(np.arange(10), 3)    # unequal parts are fine
np.vsplit(np.vstack([a, b]), 2)
np.hsplit(np.hstack([a, b]), 2)
```

---

## Sorting & Searching

```python
a = np.array([3, 1, 2])

np.sort(a)                # sorted copy
a.sort()                  # in place
np.argsort(np.array([3, 1, 2]))   # [1 2 0] indices that would sort
np.argsort(-np.array([3, 1, 2]))  # descending
np.searchsorted([1, 3, 5, 7], 4)  # 2, insertion point in a sorted array

names = np.array(["b", "a", "a"])
ages = np.array([30, 25, 20])
np.lexsort((ages, names))         # sort by names, then ages: [2 1 0]

np.partition(np.array([9, 1, 8, 2, 7]), 2)[:2]   # 2 smallest, unordered (fast top-k)
```

---

## Set Operations & Counting

```python
a = np.array([1, 2, 2, 3, 3, 3])

np.unique(a)                          # [1 2 3]
np.unique(a, return_counts=True)      # (array([1, 2, 3]), array([1, 2, 3]))
np.bincount(a)                        # counts for 0..max: [0 1 2 3]
np.isin(a, [2, 3])                    # membership mask
np.intersect1d([1, 2, 3], [2, 3, 4])  # [2 3]
np.union1d([1, 2], [2, 3])            # [1 2 3]
np.setdiff1d([1, 2, 3], [2])          # [1 3]
```

---

## ML-Flavored Recipes

```python
# One-hot encode integer labels
y = np.array([0, 2, 1, 2])
one_hot = np.eye(3)[y]

# Softmax (numerically stable)
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

softmax(np.array([[1.0, 2.0, 3.0]]))

# Sigmoid
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# Train/test split by shuffled index
X = rng.normal(size=(100, 3))
idx = rng.permutation(len(X))
train_idx, test_idx = idx[:80], idx[80:]

# Linear regression with the normal equation
Xb = np.c_[np.ones(len(X)), X]                  # add bias column
y_lin = X @ np.array([2.0, -1.0, 0.5]) + 3
w = np.linalg.solve(Xb.T @ Xb, Xb.T @ y_lin)    # [3. 2. -1. 0.5]

# Mini-batches
for start in range(0, len(X), 32):
    batch = X[start:start + 32]

# Cosine similarity between rows
norm = X / np.linalg.norm(X, axis=1, keepdims=True)
cos_sim = norm @ norm.T
```

---

## Save & Load

```python
np.save("arr.npy", X)                   # one array, binary
X2 = np.load("arr.npy")
np.savez_compressed("arrs.npz", X=X, y=y)
data = np.load("arrs.npz"); data["X"]
np.savetxt("arr.csv", X, delimiter=",", fmt="%.4f")
np.loadtxt("arr.csv", delimiter=",")
```

---

## Printing

```python
np.set_printoptions(precision=3, suppress=True)   # no scientific notation
```

---

## Common Mistakes

- `a = b` does not copy. Use `b.copy()` when you plan to modify one of them.
- `(a > 1) and (a < 5)` raises an error. Use `&`, `|`, `~` with parentheses.
- Shape `(n,)` is not the same as `(n, 1)`. Check `.shape` when broadcasting surprises you.
- Python loops over array elements are 10x to 100x slower than vectorized operations.
- `np.nan == np.nan` is `False`. Use `np.isnan`.
- Mixing the legacy `np.random.seed` with `default_rng` gives two independent random streams.
