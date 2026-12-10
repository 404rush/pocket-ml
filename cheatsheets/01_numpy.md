# NumPy Cheat Sheet

> Fast arrays and vectorized math. Everything else in the Python ML stack is built on top of this.

---

## Setup

```python
import numpy as np

rng = np.random.default_rng(42)   # one seeded generator for the whole script
```

**How it works**

- `import numpy as np` loads NumPy under the short name `np`, which every tutorial and library uses.
- `np.random.default_rng(42)` creates a random number **generator**. The seed `42` makes it produce the same "random" numbers every run, so your results can be reproduced. Pass this one `rng` around instead of seeding in many places.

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

**How it works**

- `np.array([...])` turns a Python list into an **array**: a grid of numbers of one type, stored compactly so maths on it is fast. Nested lists make a 2D array (rows and columns).
- `dtype=np.float32` chooses the number type. Without it NumPy picks one for you (`int64` for whole numbers, `float64` for decimals).
- `zeros`, `ones`, `full` and `eye` create arrays filled with a value; the tuple `(3, 4)` is the shape: 3 rows, 4 columns. `eye(3)` is the identity matrix (ones on the diagonal).
- `np.empty` skips filling the array, so it contains leftover memory. Only use it when you'll overwrite every value.
- `zeros_like(other)` copies another array's shape and type, handy when you need a matching blank array.
- `arange` works like Python's `range` (the stop value is excluded) and accepts decimals. `linspace(0, 1, 5)` instead gives exactly 5 evenly spaced points **including** both ends, which is what you want for plotting a curve.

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

**How it works**

- Every method draws from the same seeded generator, so the whole sequence repeats exactly when you rerun the code.
- `random` gives uniform values between 0 and 1; `normal(mean, std, size)` gives bell-curve values; `integers(low, high)` gives whole numbers with `high` excluded.
- `size=(3, 4)` returns a 3x4 array instead of a single number.
- `choice` samples from a list. `replace=False` means no value is picked twice, which is how you'd draw a random subset of row indices.
- `permutation(10)` shuffles 0 to 9, the building block for shuffling a dataset.
- `binomial` and `poisson` simulate counts: successes in n tries, and events per time period.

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

**How it works**

- `shape` is the single most useful attribute: `(2, 3)` means 2 rows and 3 columns. Print it whenever something goes wrong.
- `ndim` is the number of dimensions, and `size` the total number of elements (2 x 3 = 6).
- `dtype` is the element type. `itemsize` and `nbytes` tell you memory use, which matters for big arrays.
- `a.T` is the transpose: rows become columns, so the shape flips to `(3, 2)`.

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

**How it works**

- `astype` converts an array to another type and always returns a **new** array.
- `iinfo` and `finfo` report the limits of integer and float types. `eps` is the smallest difference float32 can represent near 1.0, a reminder that floats are approximate.
- `//` is floor division, so `7 // 2` gives `3`.
- The `uint8` example shows a silent trap: values above 255 wrap around (200 + 100 becomes 44) with no error. Image pixels are often `uint8`, so convert to `float32` before doing maths on them.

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

**How it works**

- `reshape(2, 3)` rearranges the same 6 numbers into 2 rows and 3 columns. The total number of elements can't change.
- `-1` means "work this dimension out for me", so `reshape(3, -1)` becomes `(3, 2)`.
- `flatten()` always copies, while `ravel()` returns a view when it can, which is faster and uses no extra memory.
- `np.newaxis` (or `expand_dims`) adds a dimension of size 1. That's how you turn a 1D array into a single row `(1, 6)` or a column `(6, 1)`, which matters for broadcasting and for models that expect 2D input.
- `squeeze()` removes size-1 dimensions.
- `transpose(2, 0, 1)` and `moveaxis` reorder dimensions, for example converting images from `(height, width, channels)` to `(channels, height, width)`.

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

**How it works**

- `a[0]` is the first row and `a[:, 1]` the second column; `:` means "everything along this dimension".
- `a[1, 2]` picks one element by row and column, and slices like `a[0:2, 1:3]` pick a block (the end index is excluded).
- `a[a > 5]` is **boolean indexing**: `a > 5` creates a True/False array of the same shape, and indexing with it keeps only the True positions. This is how you filter data in NumPy and pandas.
- Combine conditions with `&` (and), `|` (or) and `~` (not), wrapping each condition in parentheses. Python's `and` and `or` don't work on arrays.
- `a[a % 2 == 0] = 0` assigns through a mask: every even value becomes 0.
- Indexing with lists (`a[[0, 2]]`) is called fancy indexing and always makes a copy. `np.ix_` builds the combination of chosen rows and columns.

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

**How it works**

- `a[1:4]` doesn't copy the data. It's a **view**: a window onto the same memory.
- So setting `s[0] = 99` also changes `a`. This saves memory but surprises everyone at least once.
- `.copy()` makes an independent array, and `np.shares_memory` tells you whether two arrays overlap.
- Rule of thumb: slices are views, while boolean and fancy indexing return copies.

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

**How it works**

- Arithmetic between arrays works **element by element**: `a * b` multiplies matching positions. There are no loops to write.
- `np.sqrt`, `np.exp`, `np.log` and friends apply to every element at once. `log1p(x)` computes `log(1 + x)` accurately for small x and handles zeros.
- `np.maximum(a, 5)` compares each element with 5 and keeps the larger value. Don't confuse it with `np.max`, which returns the single largest value.
- `np.isclose` and `np.allclose` compare floats with a tolerance. `0.1 + 0.2 == 0.3` is False because of rounding, so never use `==` on decimals.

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

**How it works**

- Without `axis`, an aggregation like `sum()` uses every element and returns one number.
- `axis=0` works **down the rows** and gives one result per column; `axis=1` works **across the columns** and gives one result per row. A trick: the axis you name is the one that disappears.
- `keepdims=True` keeps the collapsed dimension as size 1, so the result can be broadcast back against the original (for example, dividing each row by its sum).
- `argmax` returns the position of the largest value in the flattened array; `unravel_index` converts it back into `(row, column)`.
- `percentile` and `quantile` give values below which a share of the data falls. `any` and `all` check conditions, and `count_nonzero(a > 2)` counts matches.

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

**How it works**

- `np.nan` means "missing". Any maths involving it gives `nan`, so `x.mean()` is `nan`.
- `np.nan == np.nan` is False by definition, so always test with `np.isnan`.
- The `nan`-prefixed functions (`nanmean`, `nansum`, `nanmax`...) skip missing values.
- `nan_to_num` replaces them with a number, and `x[~np.isnan(x)]` drops them. Decide deliberately which is right for your data.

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

**How it works**

- **Broadcasting** lets NumPy combine arrays of different shapes by stretching size-1 dimensions, without copying data.
- `col` is `(3, 1)` and `row` is `(4,)`, treated as `(1, 4)`. Both stretch to `(3, 4)`, so the result is an addition table.
- Standardising a dataset is one line: `X.mean(axis=0)` has one value per column, shape `(3,)`, which broadcasts across all 100 rows.
- The pairwise distance line uses `[:, None, :]` and `[None, :, :]` to turn `(5, 2)` points into `(5, 1, 2)` and `(1, 5, 2)`. Subtracting gives every pair's difference `(5, 5, 2)`; squaring, summing the last axis and taking the square root gives a 5x5 distance matrix with no loops.
- Shapes are compared from the right; each pair must be equal or one of them must be 1. When they aren't, NumPy raises an error, as the table shows.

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

**How it works**

- `np.where(condition, a, 0)` picks from `a` where the condition is True and 0 elsewhere. It's NumPy's vectorised if/else.
- With only a condition, `np.where` returns the **positions** where it's True.
- `np.clip` caps values at a minimum and maximum, useful for limiting outliers or probabilities.
- `np.select` handles more than two cases: a list of conditions, a list of matching choices and a default.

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

**How it works**

- `@` is matrix multiplication: `A @ v` multiplies the matrix by a vector. `*` would multiply element by element instead.
- `np.dot(v, v)` is the dot product, the sum of products.
- `np.linalg.solve(A, v)` finds `x` in `A x = v`. Here it returns `[2, 3]` because `3*2 + 1*3 = 9` and `1*2 + 2*3 = 8`. It's faster and more accurate than computing the inverse.
- `inv`, `det` and `norm` give the inverse, determinant and length. `matrix_rank` counts independent rows, which drops when features are perfectly correlated.
- `eig` and `eigh` find eigenvalues and eigenvectors (the basis of PCA); use `eigh` for symmetric matrices like covariance. `svd` is the decomposition behind PCA and recommender systems.
- `lstsq` solves least squares: here it fits a straight line to three points and returns the intercept and slope.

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

**How it works**

- `vstack` stacks arrays on top of each other (more rows), `hstack` side by side (more columns). `concatenate` does either, depending on `axis`.
- `stack` adds a **new** dimension, so two `(2, 2)` arrays become `(2, 2, 2)`, like a batch of two matrices.
- `np.c_` puts 1D arrays together as columns, a quick way to build a feature matrix.
- `split` needs equal parts and raises an error otherwise; `array_split` allows uneven parts. `vsplit` and `hsplit` cut along rows and columns.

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

**How it works**

- `np.sort` returns a sorted copy, while `a.sort()` sorts in place.
- `argsort` returns the **positions** that would sort the array. Use it to sort one array by another, or with a minus sign for descending order.
- `searchsorted` finds where a value would go in a sorted array, useful for binning and lookups.
- `lexsort` sorts by several keys; the **last** key is the primary one, so this sorts by name, then by age.
- `partition(a, 2)` puts the 2 smallest values first without fully sorting, which is faster than sorting when you only need the top or bottom k.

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

**How it works**

- `np.unique` returns the distinct values in sorted order. With `return_counts=True` it also counts each one, a fast value count.
- `bincount` counts occurrences of each non-negative integer from 0 up to the maximum.
- `isin` checks membership for every element, like SQL's `IN`.
- `intersect1d`, `union1d` and `setdiff1d` compare two arrays as sets, for example IDs present in one dataset but missing from another.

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

**How it works**

- **One-hot encoding**: `np.eye(3)` is a 3x3 identity matrix, and indexing its rows with the labels `[0, 2, 1, 2]` picks the matching rows, giving one column per class with a single 1.
- **Softmax** turns scores into probabilities that sum to 1. Subtracting the row maximum first doesn't change the answer but prevents `exp` from overflowing.
- **Sigmoid** squashes any number into (0, 1), used for binary probabilities.
- The **train/test split** shuffles row positions once with `permutation` and uses the first 80 for training. Shuffling indices, not the data, keeps `X` and `y` aligned.
- The **normal equation** fits linear regression in one line; adding a column of ones (`np.c_`) lets the model learn an intercept. Because `y_lin` has no noise, the recovered weights are exactly `[3, 2, -1, 0.5]`.
- The **mini-batch** loop steps through the data 32 rows at a time, the pattern behind neural network training.
- **Cosine similarity** divides each row by its length; multiplying the normalised matrix by its transpose then gives every pair's similarity.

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

**How it works**

- `np.save` writes one array to a binary `.npy` file that keeps its exact type and shape; `np.load` reads it back.
- `savez_compressed` stores several named arrays in one compressed `.npz` file. Loading returns a dictionary-like object, so you access each array by name.
- `savetxt` and `loadtxt` use plain text (here CSV) that other programs can read, but they're slower and larger. For tables, pandas with Parquet is usually the better choice.

---

## Printing

```python
np.set_printoptions(precision=3, suppress=True)   # no scientific notation
```

**How it works**

- `precision=3` prints three decimals and `suppress=True` stops scientific notation such as `1e-05`. It only changes how arrays are displayed, never the stored values.

---

## Common Mistakes

- `a = b` does not copy. Use `b.copy()` when you plan to modify one of them.
- `(a > 1) and (a < 5)` raises an error. Use `&`, `|`, `~` with parentheses.
- Shape `(n,)` is not the same as `(n, 1)`. Check `.shape` when broadcasting surprises you.
- Python loops over array elements are 10x to 100x slower than vectorized operations.
- `np.nan == np.nan` is `False`. Use `np.isnan`.
- Mixing the legacy `np.random.seed` with `default_rng` gives two independent random streams.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right and tells you what's wrong if it isn't. Run this block first. It creates the data the exercises use.

```python
import numpy as np

ex_rng = np.random.default_rng(7)
X = ex_rng.normal(loc=[10, 50, 0.5], scale=[2, 15, 0.1], size=(200, 3))   # 200 rows, 3 features
X_missing = X.copy()
X_missing[ex_rng.random(X.shape) < 0.1] = np.nan                        # about 10% missing
points = np.array([[0, 0], [3, 4], [6, 8], [1, 1], [-3, -4]], dtype=float)
labels = np.array([2, 0, 1, 2, 1])
scores = ex_rng.random((4, 6)).round(2)                                  # 4 users × 6 items
```

**How it works**

- `X` has three features on very different scales, which is what makes scaling necessary.
- `X_missing` is a copy with roughly one value in ten replaced by `NaN`, chosen by a random mask.
- `points`, `labels` and `scores` are small arrays for the distance, one-hot and top-k exercises.

### 1. Standardise the columns

Create `X_std`: each column of `X` with its mean subtracted and divided by its standard deviation, using the `axis` argument rather than a loop.

<details>
<summary>Solution</summary>

```python
X_std = (X - X.mean(axis=0)) / X.std(axis=0)
X_std.mean(axis=0).round(6), X_std.std(axis=0).round(6)
```

**How it works**

- `X.mean(axis=0)` collapses the rows and returns one mean per column, shape `(3,)`.
- Broadcasting stretches that `(3,)` array across all 200 rows, so each column is shifted and scaled by its own numbers.
- Afterwards every column has mean 0 and standard deviation 1, which is what `StandardScaler` does inside scikit-learn.

</details>

```python
# Check your answer
assert X_std.shape == X.shape, "Keep the same shape"
assert np.allclose(X_std.mean(axis=0), 0) and np.allclose(X_std.std(axis=0), 1), "Each column needs mean 0 and std 1"
print("✓ Correct")
```

### 2. Fill missing values with column means

Create `X_filled`: a copy of `X_missing` where each `NaN` is replaced by the mean of the non-missing values in its column. Don't change `X_missing`.

<details>
<summary>Solution</summary>

```python
col_means = np.nanmean(X_missing, axis=0)
X_filled = np.where(np.isnan(X_missing), col_means, X_missing)
np.isnan(X_filled).sum()
```

**How it works**

- `np.nanmean` ignores `NaN` values. A plain `.mean()` would return `NaN` for any column with a gap.
- `np.where(condition, a, b)` picks from `a` where the condition is true and from `b` elsewhere. `col_means` broadcasts across the rows, so each gap gets its own column's mean.
- `np.where` returns a new array, so `X_missing` is left as it was.

</details>

```python
# Check your answer
assert not np.isnan(X_filled).any(), "There are still NaNs"
assert np.isnan(X_missing).any(), "Don't modify X_missing itself"
mask = np.isnan(X_missing)
assert np.allclose(X_filled[~mask], X_missing[~mask]), "Values that weren't missing must not change"
assert np.allclose(X_filled[:, 1][mask[:, 1]], np.nanmean(X_missing[:, 1])), "Use each column's own mean"
print("✓ Correct")
```

### 3. All pairwise distances

Create `dist`, a `(5, 5)` array where `dist[i, j]` is the straight-line distance between `points[i]` and `points[j]`. Use broadcasting, no loops.

<details>
<summary>Solution</summary>

```python
diff = points[:, None, :] - points[None, :, :]      # shape (5, 5, 2)
dist = np.sqrt((diff ** 2).sum(axis=-1))
dist.round(2)
```

**How it works**

- `points[:, None, :]` has shape `(5, 1, 2)` and `points[None, :, :]` has shape `(1, 5, 2)`. Subtracting them broadcasts to `(5, 5, 2)`: every point minus every other point.
- Squaring, summing over the last axis and taking the square root is Pythagoras: for (0, 0) and (3, 4) that's 5.
- This pattern sits inside k-nearest neighbours and clustering. For big arrays use `scipy.spatial.distance.cdist`, which uses less memory.

</details>

```python
# Check your answer
assert dist.shape == (5, 5), "Expected a 5 × 5 matrix"
assert np.isclose(dist[0, 1], 5.0) and np.isclose(dist[0, 2], 10.0), "Distance from (0,0) to (3,4) is 5"
assert np.allclose(dist, dist.T) and np.allclose(np.diag(dist), 0), "Should be symmetric with zeros on the diagonal"
print("✓ Correct")
```

### 4. One-hot encode labels

Turn `labels` (values 0, 1 or 2) into `one_hot`, an integer array of shape `(5, 3)` with a single 1 in each row at the label's position.

<details>
<summary>Solution</summary>

```python
one_hot = np.eye(3, dtype=int)[labels]
one_hot
```

**How it works**

- `np.eye(3)` is the 3 × 3 identity matrix: row 0 is `[1, 0, 0]`, row 1 is `[0, 1, 0]`, and so on.
- Indexing it with the `labels` array picks one row per label, which is exactly the one-hot encoding.
- The same trick turns class numbers into target vectors for a neural network.

</details>

```python
# Check your answer
assert one_hot.shape == (5, 3), "One row per label, one column per class"
assert (one_hot.sum(axis=1) == 1).all() and (one_hot.argmax(axis=1) == labels).all(), "Each row needs a single 1 at the label"
print("✓ Correct")
```

### 5. Top 3 items per user

Each row of `scores` is a user and each column an item. Create `top3`, a `(4, 3)` array with the column indices of each user's three highest scores, best first.

<details>
<summary>Solution</summary>

```python
top3 = np.argsort(-scores, axis=1)[:, :3]
top3
```

**How it works**

- `np.argsort` returns the positions that would sort each row in ascending order. Sorting `-scores` gives descending order without reversing afterwards.
- `[:, :3]` keeps the first three positions of every row.
- This is how a recommender turns predicted scores into "your top picks". For very wide arrays, `np.argpartition` finds the top k faster without sorting everything.

</details>

```python
# Check your answer
assert top3.shape == (4, 3), "Three item indices per user"
for row, idx in zip(scores, top3):
    assert np.allclose(row[idx], np.sort(row)[::-1][:3]), "Indices should point to the three largest scores, best first"
print("✓ Correct")
```
