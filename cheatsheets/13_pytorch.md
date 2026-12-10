# PyTorch Cheat Sheet

> Tensors, autograd, models and the training loop. The most widely used deep learning framework in research and industry.

---

## Setup

```python
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, Dataset, random_split

torch.manual_seed(42)
device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()     # Apple Silicon
    else "cpu"
)
print(torch.__version__, device)
```

**How it works**

- `torch` is the core library, `nn` holds layers and losses, and `torch.nn.functional` (imported as `F`) has the same operations as plain functions.
- `torch.manual_seed(42)` makes weight initialisation and shuffling repeatable.
- The `device` line picks the fastest hardware available: an NVIDIA GPU (`cuda`), an Apple Silicon GPU (`mps`) or the CPU. Every tensor and the model must live on the same device.

---

## Tensors

```python
torch.tensor([[1, 2], [3, 4]])               # from data (copies)
torch.zeros(2, 3), torch.ones(2, 3), torch.eye(3)
torch.full((2, 2), 7.0)
torch.arange(0, 10, 2), torch.linspace(0, 1, 5)
torch.rand(2, 3)                             # uniform [0, 1)
torch.randn(2, 3)                            # standard normal
torch.randint(0, 10, (2, 3))
torch.zeros_like(torch.ones(2, 2))

t = torch.randn(4, 3)
t.shape, t.dtype, t.device                   # torch.Size([4, 3]) torch.float32 cpu
t.float(), t.long(), t.to(torch.float16)     # change dtype
t.to(device)                                 # move to GPU / MPS / CPU
t.numpy()                                    # CPU tensor -> NumPy (shares memory)
torch.from_numpy(np.ones(3))                 # NumPy -> tensor (shares memory, keeps float64)
t.item() if t.numel() == 1 else t[0, 0].item()   # Python number from a 1-element tensor
```

**How it works**

- A **tensor** is PyTorch's array, like a NumPy array that can live on a GPU and track gradients.
- `torch.tensor(data)` copies existing data; `zeros`, `ones`, `eye`, `arange`, `rand` and `randn` create tensors directly, as in NumPy.
- `shape`, `dtype` and `device` are the three things to check when an error appears. `float()`, `long()` and `.to(...)` convert type or move between devices.
- `.numpy()` and `torch.from_numpy()` share memory with NumPy (no copy), so changing one changes the other. `from_numpy` keeps NumPy's `float64`, which most models reject, hence the note.
- `.item()` turns a one-element tensor into a plain Python number, for logging a loss for example.

NumPy arrays default to `float64`, PyTorch models expect `float32`. Convert with `torch.tensor(arr, dtype=torch.float32)`.

---

## Shapes & Indexing

```python
x = torch.arange(12)

x.view(3, 4)                    # reshape, needs contiguous memory (no copy)
x.reshape(3, 4)                 # reshape, copies if it must
x.view(3, 4).T                  # transpose
x.view(3, 4).permute(1, 0)      # reorder any number of dims
x.unsqueeze(0).shape            # (1, 12): add a batch dimension
x.view(1, 12, 1).squeeze().shape  # (12,)
x.view(3, 4).flatten()

a = torch.randn(3, 4)
a[0], a[:, 1], a[a > 0], a[[0, 2]]
torch.cat([a, a], dim=0).shape  # (6, 4)  join along an existing dim
torch.stack([a, a]).shape       # (2, 3, 4)  new dim
torch.chunk(a, 2, dim=1)        # split into pieces
```

**How it works**

- `view` reshapes without copying but needs memory laid out contiguously; `reshape` copies if it must. Use `reshape` when unsure.
- `.T` transposes a 2D tensor and `permute` reorders any number of dimensions (for example images from channels-last to channels-first).
- `unsqueeze(0)` adds a batch dimension of size 1, needed whenever you pass a single example to a model. `squeeze()` removes size-1 dimensions.
- Indexing works like NumPy: rows, columns, boolean masks and lists of positions.
- `cat` joins along an existing dimension, `stack` creates a new one and `chunk` splits a tensor into pieces.

---

## Math

```python
a, b = torch.randn(3, 4), torch.randn(4, 5)

a @ b                           # matrix multiply (3, 5)
a * a, a + 1, a ** 2            # element-wise, broadcasting like NumPy
a.sum(), a.mean(dim=0), a.max(dim=1).values, a.argmax(dim=1)
a.std(), a.abs(), a.exp(), a.clamp(-1, 1)
torch.softmax(a, dim=1), torch.sigmoid(a), torch.relu(a)
torch.where(a > 0, a, torch.zeros_like(a))
torch.einsum("ij,jk->ik", a, b)  # explicit index notation
```

**How it works**

- `@` is matrix multiplication: `(3, 4) @ (4, 5)` gives `(3, 5)`. `*` and `+` work element by element with NumPy-style broadcasting.
- Reductions take a `dim` argument (PyTorch's name for NumPy's `axis`). `max(dim=1)` returns both values and positions, hence `.values`.
- `softmax`, `sigmoid` and `relu` are the activation functions used inside and at the end of networks.
- `einsum` describes a computation with index letters; `"ij,jk->ik"` is matrix multiplication, and the same notation handles batched operations neatly.

---

## Autograd

```python
w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0)
loss = (w * x - 10) ** 2
loss.backward()                  # compute d(loss)/dw
w.grad                           # tensor(-24.)

with torch.no_grad():            # no graph: inference and manual weight updates
    w -= 0.01 * w.grad
w.grad.zero_()                   # gradients accumulate unless you reset them

y = (w * x).detach()             # cut a tensor out of the graph
```

**How it works**

- `requires_grad=True` tells PyTorch to record every operation on `w` so it can compute gradients.
- `loss.backward()` computes d(loss)/dw and stores it in `w.grad`. Here loss = (3w − 10)², so the gradient at w = 2 is 2 × (6 − 10) × 3 = −24.
- Updating weights must happen inside `torch.no_grad()`, so the update itself isn't recorded.
- Gradients **add up** across `backward()` calls, so they must be reset (`zero_()`, or `optimizer.zero_grad()` in a training loop).
- `.detach()` returns a tensor cut off from the graph, for values you want to log or reuse without gradients.

---

## Defining a Model

```python
class MLP(nn.Module):
    def __init__(self, n_in, n_hidden=64, n_out=2, p_drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_out),       # raw scores (logits). No softmax here
        )

    def forward(self, x):
        return self.net(x)

model = MLP(n_in=20).to(device)
print(model)
sum(p.numel() for p in model.parameters() if p.requires_grad)   # trainable parameter count

# Quick models without a class
nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 1))
```

**How it works**

- A model is a class that inherits from `nn.Module`. Layers are created in `__init__`, and `forward` describes how data flows through them.
- `nn.Sequential` chains layers in order: two hidden layers of 64 units with ReLU, dropout for regularisation, and a final `Linear` that outputs one raw score (logit) per class.
- There's no softmax at the end: PyTorch's classification losses expect raw logits and apply softmax internally, which is more numerically stable.
- `.to(device)` moves all the weights to the GPU or CPU. Counting parameters that require gradients tells you the model's size.

| Layer | Use |
|-------|-----|
| `nn.Linear(in, out)` | Fully connected |
| `nn.Conv2d(in_ch, out_ch, k, padding=1)` | Images |
| `nn.Conv1d` | Sequences, audio |
| `nn.LSTM(in, hidden, batch_first=True)` / `nn.GRU` | Recurrent |
| `nn.Embedding(vocab, dim)` | Token IDs -> vectors |
| `nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)` | Attention |
| `nn.BatchNorm1d/2d`, `nn.LayerNorm` | Normalization |
| `nn.Dropout(p)` | Regularization |

---

## Loss Functions

| Task | Last layer outputs | Loss | Target |
|------|--------------------|------|--------|
| Binary | 1 logit | `nn.BCEWithLogitsLoss()` | float 0.0 / 1.0, same shape as output |
| Multiclass | k logits | `nn.CrossEntropyLoss()` | long class index `0..k-1` |
| Multi-label | k logits | `nn.BCEWithLogitsLoss()` | float multi-hot |
| Regression | 1 value | `nn.MSELoss()`, `nn.L1Loss()`, `nn.HuberLoss()` | float |

These losses take raw logits and apply sigmoid / softmax inside, which is numerically stable. Don't add a softmax before `CrossEntropyLoss`.

---

## Data: Dataset & DataLoader

```python
rng = np.random.default_rng(42)
X_np = rng.normal(size=(2000, 20)).astype("float32")
y_np = (X_np[:, :5].sum(axis=1) > 0).astype("int64")

dataset = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np))
train_ds, val_ds = random_split(dataset, [0.8, 0.2], generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)    # shuffle training data only
val_loader = DataLoader(val_ds, batch_size=256)

xb, yb = next(iter(train_loader))
xb.shape, yb.shape        # (64, 20), (64,)

# Custom dataset: load or transform one item at a time
class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return torch.tensor(self.X[i]), torch.tensor(self.y[i])
```

**How it works**

- The toy data is converted from NumPy to tensors; labels are `int64` (`long`) because `CrossEntropyLoss` needs class indices.
- `TensorDataset` pairs features with labels, and `random_split` divides it 80/20 with a seeded generator so the split is repeatable.
- A `DataLoader` serves batches. `shuffle=True` on the training loader reshuffles every epoch, which helps training; validation doesn't need shuffling.
- `next(iter(train_loader))` grabs one batch to check shapes before training.
- A custom `Dataset` only needs `__len__` and `__getitem__`. It's how you load images or text from disk one item at a time.

Add `num_workers=4, pin_memory=True` to the `DataLoader` when loading is slow and you train on a GPU.

---

## The Training Loop

```python
model = MLP(n_in=20).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

def train_one_epoch(model, loader):
    model.train()                              # enables dropout, batchnorm updates
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()                  # 1. reset gradients
        loss = loss_fn(model(xb), yb)          # 2. forward
        loss.backward()                        # 3. backward
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # optional, stabilizes training
        optimizer.step()                       # 4. update weights
        total += loss.item() * len(xb)
    return total / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()                               # disables dropout, freezes batchnorm stats
    total, correct = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    n = len(loader.dataset)
    return total / n, correct / n

best_loss, patience, bad_epochs = float("inf"), 5, 0
for epoch in range(30):
    train_loss = train_one_epoch(model, train_loader)
    val_loss, val_acc = evaluate(model, val_loader)
    scheduler.step(val_loss)
    if val_loss < best_loss - 1e-4:            # early stopping
        best_loss, bad_epochs = val_loss, 0
        torch.save(model.state_dict(), "best.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break
    if epoch % 5 == 0:
        print(f"epoch {epoch:2d} train {train_loss:.4f} val {val_loss:.4f} acc {val_acc:.3f}")

model.load_state_dict(torch.load("best.pt", weights_only=True))
```

**How it works**

- `AdamW` is a strong default optimizer; `weight_decay` gently shrinks weights to reduce overfitting. `ReduceLROnPlateau` halves the learning rate when validation loss stops improving.
- `train_one_epoch` runs the four steps on every batch: `zero_grad` clears old gradients, the forward pass computes the loss, `backward` computes new gradients and `step` updates the weights. `clip_grad_norm_` caps very large gradients for stability.
- `model.train()` turns on dropout and batch-norm updates, and `model.eval()` turns them off for validation.
- `@torch.no_grad()` on `evaluate` skips gradient tracking, making validation faster and lighter.
- The epoch loop records validation loss, steps the scheduler, saves the best weights to `best.pt` and stops early after 5 epochs without improvement. Finally the best weights are loaded back.

---

## Inference

```python
model.eval()
with torch.inference_mode():                   # like no_grad, slightly faster
    logits = model(torch.from_numpy(X_np[:5]).to(device))
    probs = torch.softmax(logits, dim=1)       # multiclass probabilities
    preds = probs.argmax(dim=1).cpu().numpy()

# Binary model with 1 output logit:
# probs = torch.sigmoid(logits).squeeze(1); preds = (probs > 0.5).long()
```

**How it works**

- `model.eval()` plus `torch.inference_mode()` is the standard setup for predictions: no dropout and no gradient tracking.
- `softmax(logits, dim=1)` turns each row's logits into probabilities, and `argmax` picks the class. `.cpu().numpy()` brings results back for NumPy or pandas.
- For a binary model with a single output logit, use `sigmoid` and a 0.5 threshold instead, as the comment shows.

---

## CNN for Images

```python
class SmallCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                    # global average pooling
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):                               # x: (batch, channels, height, width)
        return self.head(self.features(x))

SmallCNN()(torch.randn(8, 3, 32, 32)).shape             # (8, 10)
```

**How it works**

- Each `Conv2d` learns 3x3 image filters; `BatchNorm2d` stabilises training, `ReLU` adds non-linearity and `MaxPool2d(2)` halves the height and width.
- `AdaptiveAvgPool2d(1)` averages each feature map to one value, so the network accepts any image size.
- The `head` flattens those 128 values, applies dropout and outputs 10 class scores.
- Inputs are channels-first `(batch, channels, height, width)`; the final line confirms 8 images produce 8 rows of 10 scores. See the Computer Vision sheet for training on real images.

PyTorch images are channels-first `(N, C, H, W)`. Keras and most image files are channels-last `(N, H, W, C)`. Use `.permute(0, 3, 1, 2)` to convert.

---

## Transfer Learning (torchvision)

Downloads ImageNet weights on first use (`pip install torchvision`).

<!-- norun -->
```python
from torchvision import models, transforms, datasets

weights = models.ResNet18_Weights.DEFAULT
backbone = models.resnet18(weights=weights)
preprocess = weights.transforms()                   # the exact resize / normalize it was trained with

for p in backbone.parameters():                     # 1. freeze
    p.requires_grad = False
backbone.fc = nn.Linear(backbone.fc.in_features, 5) # 2. new head for 5 classes (trainable)

optimizer = torch.optim.AdamW(backbone.fc.parameters(), lr=1e-3)

train_data = datasets.ImageFolder("data/train", transform=preprocess)   # one folder per class
loader = DataLoader(train_data, batch_size=32, shuffle=True)

# 3. later: unfreeze the last block and fine-tune with a small learning rate
for p in backbone.layer4.parameters():
    p.requires_grad = True
optimizer = torch.optim.AdamW([
    {"params": backbone.layer4.parameters(), "lr": 1e-5},
    {"params": backbone.fc.parameters(), "lr": 1e-4},
])
```

**How it works**

- `ResNet18_Weights.DEFAULT` loads ImageNet-trained weights, and `weights.transforms()` returns the exact preprocessing they expect.
- Freezing all parameters, then replacing `fc` with a new `Linear` layer for 5 classes, means only the new head trains at first.
- `ImageFolder` reads images from one folder per class.
- Later, unfreezing `layer4` and giving it a much lower learning rate than the head (parameter groups in `AdamW`) fine-tunes the deepest features without wrecking them.

---

## Sequences

```python
class LSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=64, n_out=1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, n_out)

    def forward(self, x):                 # x: (batch, time, features)
        out, (h, c) = self.lstm(x)
        return self.fc(out[:, -1])        # last time step

LSTMClassifier(n_features=4)(torch.randn(8, 30, 4)).shape   # (8, 1)

class TextClassifier(nn.Module):
    def __init__(self, vocab_size, dim=64, n_out=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.fc = nn.Linear(dim, n_out)

    def forward(self, tokens):            # tokens: (batch, seq_len) of ints, 0 = padding
        mask = tokens == 0
        h = self.encoder(self.emb(tokens), src_key_padding_mask=mask)
        h = h.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1, keepdim=True).clamp(min=1)
        return self.fc(h)

TextClassifier(vocab_size=1000)(torch.randint(1, 1000, (8, 50))).shape   # (8, 2)
```

**How it works**

- `nn.LSTM` with `batch_first=True` expects `(batch, time, features)`. It returns outputs for every step plus the final hidden and cell states.
- `out[:, -1]` takes the output at the last time step, which summarises the sequence, and a `Linear` layer turns it into a prediction.
- The text model embeds token IDs into vectors (`padding_idx=0` keeps padding at zero), runs a 2-layer transformer encoder, then averages the outputs.
- `src_key_padding_mask` tells attention to ignore padding, and the masked average divides only by the real tokens.

---

## Saving & Loading

```python
torch.save(model.state_dict(), "model.pt")             # recommended: weights only

restored = MLP(n_in=20)                                # rebuild the same architecture
restored.load_state_dict(torch.load("model.pt", weights_only=True, map_location="cpu"))
restored.eval()

# Checkpoint to resume training
torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
           "checkpoint.pt")
ckpt = torch.load("checkpoint.pt", weights_only=True)
model.load_state_dict(ckpt["model"]); optimizer.load_state_dict(ckpt["optimizer"])

# Export a self-contained graph for deployment
ep = torch.export.export(model.cpu().eval(), (torch.randn(1, 20),))
```

**How it works**

- Saving the `state_dict` (just the weights) is the recommended approach; to load it you rebuild the same model class and call `load_state_dict`.
- `weights_only=True` makes `torch.load` refuse arbitrary Python objects, which protects you from malicious files; `map_location="cpu"` loads GPU-trained weights on a CPU-only machine.
- A **checkpoint** also stores the optimizer state and epoch number so training can resume exactly where it stopped.
- `torch.export` captures the model as a standalone graph for deployment tools.

---

## Speed

```python
compiled = torch.compile(model)            # JIT compile (PyTorch 2.x). Biggest gains on GPU
```

**How it works**

- `torch.compile` traces the model and generates optimised code the first time it runs, often giving a solid speed-up on GPUs with no other changes. The compiled model is used exactly like the original.

Mixed precision on a CUDA GPU:

<!-- norun -->
```python
scaler = torch.amp.GradScaler("cuda")
for xb, yb in train_loader:
    xb, yb = xb.to("cuda"), yb.to("cuda")
    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(xb), yb)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

**How it works**

- **Mixed precision** runs most operations in 16-bit floats on CUDA GPUs, roughly doubling speed and halving memory.
- `torch.autocast` chooses precision per operation automatically, and `GradScaler` scales the loss up before `backward` so small gradients don't round to zero, then scales them back before the optimizer step.

---

## Reproducibility

```python
import random
random.seed(42); np.random.seed(42); torch.manual_seed(42)
torch.use_deterministic_algorithms(True, warn_only=True)   # slower, but repeatable
torch.use_deterministic_algorithms(False)
```

**How it works**

- Seeding Python's `random`, NumPy and PyTorch together covers every source of randomness in a typical script.
- `use_deterministic_algorithms(True)` forces repeatable GPU operations (slower); `warn_only=True` warns instead of failing when an operation has no deterministic version. The second line switches it back off.

---

## Keras ↔ PyTorch

| Keras | PyTorch |
|-------|---------|
| `layers.Dense(64)` | `nn.Linear(in_features, 64)` (input size required) |
| `model.compile(...)` + `model.fit(...)` | Write the loop: zero_grad, forward, loss, backward, step |
| `softmax` + `sparse_categorical_crossentropy` | Logits + `nn.CrossEntropyLoss` |
| `sigmoid` + `binary_crossentropy` | Logit + `nn.BCEWithLogitsLoss` |
| `training=True` argument | `model.train()` / `model.eval()` |
| `model.save("m.keras")` | `torch.save(model.state_dict(), "m.pt")` |
| Channels last `(N, H, W, C)` | Channels first `(N, C, H, W)` |

Higher-level wrappers that write the loop for you: PyTorch Lightning, Hugging Face Accelerate, skorch (sklearn API).

---

## Common Mistakes

- Forgetting `optimizer.zero_grad()`. Gradients add up across batches.
- Forgetting `model.eval()` before validation, so dropout and batchnorm stay in training mode.
- Applying softmax before `nn.CrossEntropyLoss`, or sigmoid before `nn.BCEWithLogitsLoss`.
- Wrong target dtype: `CrossEntropyLoss` wants `long` class indices, `BCEWithLogitsLoss` wants `float`.
- Model on GPU, data on CPU (or the reverse): "Expected all tensors to be on the same device".
- `float64` NumPy arrays going into a `float32` model: "mat1 and mat2 must have the same dtype".
- Calling `.item()` or `.cpu()` inside the inner loop on every step slows GPU training.
- `torch.load` on files you didn't create. Keep `weights_only=True`.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(13)
images = torch.randn(32, 3, 28, 28)                      # a batch of 32 RGB images
ex_rng = np.random.default_rng(13)
house = pd.DataFrame({
    "area": ex_rng.uniform(40, 200, 1200),
    "rooms": ex_rng.integers(1, 6, 1200),
    "age": ex_rng.uniform(0, 50, 1200),
})
house["price"] = 0.9 * house["area"] + 12 * house["rooms"] - 0.6 * house["age"] + ex_rng.normal(0, 8, 1200)
```

**How it works**

- `images` has PyTorch's usual image layout: batch, channels, height, width.
- `house` is a small regression table: price depends linearly on area, rooms and age, plus noise. The features are on different scales, so scaling will matter.

### 1. Reshape a batch

From `images`, create `flat` with shape `(32, 2352)` (one row per image) and `channels_last` with shape `(32, 28, 28, 3)`.

<details>
<summary>Solution</summary>

```python
flat = images.flatten(start_dim=1)            # or images.view(32, -1)
channels_last = images.permute(0, 2, 3, 1)
flat.shape, channels_last.shape
```

**How it works**

- `flatten(start_dim=1)` keeps the batch dimension and merges everything after it: 3 × 28 × 28 = 2,352 values per image. That's what a fully connected layer expects.
- `permute` reorders dimensions without copying data. Matplotlib and most image libraries want height, width, channels, so you permute before plotting.
- After `permute`, the tensor isn't contiguous in memory. Call `.contiguous()` before `.view()` on it, or use `.reshape()`, which copies when it has to.

</details>

```python
# Check your answer
assert flat.shape == (32, 2352) and torch.equal(flat[5], images[5].flatten()), "Each row should be one whole image"
assert channels_last.shape == (32, 28, 28, 3) and torch.equal(channels_last[0, :, :, 1], images[0, 1])
print("✓ Correct")
```

### 2. Gradients with autograd

For `x = [1, 2, 3]`, `y = [2, 4, 7]` and a weight `w = 1.5` that requires a gradient, compute the mean squared error of `w * x` against `y` as `loss`, call backward, and store the gradient of `w` as a Python float `grad_w`.

<details>
<summary>Solution</summary>

```python
x_t = torch.tensor([1.0, 2.0, 3.0])
y_t = torch.tensor([2.0, 4.0, 7.0])
w = torch.tensor(1.5, requires_grad=True)

loss = ((w * x_t - y_t) ** 2).mean()
loss.backward()
grad_w = w.grad.item()
loss.item(), grad_w
```

**How it works**

- `requires_grad=True` tells PyTorch to record every operation on `w`. `loss.backward()` walks that record backwards and fills in `w.grad`.
- By hand: the gradient of `mean((w·x − y)²)` is `mean(2·x·(w·x − y))`, which is −20/3, about −6.67, here. The negative sign says increasing `w` would lower the loss.
- Gradients add up across `backward()` calls. In a training loop you reset them every step with `optimizer.zero_grad()`.

</details>

```python
# Check your answer
assert np.isclose(grad_w, -20 / 3, atol=1e-5), f"Expected about -6.67, got {grad_w}"
print("✓ Correct")
```

### 3. Define a model and count its parameters

Write `MLP(n_in, hidden, n_out)`: a `nn.Module` with two hidden layers of size `hidden`, ReLU after each, and dropout of 0.2 before the output layer. Create `net = MLP(3, 32, 1)` and store its number of trainable parameters in `n_params`.

<details>
<summary>Solution</summary>

```python
class MLP(nn.Module):
    def __init__(self, n_in, hidden, n_out):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.layers(x)

net = MLP(3, 32, 1)
n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
n_params
```

**How it works**

- Layers created in `__init__` are registered automatically, so `net.parameters()` finds them for the optimiser.
- Each `Linear(a, b)` has `a × b` weights plus `b` biases: (3·32 + 32) + (32·32 + 32) + (32·1 + 1) = 1,217.
- Dropout has no parameters. It only behaves differently in training and evaluation mode, which is why `model.train()` and `model.eval()` matter.

</details>

```python
# Check your answer
assert n_params == 1217, f"Expected 1,217 parameters, got {n_params}"
assert net(torch.randn(5, 3)).shape == (5, 1), "The output should have shape (batch, 1)"
print("✓ Correct")
```

### 4. A Dataset for a DataFrame

Write `TableDataset(df, features, target)` that stores the features and target as `float32` tensors and returns `(x, y)` pairs, where `y` has shape `(1,)`. Wrap it in a `DataLoader` with batch size 64 and shuffling, as `house_loader`.

<details>
<summary>Solution</summary>

```python
class TableDataset(Dataset):
    def __init__(self, df, features, target):
        self.X = torch.tensor(df[features].to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(df[[target]].to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]

house_ds = TableDataset(house, ["area", "rooms", "age"], "price")
house_loader = DataLoader(house_ds, batch_size=64, shuffle=True)
xb, yb = next(iter(house_loader))
len(house_ds), xb.shape, yb.shape
```

**How it works**

- A `Dataset` needs only `__len__` and `__getitem__`. Converting to tensors once in `__init__` is much faster than converting a row at a time.
- `df[[target]]` (double brackets) keeps the target as a column, so `y` has shape `(1,)` and batches come out as `(64, 1)`, matching the model's output. A shape of `(64,)` against `(64, 1)` would broadcast silently in the loss and give wrong gradients.
- `DataLoader` handles batching and shuffling, and with `num_workers` it can load batches in parallel.

</details>

```python
# Check your answer
assert len(house_ds) == 1200 and house_ds[0][0].dtype == torch.float32
assert xb.shape == (64, 3) and yb.shape == (64, 1), "Batches should be (64, 3) and (64, 1)"
print("✓ Correct")
```

### 5. Train with a validation set

Standardise the three features using statistics from the first 1,000 rows only, train `MLP(3, 32, 1)` on those rows for 150 epochs (Adam, learning rate 0.01, batch size 64), and store the mean squared error on the last 200 rows as `val_mse`. Use `torch.manual_seed(0)` before creating the model.

<details>
<summary>Solution</summary>

```python
features = ["area", "rooms", "age"]
tr_df, va_df = house.iloc[:1000], house.iloc[1000:]
mu, sd = tr_df[features].mean(), tr_df[features].std()
tr_df = tr_df.assign(**((tr_df[features] - mu) / sd))
va_df = va_df.assign(**((va_df[features] - mu) / sd))

torch.manual_seed(0)
model = MLP(3, 32, 1)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()
tr_loader = DataLoader(TableDataset(tr_df, features, "price"), batch_size=64, shuffle=True)
va_ds = TableDataset(va_df, features, "price")

for epoch in range(150):
    model.train()
    for xb, yb in tr_loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()

model.eval()
with torch.no_grad():
    val_mse = loss_fn(model(va_ds.X), va_ds.y).item()
round(val_mse, 1)
```

**How it works**

- The scaling statistics come from training rows only, for the same leakage reason as in scikit-learn.
- Each step follows the same four lines: zero the old gradients, compute the loss, backpropagate, update. Forgetting `zero_grad()` makes gradients pile up across batches.
- `model.eval()` turns dropout off, and `torch.no_grad()` skips gradient tracking, which saves memory during evaluation.
- The noise in the prices has a standard deviation of 8, so an MSE near 64 is as good as any model can do. In a real project, record the validation loss each epoch and keep the best model (early stopping).

</details>

```python
# Check your answer
assert val_mse < 120, f"Validation MSE should be close to the noise level (64), got {val_mse:.1f}"
assert not model.training, "Switch to eval mode before evaluating"
print("✓ Correct")
```
