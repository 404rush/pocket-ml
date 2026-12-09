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

---

## Speed

```python
compiled = torch.compile(model)            # JIT compile (PyTorch 2.x). Biggest gains on GPU
```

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

---

## Reproducibility

```python
import random
random.seed(42); np.random.seed(42); torch.manual_seed(42)
torch.use_deterministic_algorithms(True, warn_only=True)   # slower, but repeatable
torch.use_deterministic_algorithms(False)
```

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
