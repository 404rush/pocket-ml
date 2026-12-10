# Project: Handwritten Digit Classifier

> Train a convolutional network in PyTorch to read handwritten digits, compare it with a classic baseline, study the mistakes it makes, and package it for prediction. Uses stage 6: tensors, Datasets, augmentation, CNNs, training loops and evaluation.

---

## What You'll Build

A digit reader for scanned forms. You'll write the whole deep learning workflow yourself, in plain PyTorch:

1. A baseline with logistic regression, so you know what "good" means.
2. A small CNN with augmentation, a validation set and early stopping.
3. An error analysis: which digits get confused, and why.
4. A `predict_digit` function that loads the saved model and reads a new image.

It uses scikit-learn's built-in digits dataset (1,797 real scans, 8 × 8 pixels), so it trains in seconds on a laptop CPU. Plan on 5 to 8 hours.

---

## Step 1: Load and Look

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
images, labels = digits.images.astype("float32") / 16.0, digits.target     # pixel values 0..16 -> 0..1
print(images.shape, np.bincount(labels))

fig, axes = plt.subplots(2, 10, figsize=(12, 3))
for ax, img, lab in zip(axes.ravel(), images, labels):
    ax.imshow(img, cmap="gray_r"); ax.set_title(lab); ax.axis("off")
plt.show()
```

**How it works**

- Each image is 8 × 8 grey pixels with values from 0 to 16, scanned from forms filled in by 43 people. Dividing by 16 scales them to 0 to 1.
- The ten classes are almost equally common, so accuracy is a fair headline metric here.
- Always look at the raw images first. You'll see that some 1s and 7s, or 3s and 9s, are hard even for a person.

---

## Step 2: Split and Set a Baseline

```python
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, stratify=labels, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=0)

baseline = LogisticRegression(max_iter=3000).fit(X_train.reshape(len(X_train), -1), y_train)
baseline_acc = baseline.score(X_test.reshape(len(X_test), -1), y_test)
len(X_train), len(X_val), len(X_test), round(baseline_acc, 4)
```

**How it works**

- Train, validation (for early stopping) and test (for the final number) are fixed now and never mixed.
- Logistic regression on the 64 flattened pixels already scores about 96%. That's the bar: a CNN that can't clearly beat it isn't worth the extra complexity.
- On tiny images a linear model does well. On real photos, the gap to a CNN is much bigger.

---

## Step 3: Tensors, Loaders and Augmentation

```python
torch.manual_seed(0)

def to_tensors(x, y):
    return torch.tensor(x).unsqueeze(1), torch.tensor(y, dtype=torch.long)      # add the channel axis: N × 1 × 8 × 8

def augment(batch):
    """Shift each image by up to one pixel in each direction."""
    shifted = torch.empty_like(batch)
    for i, img in enumerate(batch):
        dx, dy = torch.randint(-1, 2, (2,)).tolist()
        shifted[i] = torch.roll(img, shifts=(dy, dx), dims=(1, 2))
    return shifted

train_ds = TensorDataset(*to_tensors(X_train, y_train))
val_x, val_y = to_tensors(X_val, y_val)
test_x, test_y = to_tensors(X_test, y_test)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
xb, yb = next(iter(train_loader))
xb.shape, yb.shape, augment(xb).shape
```

**How it works**

- CNNs expect a channel axis, so `unsqueeze(1)` turns each 8 × 8 image into 1 × 8 × 8.
- `TensorDataset` wraps tensors that already fit in memory, which is simpler than writing a `Dataset` class.
- The augmentation shifts each digit by up to one pixel, because people don't write exactly in the centre. Only the training batches are augmented. Validation and test images stay as they are.
- For real photos, use `torchvision.transforms.v2` (see the Computer Vision sheet) instead of writing augmentations by hand.

---

## Step 4: Define the CNN

```python
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                       # 8 × 8 -> 4 × 4
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 4 * 4, 10))

    def forward(self, x):
        return self.head(self.features(x))

model = DigitCNN()
print(sum(p.numel() for p in model.parameters()), "parameters")
model(xb).shape
```

**How it works**

- Two 3 × 3 convolutions learn small stroke detectors (edges, curves), and pooling halves the resolution so the next layers see larger shapes.
- Batch normalisation keeps each layer's inputs on a steady scale, which makes training faster and less sensitive to the learning rate.
- The head outputs 10 raw scores (logits). `CrossEntropyLoss` applies softmax internally, so there's no softmax layer here.

---

## Step 5: Train With Early Stopping

```python
import copy

def accuracy(m, x, y):
    m.eval()
    with torch.no_grad():
        return (m(x).argmax(1) == y).float().mean().item()

opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()
history, best_acc, best_state, patience, bad_epochs = [], 0.0, None, 8, 0

for epoch in range(60):
    model.train()
    total = 0.0
    for xb, yb in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(augment(xb)), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(val_x), val_y).item()
    val_acc = accuracy(model, val_x, val_y)
    history.append({"epoch": epoch + 1, "train_loss": total / len(train_ds), "val_loss": val_loss, "val_acc": val_acc})
    if val_acc > best_acc:
        best_acc, best_state, bad_epochs = val_acc, copy.deepcopy(model.state_dict()), 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            break

model.load_state_dict(best_state)
hist = pd.DataFrame(history).set_index("epoch")
hist[["train_loss", "val_loss"]].plot(figsize=(7, 3.5), title="Learning curves"); plt.show()
f"stopped after {len(hist)} epochs, best validation accuracy {best_acc:.4f}"
```

**How it works**

- The loop is the standard one: zero the gradients, forward, loss, backward, step. Augmentation happens inside it, so each epoch sees new variations.
- After every epoch the model is scored on the validation set in `eval` mode (dropout off, batch norm frozen). The best weights are kept with `deepcopy`, because `state_dict()` returns live references that keep changing.
- Early stopping ends training when validation accuracy hasn't improved for 8 epochs, then restores the best weights.
- In the learning curves, the training loss sits above the validation loss for a while. That's dropout and augmentation making training harder than evaluation, not a bug.

---

## Step 6: Evaluate on the Test Set

```python
from sklearn.metrics import confusion_matrix

cnn_acc = accuracy(model, test_x, test_y)
with torch.no_grad():
    test_prob = torch.softmax(model(test_x), dim=1).numpy()
test_pred = test_prob.argmax(1)
cm = confusion_matrix(y_test, test_pred)

pairs = pd.DataFrame([(t, p, cm[t, p]) for t in range(10) for p in range(10) if t != p and cm[t, p] > 0],
                     columns=["true", "predicted", "count"]).sort_values("count", ascending=False)
print(f"logistic regression {baseline_acc:.4f}  ->  CNN {cnn_acc:.4f}")
pairs.head(5)
```

**How it works**

- The test set is used once, after every choice has been made with the validation set.
- Error rate is the clearer way to compare: going from about 96% to about 99% accuracy removes most of the remaining mistakes.
- The confused pairs list shows which mistakes remain. Here only three test images are wrong, each read as a 1. With so few, counts can't show a pattern, so look at the images themselves in the next step.

```python
# Check your answer
assert cnn_acc > baseline_acc and cnn_acc > 0.97, f"The CNN should beat the baseline: {cnn_acc:.4f} vs {baseline_acc:.4f}"
print("✓ Correct")
```

---

## Step 7: Look at the Mistakes

```python
wrong = np.where(test_pred != y_test)[0]
fig, axes = plt.subplots(1, max(len(wrong), 1), figsize=(2 * max(len(wrong), 1), 2.4), squeeze=False)
for ax, i in zip(axes.ravel(), wrong):
    ax.imshow(X_test[i], cmap="gray_r"); ax.axis("off")
    ax.set_title(f"true {y_test[i]}\npred {test_pred[i]} ({test_prob[i].max():.0%})", fontsize=9)
plt.show()

confidence = pd.DataFrame({"correct": test_pred == y_test, "confidence": test_prob.max(1)})
confidence.groupby("correct")["confidence"].describe()[["count", "mean", "min"]].round(3)
```

**How it works**

- Looking at the actual misread images tells you whether the model is wrong or the label is. Some scans are ambiguous enough that a person would hesitate too.
- Mistakes usually come with lower confidence. That suggests a practical rule: send images below, say, 90% confidence to a person, and let the model handle the rest.
- This is error analysis, the step that tells you what to improve next: more data for the confused digits, different augmentation, or a review queue.

---

## Step 8: Save and Predict

```python
import tempfile
from pathlib import Path

weights_path = Path(tempfile.mkdtemp()) / "digit_cnn.pt"
torch.save(model.state_dict(), weights_path)

def predict_digit(img_8x8, path=weights_path):
    """img_8x8: 8 × 8 array with values 0..16, as in load_digits."""
    m = DigitCNN()
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    x = torch.tensor(np.asarray(img_8x8, dtype="float32") / 16.0).reshape(1, 1, 8, 8)
    with torch.no_grad():
        prob = torch.softmax(m(x), dim=1)[0]
    return int(prob.argmax()), float(prob.max())

predict_digit(digits.images[1000]), int(digits.target[1000])
```

**How it works**

- Saving the `state_dict` (just the weights) is the recommended way. To load, you rebuild the same class and load the weights into it.
- `weights_only=True` makes `torch.load` refuse to run arbitrary code from the file, which matters when files come from elsewhere.
- `predict_digit` repeats the exact preprocessing used in training (divide by 16, add batch and channel axes). Mismatched preprocessing is the most common reason a model works in a notebook and fails in an app.

```python
# Check your answer
pred, conf = predict_digit(digits.images[1000])
assert pred == digits.target[1000] and 0 < conf <= 1
print("✓ Correct")
```

---

## Make It Yours

- Replace the digits with Fashion-MNIST (28 × 28 clothing images, available from torchvision) and scale the CNN up.
- Add a "reject" option: return "unsure" below a confidence threshold, and measure accuracy on the cases it does answer.
- Visualise the first layer's 32 filters, or which pixels matter most for one prediction (saliency).

## Put It in Your Portfolio

Show the learning curves, the baseline against CNN comparison, and a grid of the mistakes with your reading of each. Then wrap `predict_digit` in a small Gradio or Streamlit app where people can draw a digit. A live demo that people can try gets far more attention than a notebook.
