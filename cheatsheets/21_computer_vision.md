# Computer Vision Cheat Sheet

> Images as tensors, transforms and augmentation, training and fine-tuning CNNs, evaluating them, and a first look at detection, with PyTorch and torchvision.

---

## Setup

```python
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision import datasets, models
from torchvision.transforms import v2
from PIL import Image

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.__version__, torchvision.__version__
```

**How it works**

- `torchvision` is PyTorch's computer vision library: datasets, image transforms and ready-made models. Install it with `pip install torch torchvision`.
- `transforms.v2` is the current transforms API. The older `torchvision.transforms` still works, but v2 is faster and also handles bounding boxes and masks.
- `PIL` (the Pillow library) opens and saves image files.
- Vision models are slow on a CPU. A GPU (`"cuda"`) makes training 10x to 50x faster, and free notebooks such as Google Colab and Kaggle provide one.

---

## Images as Tensors

```python
img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8))
img.size, img.mode                       # ((160, 120), 'RGB'): PIL reports width, height

arr = np.asarray(img)
arr.shape, arr.dtype                     # ((120, 160, 3), dtype('uint8')): height, width, channels

tensor = v2.functional.to_image(img)     # PyTorch layout: channels first
tensor.shape, tensor.dtype               # (torch.Size([3, 120, 160]), torch.uint8)

as_float = v2.functional.to_dtype(tensor, torch.float32, scale=True)
as_float.min().item() >= 0, as_float.max().item() <= 1    # (True, True): pixels now in [0, 1]
batch = as_float.unsqueeze(0)            # (1, 3, 120, 160): add a batch dimension
```

**How it works**

- A colour image is a 3D grid of numbers: height x width x 3 colour channels (red, green, blue), each an integer from 0 to 255.
- PIL describes size as `(width, height)`, NumPy as `(height, width, channels)`, and PyTorch as `(channels, height, width)`. Mixing these up is the most common vision bug, so print shapes as you go.
- `to_image` converts to PyTorch's channels-first layout, and `to_dtype(..., scale=True)` turns 0 to 255 integers into 0 to 1 floats, which is what models expect.
- Models always take a **batch**, shaped `(N, C, H, W)`. `unsqueeze(0)` turns a single image into a batch of one.

---

## Transforms & Augmentation

```python
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(64, scale=(0.7, 1.0)),     # random zoom + crop to 64x64
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
eval_tf = v2.Compose([
    v2.ToImage(),
    v2.Resize(72),
    v2.CenterCrop(64),                              # same every time
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_tf(img).shape, eval_tf(img).shape            # both torch.Size([3, 64, 64])
```

**How it works**

- `Compose` chains transforms that run in order on every image as it's loaded.
- The **training** transforms are random: a slightly different crop, flip and colour on every pass. This **data augmentation** shows the model many variations of each image, which reduces overfitting a lot when you have few images.
- The **evaluation** transforms are fixed: resize, then crop the centre. Validation and test images must be processed the same way every time, or your scores will wobble.
- `Normalize` subtracts the mean and divides by the standard deviation per channel. These particular numbers are the ImageNet statistics that pretrained models were trained with; use them whenever you fine-tune such a model.
- Only flip or rotate if it makes sense for your images: flipping a photo of a cat is fine, flipping text or a road sign changes its meaning.

---

## Datasets & DataLoaders

```python
full = datasets.FakeData(size=600, image_size=(3, 64, 64), num_classes=4, transform=eval_tf, random_offset=0)
train_ds, val_ds = random_split(full, [0.8, 0.2], generator=torch.Generator().manual_seed(0))

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

images, labels = next(iter(train_loader))
images.shape, labels[:8]          # (torch.Size([32, 3, 64, 64]), tensor([...]))
```

**How it works**

- `FakeData` generates random images with random labels. It downloads nothing, so it's perfect for checking that a pipeline runs before you plug in real data. (A model can't learn anything real from it.)
- `random_split` divides a dataset into training and validation parts; the seeded generator makes the split the same every run.
- A `DataLoader` serves the data in shuffled **batches**. Each batch of images has shape `(32, 3, 64, 64)`.

Your own images, one folder per class (`data/train/cat/*.jpg`, `data/train/dog/*.jpg`):

<!-- norun -->
```python
train_ds = datasets.ImageFolder("data/train", transform=train_tf)
val_ds = datasets.ImageFolder("data/val", transform=eval_tf)
train_ds.classes                  # ['cat', 'dog'] from the folder names
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
```

**How it works**

- `ImageFolder` is how you load real images: it reads one sub-folder per class and uses the folder names as class names. Give the training set the random `train_tf` and the validation set the fixed `eval_tf`.
- `num_workers` loads images in parallel processes and `pin_memory` speeds up copying to the GPU. Raise `num_workers` if the GPU sits idle waiting for data.

---

## A Small CNN

```python
class SmallCNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))

cnn = SmallCNN().to(device)
cnn(images.to(device)).shape                                  # torch.Size([32, 4]): one score per class
sum(p.numel() for p in cnn.parameters())                      # number of weights
```

**How it works**

- A **convolution** (`Conv2d`) slides small 3x3 filters over the image. Each filter learns to respond to a pattern: early layers find edges and colours, deeper layers combine them into textures and shapes.
- Each `block` is the classic recipe: convolution, batch normalisation (keeps training stable), ReLU (adds non-linearity), then `MaxPool2d(2)`, which halves the height and width so later layers see a wider area.
- Three blocks go from 3 colour channels to 128 learned feature channels while the image shrinks from 64x64 to 8x8.
- `AdaptiveAvgPool2d(1)` averages each feature map to one number, so the model works for any input size. `Linear` then maps the 128 features to one score (logit) per class.
- The output has shape `(32, 4)`: for each of the 32 images, 4 raw scores. `CrossEntropyLoss` turns these into probabilities during training.

---

## Training Loop

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(cnn.parameters(), lr=1e-3, weight_decay=1e-4)

def run_epoch(model, loader, train):
    model.train(train)
    total_loss, correct, seen = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = loss_fn(logits, yb)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(xb)
        correct += (logits.argmax(1) == yb).sum().item()
        seen += len(xb)
    return total_loss / seen, correct / seen

for epoch in range(2):
    tr_loss, tr_acc = run_epoch(cnn, train_loader, train=True)
    va_loss, va_acc = run_epoch(cnn, val_loader, train=False)
    print(f"epoch {epoch}: train {tr_loss:.3f}/{tr_acc:.2f}  val {va_loss:.3f}/{va_acc:.2f}")
```

**How it works**

- `run_epoch` handles both training and validation, so the two can't drift apart. `model.train(train)` switches dropout and batch norm between training and evaluation behaviour.
- `torch.set_grad_enabled(train)` only tracks gradients when training, which saves memory during validation.
- The four training steps are the same as in every PyTorch model: forward pass, loss, `zero_grad` + `backward` to compute gradients, `step` to update weights.
- We track loss and accuracy per epoch for both sets. Training accuracy far above validation accuracy means overfitting: add augmentation, dropout or more data.
- On `FakeData` the accuracy stays near chance (25% for 4 classes) because the labels are random. Swap in `ImageFolder` data and the same loop learns real patterns.

---

## Transfer Learning

Building the architecture needs no download:

```python
backbone = models.resnet18(weights=None)                  # same layers as the pretrained model
for p in backbone.parameters():
    p.requires_grad = False                               # 1. freeze everything
backbone.fc = nn.Linear(backbone.fc.in_features, 4)       # 2. new head for 4 classes (trainable)

trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
total = sum(p.numel() for p in backbone.parameters())
trainable, total                                          # only the head (2,052 weights) trains
head_optimizer = torch.optim.AdamW(backbone.fc.parameters(), lr=1e-3)
```

**How it works**

- Training a CNN from scratch needs a lot of images. **Transfer learning** starts from a model already trained on ImageNet (1.2 million photos), which already knows edges, textures and shapes. With a few hundred images per class it usually beats a model trained from scratch by a wide margin.
- Step 1: freeze the pretrained layers (`requires_grad = False`), so their weights don't change.
- Step 2: replace the final layer `fc` with a new one sized for your classes. Only this small head trains at first, which is fast and needs little data.

With real pretrained weights (downloads about 45 MB once):

<!-- norun -->
```python
weights = models.ResNet18_Weights.DEFAULT
backbone = models.resnet18(weights=weights)
preprocess = weights.transforms()                         # the exact resize and normalisation it expects
backbone.fc = nn.Linear(backbone.fc.in_features, len(train_ds.classes))

# After the head has trained for a few epochs, unfreeze the last block and fine-tune gently
for p in backbone.layer4.parameters():
    p.requires_grad = True
optimizer = torch.optim.AdamW([
    {"params": backbone.layer4.parameters(), "lr": 1e-5},
    {"params": backbone.fc.parameters(), "lr": 1e-4},
])
```

**How it works**

- Step 3 (optional): unfreeze the last block and keep training with a **much smaller** learning rate for it than for the head, so you adjust the pretrained features without destroying them.
- `weights.transforms()` gives exactly the preprocessing the model was trained with. Using different normalisation quietly costs accuracy.

---

## Evaluation

```python
from sklearn.metrics import classification_report, confusion_matrix

@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    preds, targets = [], []
    for xb, yb in loader:
        preds.append(model(xb.to(device)).argmax(1).cpu())
        targets.append(yb)
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()

y_pred, y_true = predict_all(cnn, val_loader)
confusion_matrix(y_true, y_pred)
print(classification_report(y_true, y_pred, digits=3, zero_division=0))
```

**How it works**

- `@torch.no_grad()` turns off gradient tracking for the whole function: faster and lighter for inference.
- We collect predictions batch by batch, move them back to the CPU, and join them into NumPy arrays so scikit-learn's metrics can use them.
- The **confusion matrix** shows which classes get mixed up (rows are true classes, columns are predictions). In vision this often reveals look-alike classes or a labelling problem.
- `classification_report` gives precision, recall and F1 per class. `zero_division=0` avoids warnings when a class is never predicted. See the Model Evaluation sheet for choosing the right metric.

---

## Predict a Single Image

```python
def predict_image(model, pil_image, class_names, transform=eval_tf):
    model.eval()
    x = transform(pil_image).unsqueeze(0).to(device)       # (1, 3, 64, 64)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()
    top = probs.argsort(descending=True)[:3]
    return [(class_names[i], round(probs[i].item(), 3)) for i in top]

predict_image(cnn, img, class_names=["cat", "dog", "bird", "fish"])   # top 3 (label, probability)
```

**How it works**

- A single image goes through the **same evaluation transform** as the validation data, then `unsqueeze(0)` adds the batch dimension.
- `softmax` turns the 4 logits into probabilities that sum to 1, and `[0]` takes the only image in the batch.
- `argsort(descending=True)[:3]` finds the three most likely classes. Showing the top few with probabilities is more honest than a single label, especially when the model is unsure.
- In a real app, open the file with `Image.open(path).convert("RGB")`; `convert` handles greyscale and transparent PNGs.

---

## What Is the Model Looking At?

```python
def saliency_map(model, image_tensor, target_class):
    model.eval()
    x = image_tensor.unsqueeze(0).to(device).requires_grad_(True)
    score = model(x)[0, target_class]
    score.backward()
    return x.grad.abs().max(dim=1)[0][0].cpu()       # (H, W): importance of each pixel

sal = saliency_map(cnn, eval_tf(img), target_class=0)
sal.shape                                            # torch.Size([64, 64])
```

**How it works**

- A **saliency map** asks: which pixels, if changed slightly, would change the score for this class the most? That's exactly the gradient of the class score with respect to the input image.
- `requires_grad_(True)` on the **image** (not the weights) lets `backward()` compute that gradient.
- Taking the absolute value and the maximum across the 3 colour channels gives one importance value per pixel, which you can show as a heatmap over the image.
- If the bright areas are on the background instead of the object (snow behind "wolf", a watermark), the model learned a shortcut. Grad-CAM (the `pytorch-grad-cam` package) gives smoother, easier-to-read maps.

---

## Detection & Segmentation

```python
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

detector = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None, num_classes=3).eval()
with torch.no_grad():
    out = detector([torch.rand(3, 320, 320)])        # a list of images, any sizes
out[0].keys()                                        # boxes, labels, scores
```

**How it works**

- **Detection** finds every object and draws a box around it, so its output is a list of boxes, class labels and confidence scores per image instead of a single label.
- torchvision detection models take a **list** of image tensors (they can differ in size) and return a list of dictionaries.
- `num_classes=3` means two object classes plus the background. With `weights=None` the boxes are meaningless; in practice you load `weights="DEFAULT"` (a download) and fine-tune on your labelled boxes.
- For real projects, the `ultralytics` YOLO package is the most popular way to train detectors quickly, and labelling tools like Label Studio or CVAT produce the box annotations you need.


| Task | Output | torchvision models |
|------|--------|--------------------|
| Classification | One label per image | `resnet50`, `efficientnet_b0`, `convnext_tiny`, `vit_b_16` |
| Object detection | Boxes + labels + scores | `fasterrcnn_resnet50_fpn_v2`, `retinanet_resnet50_fpn`, `ssdlite320_mobilenet_v3_large` |
| Semantic segmentation | A class for every pixel | `deeplabv3_resnet50`, `fcn_resnet50` |
| Instance segmentation | A mask per object | `maskrcnn_resnet50_fpn_v2` |

---

## Common Mistakes

- **Shape order mix-ups**: PIL is (W, H), NumPy is (H, W, C), PyTorch is (C, H, W). Print shapes.
- Forgetting to scale pixels to [0, 1] and normalise, or normalising differently from the pretrained model.
- Random augmentation on validation or test images. Use fixed transforms there.
- Fine-tuning a pretrained network with a large learning rate, which wipes out what it learned.
- Images of the same object (or the same patient, the same video) landing in both train and validation, which inflates the score. Split by group.
- Judging a model by accuracy alone on imbalanced classes. Read the confusion matrix.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates the data the exercises use.

```python
import numpy as np
import torch
from torch import nn
from torchvision import models
from torchvision.transforms import v2

torch.manual_seed(21)
ex_rng = np.random.default_rng(21)
photo = ex_rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)   # an image as most libraries load it: H × W × C
logits = torch.randn(200, 10)                                         # model scores for 200 images, 10 classes
true_labels = torch.where(torch.rand(200) < 0.6, logits.argmax(1), torch.randint(0, 10, (200,)))
```

**How it works**

- `photo` is a random 96 × 128 RGB image stored the way PIL, OpenCV and NumPy store images: height, width, channels, with whole numbers from 0 to 255.
- `logits` are raw model scores for 200 images and 10 classes. `true_labels` agree with the top score about 60% of the time, so accuracy is far from perfect.

### 1. From a NumPy image to a model-ready tensor

Create `to_tensor`, a `v2.Compose` that turns `photo` into a `float32` tensor of shape `(3, 96, 128)` with values between 0 and 1. Store the result in `img_t`.

<details>
<summary>Solution</summary>

```python
to_tensor = v2.Compose([
    v2.ToImage(),                              # H × W × C array -> C × H × W tensor
    v2.ToDtype(torch.float32, scale=True),     # 0..255 integers -> 0..1 floats
])
img_t = to_tensor(photo)
img_t.shape, img_t.dtype, float(img_t.min()), float(img_t.max())
```

**How it works**

- PyTorch models expect channels first. `ToImage` moves the channel axis and wraps the result as an image tensor.
- `ToDtype(..., scale=True)` converts the type and divides by 255. Without `scale=True` you get floats from 0 to 255, which silently ruins training.
- Pretrained models then expect `v2.Normalize` with the mean and standard deviation they were trained with.

</details>

```python
# Check your answer
assert img_t.shape == (3, 96, 128) and img_t.dtype == torch.float32
assert 0 <= img_t.min() and img_t.max() <= 1, "Scale the values to 0..1"
assert np.isclose(img_t[0, 5, 7].item(), photo[5, 7, 0] / 255), "Channel 0 at (5, 7) should be photo[5, 7, 0] / 255"
print("✓ Correct")
```

### 2. Training and evaluation transforms

Create `train_tf` (random resized crop to 64 × 64, random horizontal flip, then the steps from exercise 1) and `eval_tf` (resize to 72, centre crop to 64, then the same steps). Both must output `(3, 64, 64)`.

<details>
<summary>Solution</summary>

```python
train_tf = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(64, scale=(0.6, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ToDtype(torch.float32, scale=True),
])
eval_tf = v2.Compose([
    v2.ToImage(),
    v2.Resize(72, antialias=True),
    v2.CenterCrop(64),
    v2.ToDtype(torch.float32, scale=True),
])
train_tf(photo).shape, eval_tf(photo).shape
```

**How it works**

- Augmentation shows the model a slightly different crop and orientation each epoch, which acts like extra training data.
- Evaluation must be deterministic: the same image always gives the same tensor, so your validation score means something.
- Only use augmentations that keep the label true. Flipping a cat is fine; flipping a "6" can turn it into something else.

</details>

```python
# Check your answer
assert train_tf(photo).shape == (3, 64, 64) and eval_tf(photo).shape == (3, 64, 64)
assert torch.equal(eval_tf(photo), eval_tf(photo)), "eval_tf must give the same output every time"
assert not all(torch.equal(train_tf(photo), train_tf(photo)) for _ in range(3)), "train_tf should be random"
print("✓ Correct")
```

### 3. How many features reach the classifier?

For the convolutional stack below, find the number of values per image after `features` for a `(3, 64, 64)` input, without working it out by hand. Store it in `n_flat`, then build `classifier = nn.Linear(n_flat, 10)`.

```text
features = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
)
```

<details>
<summary>Solution</summary>

```python
features = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
)
with torch.no_grad():
    out = features(torch.zeros(1, 3, 64, 64))
n_flat = out.flatten(1).shape[1]
classifier = nn.Linear(n_flat, 10)
out.shape, n_flat
```

**How it works**

- Pushing one dummy image through the layers and reading the output shape is quicker and safer than doing the arithmetic. Here: 64 → 32 → 16, then a 3 × 3 convolution without padding gives 14, and pooling gives 7. That's 64 × 7 × 7 = 3,136.
- `torch.no_grad()` skips gradient tracking because this is just a shape check.
- `nn.LazyLinear(10)` works this out on the first batch automatically, if you prefer.

</details>

```python
# Check your answer
assert n_flat == 3136, f"Expected 64 × 7 × 7 = 3136, got {n_flat}"
assert classifier(features(torch.zeros(2, 3, 64, 64)).flatten(1)).shape == (2, 10)
print("✓ Correct")
```

### 4. Freeze a backbone and add a new head

Create `resnet = models.resnet18(weights=None)` (in a real project you'd load pretrained weights), freeze all its parameters, and replace its final layer with a new `nn.Linear` for 5 classes. Store the number of trainable parameters in `n_trainable`.

<details>
<summary>Solution</summary>

```python
resnet = models.resnet18(weights=None)        # in practice: weights=models.ResNet18_Weights.DEFAULT
for p in resnet.parameters():
    p.requires_grad = False
resnet.fc = nn.Linear(resnet.fc.in_features, 5)
n_trainable = sum(p.numel() for p in resnet.parameters() if p.requires_grad)
n_trainable
```

**How it works**

- Setting `requires_grad = False` freezes the backbone, so only the new head learns. With a small dataset this trains fast and overfits less.
- The new `nn.Linear` is created after freezing, so its parameters are trainable by default: 512 × 5 weights + 5 biases = 2,565.
- Pass only the trainable parameters to the optimiser, `filter(lambda p: p.requires_grad, resnet.parameters())`. Later you can unfreeze the last block and fine-tune with a small learning rate.

</details>

```python
# Check your answer
assert resnet.fc.out_features == 5 and n_trainable == 2565, f"Only the new head should train: 2,565 parameters, got {n_trainable}"
assert not resnet.layer4[0].conv1.weight.requires_grad, "The backbone should be frozen"
print("✓ Correct")
```

### 5. Top-1 and top-3 accuracy

From `logits` and `true_labels`, compute `top1` (share of images whose highest score is the true class) and `top3` (share whose true class is among the three highest scores).

<details>
<summary>Solution</summary>

```python
top3_idx = logits.topk(3, dim=1).indices                 # shape (200, 3)
top1 = (top3_idx[:, 0] == true_labels).float().mean().item()
top3 = (top3_idx == true_labels[:, None]).any(dim=1).float().mean().item()
round(top1, 3), round(top3, 3)
```

**How it works**

- `topk(3, dim=1)` returns the three highest scores per row and their class indices, best first.
- `true_labels[:, None]` has shape `(200, 1)`, so comparing it with `(200, 3)` broadcasts and checks each of the three guesses. `.any(dim=1)` asks "was any of them right?".
- Top-k accuracy is common in image classification with many similar classes. In a product, top-3 is useful when users pick from a short list of suggestions.

</details>

```python
# Check your answer
assert np.isclose(top1, (logits.argmax(1) == true_labels).float().mean().item())
assert top3 >= top1 and 0.55 < top1 < 0.75
print("✓ Correct")
```
