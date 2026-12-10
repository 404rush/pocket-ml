# Deep Learning with Keras Cheat Sheet

> Build and train neural networks with Keras 3 (the default inside TensorFlow 2.16+). See the PyTorch sheet for the other big framework.

---

## Setup

```python
import numpy as np
import keras
from keras import layers, callbacks, optimizers, losses, metrics, regularizers

keras.utils.set_random_seed(42)          # seeds Python, NumPy and the backend
print(keras.__version__, keras.backend.backend())   # e.g. 3.x tensorflow

# Toy data so every block below runs. Swap in your own arrays.
rng = np.random.default_rng(42)
X_train = rng.normal(size=(2000, 20)).astype("float32")
y_train = (X_train[:, :5].sum(axis=1) > 0).astype("int32")
X_val = rng.normal(size=(400, 20)).astype("float32")
y_val = (X_val[:, :5].sum(axis=1) > 0).astype("int32")
X_test, y_test = X_val, y_val
num_classes = 2
```

**How it works**

- `import keras` uses Keras 3 directly. It runs on TensorFlow, JAX or PyTorch behind the scenes; `keras.backend.backend()` shows which.
- `keras.utils.set_random_seed(42)` seeds Python, NumPy and the backend at once, so training is repeatable.
- The toy data has 20 features, and the label is 1 when the first five features sum to more than 0. Validation and test sets are generated the same way.
- `astype("float32")` matters: neural networks train in 32-bit floats, and NumPy's default 64-bit would be converted (or rejected) later.

Keras 3 runs on TensorFlow, JAX or PyTorch. Set `KERAS_BACKEND=jax` (or `torch`) before importing to switch.

---

## Sequential API

```python
model = keras.Sequential([
    keras.Input(shape=(20,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dense(num_classes, activation="softmax"),
], name="mlp")
model.summary()
```

**How it works**

- `keras.Sequential` stacks layers in order, the simplest way to build a network.
- `keras.Input(shape=(20,))` declares that each example has 20 features (the batch size is left out).
- `Dense(64, activation="relu")` is a fully connected layer of 64 units with the ReLU activation. `Dropout(0.3)` randomly switches off 30% of units during training to reduce overfitting.
- The last layer has one unit per class with `softmax`, giving class probabilities. `summary()` prints every layer's output shape and parameter count.

## Functional API

For multiple inputs or outputs, skip connections and shared layers.

```python
inputs = keras.Input(shape=(20,))
x = layers.Dense(64, activation="relu")(inputs)
x = layers.BatchNormalization()(x)
skip = x
x = layers.Dense(64, activation="relu")(x)
x = layers.Add()([x, skip])                     # residual connection
outputs = layers.Dense(num_classes, activation="softmax")(x)
functional = keras.Model(inputs, outputs, name="functional_mlp")

# Two inputs, two outputs
num_in = keras.Input(shape=(20,), name="numbers")
txt_in = keras.Input(shape=(50,), dtype="int32", name="tokens")
t = layers.GlobalAveragePooling1D()(layers.Embedding(1000, 16)(txt_in))
h = layers.Concatenate()([num_in, t])
h = layers.Dense(32, activation="relu")(h)
multi = keras.Model([num_in, txt_in],
                    [layers.Dense(1, activation="sigmoid", name="churn")(h),
                     layers.Dense(1, name="spend")(h)])
multi.compile(optimizer="adam", loss={"churn": "binary_crossentropy", "spend": "mse"},
              loss_weights={"churn": 1.0, "spend": 0.1})
```

**How it works**

- The **functional API** treats layers as functions: `x = layer(x)`. It can express anything Sequential can't, such as branches and shortcuts.
- `skip = x` saves an intermediate result, and `layers.Add()([x, skip])` adds it back later: a **residual connection**, which helps deep networks train.
- The second model takes two inputs (numbers and token IDs), turns the tokens into an averaged embedding, joins both with `Concatenate`, and has two outputs: a churn probability and a spend estimate.
- `compile` gives each named output its own loss, and `loss_weights` balances how much each one matters.

## Subclassing

```python
class MLP(keras.Model):
    def __init__(self, hidden=64, n_out=2):
        super().__init__()
        self.d1 = layers.Dense(hidden, activation="relu")
        self.drop = layers.Dropout(0.3)
        self.out = layers.Dense(n_out, activation="softmax")

    def call(self, x, training=False):
        return self.out(self.drop(self.d1(x), training=training))

sub = MLP()
```

**How it works**

- **Subclassing** defines a model as a Python class. Layers are created in `__init__` and connected in `call`, which runs on every forward pass.
- The `training` argument lets layers like `Dropout` behave differently during training and prediction.
- This style gives full control (loops, conditions inside `call`) and feels like PyTorch, at the cost of less automatic checking.

---

## Compile: Loss, Output & Metrics

```python
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

**How it works**

- `compile` chooses how the model learns: the **optimizer** (Adam with learning rate 0.001), the **loss** to minimise and the **metrics** to report.
- `sparse_categorical_crossentropy` expects integer labels (0, 1, ...) with a softmax output. The table maps every task to its matching output layer, loss and label format; getting these to match is the most common source of errors.

| Task | Last layer | Loss | Labels look like |
|------|-----------|------|------------------|
| Binary | `Dense(1, "sigmoid")` | `binary_crossentropy` | `0` / `1` |
| Multiclass | `Dense(k, "softmax")` | `sparse_categorical_crossentropy` | integers `0..k-1` |
| Multiclass | `Dense(k, "softmax")` | `categorical_crossentropy` | one-hot vectors |
| Multi-label | `Dense(k, "sigmoid")` | `binary_crossentropy` | multi-hot vectors |
| Regression | `Dense(1)` (no activation) | `mse`, `mae` or `huber` | floats |

Useful metrics: `"accuracy"`, `metrics.AUC(name="auc")`, `metrics.AUC(curve="PR", name="pr_auc")`, `metrics.Precision()`, `metrics.Recall()`, `metrics.RootMeanSquaredError()`.

---

## Train

```python
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),      # or validation_split=0.2
    epochs=30,
    batch_size=64,
    callbacks=[
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        callbacks.ModelCheckpoint("best.keras", monitor="val_loss", save_best_only=True),
        callbacks.CSVLogger("training_log.csv"),
    ],
    class_weight={0: 1.0, 1: 1.0},       # raise the weight of a rare class
    verbose=0,
)
```

**How it works**

- `fit` trains the model: `epochs=30` passes over the data in batches of 64 rows, checking `validation_data` after each epoch.
- **Callbacks** run at the end of each epoch. `EarlyStopping` stops when validation loss hasn't improved for 5 epochs and restores the best weights; `ReduceLROnPlateau` halves the learning rate when progress stalls; `ModelCheckpoint` saves the best model to disk; `CSVLogger` records the history.
- `class_weight` makes errors on a class count more, useful for imbalance.
- `history` keeps the loss and metrics per epoch for plotting.

<!-- norun -->
```python
callbacks.TensorBoard(log_dir="logs")    # then run: tensorboard --logdir logs
```

**How it works**

- The TensorBoard callback writes training logs to the `logs` folder. Running `tensorboard --logdir logs` in a terminal opens a browser dashboard with live loss curves, histograms of weights and the model graph.

---

## Plot the Learning Curves

```python
import matplotlib.pyplot as plt
import pandas as pd

h = pd.DataFrame(history.history)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
h[["loss", "val_loss"]].plot(ax=axes[0], title="Loss")
h[["accuracy", "val_accuracy"]].plot(ax=axes[1], title="Accuracy")
fig.tight_layout()
```

**How it works**

- `history.history` is a dictionary of lists (loss, accuracy, and their validation versions per epoch). Turning it into a DataFrame makes plotting one line.
- Plot loss and accuracy side by side. Training and validation curves that move together mean healthy training; a widening gap means overfitting.

Validation loss rising while training loss keeps falling means overfitting.

---

## Evaluate & Predict

```python
loss, acc = model.evaluate(X_test, y_test, verbose=0)
probs = model.predict(X_test, verbose=0)          # shape (n, num_classes)
pred_multiclass = probs.argmax(axis=1)

# A Dense(1, "sigmoid") model returns shape (n, 1) instead:
# pred_binary = (model.predict(X_test).ravel() > 0.5).astype(int)
```

**How it works**

- `evaluate` returns the loss and metrics on data the model hasn't trained on.
- `predict` returns probabilities, one row per example and one column per class. `argmax(axis=1)` picks the most likely class.
- A model ending in `Dense(1, "sigmoid")` returns one probability per row instead, so you threshold it at 0.5, as the comment shows.

---

## Preprocessing Layers

Put preprocessing inside the model so it ships with it.

```python
norm = layers.Normalization()
norm.adapt(X_train)                               # learns mean and variance from TRAIN

with_norm = keras.Sequential([keras.Input(shape=(20,)), norm,
                              layers.Dense(32, activation="relu"), layers.Dense(1, activation="sigmoid")])

city_lookup = layers.StringLookup(output_mode="one_hot")
city_lookup.adapt(np.array(["Delhi", "Pune", "Mumbai", "Delhi"]))
city_lookup(np.array(["Pune", "Goa"]))            # unknown -> OOV slot

vectorize = layers.TextVectorization(max_tokens=5000, output_sequence_length=50)
vectorize.adapt(np.array(["great movie", "terrible plot", "great acting"]))
vectorize(np.array(["great plot"]))
```

**How it works**

- **Preprocessing layers** put data preparation inside the model, so the saved model accepts raw inputs and nothing can be forgotten at prediction time.
- `Normalization.adapt(X_train)` learns each feature's mean and variance from training data, then standardises every input.
- `StringLookup` maps text categories to one-hot vectors and sends unknown values like "Goa" to an extra out-of-vocabulary slot.
- `TextVectorization` builds a vocabulary from text and turns each sentence into a fixed-length sequence of word IDs.

---

## CNNs (Images)

```python
X_img = rng.random((256, 32, 32, 3)).astype("float32")
y_img = rng.integers(0, 10, 256)

augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])                                                 # only active during training

cnn = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),                # height, width, channels
    augment,
    # layers.Rescaling(1.0 / 255),               # add when pixels are 0-255 integers
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.GlobalAveragePooling2D(),               # fewer parameters than Flatten
    layers.Dropout(0.4),
    layers.Dense(10, activation="softmax"),
])
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cnn.fit(X_img, y_img, epochs=1, batch_size=64, verbose=0)
```

**How it works**

- Images are 4D: (batch, height, width, channels). The random images and labels let the code run without downloading a dataset.
- The `augment` block randomly flips, rotates, zooms and changes contrast on each training batch, and switches off automatically at prediction time.
- `Conv2D` layers learn image filters, `BatchNormalization` stabilises training and `MaxPooling2D` halves the image size. Channels grow (32, 64, 128) as the image shrinks.
- `GlobalAveragePooling2D` averages each feature map to one number, using far fewer parameters than `Flatten`. The final `Dense` layer outputs 10 class probabilities.
- Uncomment the `Rescaling` line when your images are 0 to 255 integers.

Loading images from folders (one sub-folder per class):

<!-- norun -->
```python
train_ds = keras.utils.image_dataset_from_directory(
    "data/train", image_size=(224, 224), batch_size=32, validation_split=0.2,
    subset="training", seed=42)
val_ds = keras.utils.image_dataset_from_directory(
    "data/train", image_size=(224, 224), batch_size=32, validation_split=0.2,
    subset="validation", seed=42)
```

**How it works**

- `image_dataset_from_directory` reads images from folders, one per class, resizes them and batches them.
- The same `validation_split` and `seed` with different `subset` values split one folder into training and validation sets without overlap.

---

## Transfer Learning

Downloads ImageNet weights on first use.

<!-- norun -->
```python
base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                         input_shape=(224, 224, 3))
base.trainable = False                                   # 1. freeze

inputs = keras.Input(shape=(224, 224, 3))                # EfficientNet expects 0-255 pixels
x = base(inputs, training=False)                         # keep BatchNorm in inference mode
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
tl_model = keras.Model(inputs, outputs)

tl_model.compile(optimizer=optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
tl_model.fit(train_ds, validation_data=val_ds, epochs=5)  # 2. train the new head

base.trainable = True                                     # 3. fine-tune the top of the base
for layer in base.layers[:-20]:
    layer.trainable = False
tl_model.compile(optimizer=optimizers.Adam(1e-5),         # recompile with a much lower LR
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
tl_model.fit(train_ds, validation_data=val_ds, epochs=5)
```

**How it works**

- **Transfer learning** reuses EfficientNet's ImageNet knowledge. `include_top=False` drops its original 1000-class head.
- Step 1 freezes the base (`trainable = False`) and trains only the new head. Calling `base(inputs, training=False)` keeps batch norm statistics fixed, which matters when fine-tuning.
- Step 3 unfreezes the last 20 layers and recompiles with a 100x smaller learning rate, so the pretrained weights only adjust gently.
- EfficientNet expects pixels from 0 to 255; other model families need their own `preprocess_input`.

Each family has its own input preprocessing, e.g. `keras.applications.resnet50.preprocess_input`. Check the docs for the model you load.

---

## Sequences: RNN, 1D CNN, Transformer

```python
timesteps, features = 30, 4
X_seq = rng.normal(size=(512, timesteps, features)).astype("float32")
y_seq = (X_seq[:, -5:, 0].mean(axis=1) > 0).astype("int32")

lstm = keras.Sequential([
    keras.Input(shape=(timesteps, features)),
    layers.LSTM(64, return_sequences=True),    # pass the whole sequence to the next RNN
    layers.LSTM(32),                           # last one returns only the final state
    layers.Dense(1, activation="sigmoid"),
])
layers.GRU(64)                                 # lighter than LSTM, often as good
layers.Bidirectional(layers.LSTM(32))          # reads both directions (not for forecasting)

conv1d = keras.Sequential([
    keras.Input(shape=(timesteps, features)),
    layers.Conv1D(32, kernel_size=5, activation="relu"),
    layers.GlobalMaxPooling1D(),
    layers.Dense(1, activation="sigmoid"),
])

# A minimal transformer encoder block
def transformer_block(x, heads=4, key_dim=16, ff=64, rate=0.1):
    attn = layers.MultiHeadAttention(num_heads=heads, key_dim=key_dim)(x, x)
    x = layers.LayerNormalization()(x + layers.Dropout(rate)(attn))
    f = layers.Dense(ff, activation="relu")(x)
    f = layers.Dense(x.shape[-1])(f)
    return layers.LayerNormalization()(x + layers.Dropout(rate)(f))

seq_in = keras.Input(shape=(timesteps, features))
h = layers.Dense(32)(seq_in)
h = transformer_block(h)
h = layers.GlobalAveragePooling1D()(h)
tfm = keras.Model(seq_in, layers.Dense(1, activation="sigmoid")(h))
tfm.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
tfm.fit(X_seq, y_seq, epochs=1, batch_size=64, verbose=0)
```

**How it works**

- Sequence data has shape (batch, timesteps, features): 30 time steps of 4 values each.
- `LSTM(64, return_sequences=True)` outputs a vector for every time step so another recurrent layer can follow; the last `LSTM` returns only the final state. `GRU` is a lighter alternative and `Bidirectional` reads the sequence both ways.
- A `Conv1D` slides filters along time, often as accurate as an LSTM and much faster.
- `transformer_block` is a minimal transformer encoder: multi-head self-attention lets every time step look at every other, then a small feed-forward network, each wrapped with a residual connection, dropout and layer normalisation.

For text, start with a pretrained model from Hugging Face (see the NLP sheet) before training a transformer yourself.

---

## Regularization

```python
layers.Dropout(0.3)                                       # drop 30% of activations in training
layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))   # weight decay
layers.BatchNormalization()
layers.LayerNormalization()                               # standard in RNNs and transformers
optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4)   # decoupled weight decay
callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
```

**How it works**

- These are the main tools against overfitting: `Dropout` switches off units randomly, `kernel_regularizer=regularizers.l2(...)` penalises large weights, and normalisation layers keep activations in a stable range.
- `AdamW` applies weight decay correctly, separately from the gradient update.
- Early stopping, data augmentation, a smaller network and more data complete the toolkit.

Plus: data augmentation, a smaller network, and more data.

---

## Learning-Rate Schedules

```python
steps_per_epoch = len(X_train) // 64
schedule = optimizers.schedules.CosineDecay(initial_learning_rate=1e-3,
                                            decay_steps=30 * steps_per_epoch)
optimizers.Adam(learning_rate=schedule)
optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)          # gradient clipping (helps RNNs)
```

**How it works**

- A **learning-rate schedule** changes the learning rate as training progresses. `CosineDecay` starts at 0.001 and smoothly lowers it towards zero over `decay_steps` (here 30 epochs' worth of batches).
- Passing a schedule instead of a number as `learning_rate` applies it automatically.
- `clipnorm=1.0` scales down any gradient larger than 1, which prevents sudden jumps, especially in RNNs.

---

## Custom Training Loop (TensorFlow backend)

```python
import tensorflow as tf

loop_model = keras.Sequential([keras.Input(shape=(20,)), layers.Dense(32, activation="relu"),
                               layers.Dense(2)])
optimizer = optimizers.Adam(1e-3)
loss_fn = losses.SparseCategoricalCrossentropy(from_logits=True)
acc = metrics.SparseCategoricalAccuracy()
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(2000).batch(64)

@tf.function
def train_step(xb, yb):
    with tf.GradientTape() as tape:
        logits = loop_model(xb, training=True)
        loss = loss_fn(yb, logits)
    grads = tape.gradient(loss, loop_model.trainable_variables)
    optimizer.apply_gradients(zip(grads, loop_model.trainable_variables))
    acc.update_state(yb, logits)
    return loss

for epoch in range(3):
    for xb, yb in train_ds:
        loss = train_step(xb, yb)
    print(f"epoch {epoch + 1}: loss={float(loss):.4f} acc={float(acc.result()):.4f}")
    acc.reset_state()                       # Keras 3 name (reset_states was removed)
```

**How it works**

- A custom loop gives full control over each training step, needed for unusual losses or training setups.
- `tf.GradientTape` records the forward pass so `tape.gradient` can compute gradients of the loss for every trainable weight; `apply_gradients` updates them.
- `from_logits=True` tells the loss that the model outputs raw scores without softmax, which is more numerically stable.
- `@tf.function` compiles the step into a fast graph. The metric collects accuracy across batches and `reset_state()` clears it each epoch.

---

## Custom Callback

```python
class PrintEvery(callbacks.Callback):
    def __init__(self, n=5):
        super().__init__()
        self.n = n
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.n == 0:
            print(f"epoch {epoch + 1}: val_loss={logs['val_loss']:.4f}")

model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=5, verbose=0,
          callbacks=[PrintEvery(5)])
```

**How it works**

- Subclassing `callbacks.Callback` lets you run your own code at points like `on_epoch_end`. `logs` holds that epoch's metrics.
- This one prints every 5 epochs; real uses include custom logging, sending alerts or stopping on a business rule.

---

## tf.data Input Pipelines

```python
AUTOTUNE = tf.data.AUTOTUNE
train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
            .shuffle(10_000, seed=42)
            .batch(64)
            .prefetch(AUTOTUNE))
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(64).prefetch(AUTOTUNE)
model.fit(train_ds, validation_data=val_ds, epochs=2, verbose=0)
```

**How it works**

- `tf.data.Dataset` builds an input pipeline: `from_tensor_slices` wraps the arrays, `shuffle` randomises order each epoch, `batch` groups rows and `prefetch` prepares the next batch while the current one trains.
- `AUTOTUNE` lets TensorFlow choose buffer sizes. This matters most for large datasets or images loaded from disk.

Use `.cache()` after loading when the data fits in memory, and `.map(fn, num_parallel_calls=AUTOTUNE)` for per-example preprocessing.

---

## Save & Load

```python
model.save("model.keras")                         # architecture + weights + optimizer
restored = keras.models.load_model("model.keras")

model.save_weights("model.weights.h5")            # Keras 3 requires the .weights.h5 suffix
model.load_weights("model.weights.h5")

model.export("exported_model")                     # TF SavedModel for serving (TF backend)
```

**How it works**

- `model.save("model.keras")` stores architecture, weights and optimizer state in one file; `load_model` restores it, ready to predict or continue training.
- `save_weights` stores only the weights, and Keras 3 requires the `.weights.h5` ending.
- `export` writes a TensorFlow SavedModel for serving systems such as TensorFlow Serving.

Custom layers or models need `@keras.saving.register_keras_serializable()` and a `get_config` method to load back.

---

## GPU & Speed

```python
tf.config.list_physical_devices("GPU")            # empty list = CPU only
keras.mixed_precision.set_global_policy("mixed_float16")   # faster on modern GPUs
keras.mixed_precision.set_global_policy("float32")         # back to default
```

**How it works**

- `list_physical_devices("GPU")` returns an empty list when training runs on the CPU.
- **Mixed precision** computes in 16-bit floats where it's safe, roughly doubling speed on modern GPUs while keeping weights in 32-bit. Set the policy back to `float32` for CPU-only work.

---

## Starting Hyperparameters

| Hyperparameter | Start with |
|----------------|-----------|
| Optimizer | Adam / AdamW, learning rate `1e-3` |
| Fine-tuning learning rate | `1e-5` to `1e-4` |
| Batch size | 32 to 256 (largest that fits in memory) |
| Hidden layers (tabular) | 2 to 3 layers of 64 to 256 units |
| Dropout | 0.1 to 0.5 |
| L2 weight decay | `1e-5` to `1e-3` |
| Early stopping patience | 5 to 10 epochs |

---

## Common Mistakes

- Wrong loss for the label format: one-hot labels with `sparse_categorical_crossentropy` (or the reverse).
- `softmax` output with `from_logits=True`, or raw logits with `from_logits=False`.
- Not scaling inputs. Use a `Normalization` layer adapted on training data.
- Fine-tuning a pretrained model with a high learning rate, which wipes out what it learned.
- Calling the frozen base with `training=True`, so BatchNorm statistics change.
- Keras 2 habits in Keras 3: `save("dir/")`, `save_weights("x.h5")` and `reset_states()` no longer work.

---

## Exercises

Try each one yourself before opening the solution. When you have an answer, run the check block under the exercise: it prints ✓ if your answer is right. Run this block first. It creates small datasets for the exercises.

```python
import numpy as np
import keras
from keras import layers

keras.utils.set_random_seed(8)
ex_rng = np.random.default_rng(8)
kx = ex_rng.normal(size=(1500, 10)).astype("float32")
k_bin = (kx[:, 0] + kx[:, 1] * kx[:, 2] > 0).astype("int32")            # binary target
k_multi = np.digitize(kx[:, 0] + kx[:, 3], [-1, 0, 1]).astype("int32")  # 4 classes: 0, 1, 2, 3
k_cat = ex_rng.integers(0, 20, size=(1500, 1)).astype("int32")          # a category id, e.g. a store
```

**How it works**

- `kx` has ten numeric features. `k_bin` is a binary target with an interaction (`x1 * x2`) that a linear model can't capture, and `k_multi` is a four-class target.
- `k_cat` is a category id from 0 to 19, for the embedding exercise.

### 1. A binary classifier

Build `bin_model`: a `keras.Sequential` model with an input of 10 features, two hidden layers of 32 ReLU units, and the right output layer for a yes/no target. Compile it with Adam, the right loss and an accuracy metric, and train it for 20 epochs with 20% validation. Store the history as `bin_hist`.

<details>
<summary>Solution</summary>

```python
bin_model = keras.Sequential([
    keras.Input(shape=(10,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
bin_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
bin_hist = bin_model.fit(kx, k_bin, epochs=20, batch_size=32, validation_split=0.2, verbose=0)
round(bin_hist.history["val_accuracy"][-1], 3)
```

**How it works**

- One output unit with a sigmoid gives a probability between 0 and 1, and `binary_crossentropy` is the matching loss.
- `validation_split=0.2` holds back the last 20% of rows (it doesn't shuffle first), so shuffle the data yourself if it's sorted.
- `history.history` holds the loss and metrics per epoch, which you plot to see whether the model is still improving or starting to overfit.

</details>

```python
# Check your answer
assert bin_model.output_shape == (None, 1) and bin_model.layers[-1].activation.__name__ == "sigmoid"
assert "binary_crossentropy" in str(bin_model.loss)
assert bin_hist.history["val_accuracy"][-1] > 0.8, "The model should reach above 80% validation accuracy"
print("✓ Correct")
```

### 2. A four-class classifier

Build and compile `multi_model` for `k_multi`, whose labels are the integers 0 to 3 (not one-hot). Train for 20 epochs with 20% validation and store the history as `multi_hist`.

<details>
<summary>Solution</summary>

```python
multi_model = keras.Sequential([
    keras.Input(shape=(10,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(4, activation="softmax"),
])
multi_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
multi_hist = multi_model.fit(kx, k_multi, epochs=20, validation_split=0.2, verbose=0)
round(multi_hist.history["val_accuracy"][-1], 3)
```

**How it works**

- Four output units with softmax give four probabilities that add up to 1.
- `sparse_categorical_crossentropy` takes integer labels directly. Use `categorical_crossentropy` only if your labels are one-hot vectors.
- Mixing these up is one of the most common Keras errors: the shapes don't match, or the model trains but learns nothing.

</details>

```python
# Check your answer
assert multi_model.output_shape == (None, 4)
assert "sparse_categorical_crossentropy" in str(multi_model.loss)
assert multi_hist.history["val_accuracy"][-1] > 0.75
print("✓ Correct")
```

### 3. Stop at the right time

Train a fresh copy of the binary model for up to 200 epochs with an `EarlyStopping` callback that watches `val_loss`, waits 10 epochs and restores the best weights. Store the history as `es_hist` and the number of epochs it ran as `epochs_run`.

<details>
<summary>Solution</summary>

```python
es_model = keras.models.clone_model(bin_model)
es_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
stopper = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
es_hist = es_model.fit(kx, k_bin, epochs=200, validation_split=0.2, callbacks=[stopper], verbose=0)
epochs_run = len(es_hist.history["loss"])
epochs_run, int(np.argmin(es_hist.history["val_loss"])) + 1
```

**How it works**

- `clone_model` copies the architecture with fresh, untrained weights, so the comparison starts from scratch.
- Early stopping ends training once validation loss hasn't improved for `patience` epochs, so you can set a generous `epochs` limit.
- `restore_best_weights=True` rolls back to the best epoch. Without it you keep the weights from the last, slightly overfit, epoch.

</details>

```python
# Check your answer
assert epochs_run < 200, "Early stopping should end training before 200 epochs"
best_epoch = int(np.argmin(es_hist.history["val_loss"])) + 1
assert epochs_run == best_epoch + 10 or epochs_run == 200, "It should stop 10 epochs after the best one"
print("✓ Correct")
```

### 4. Two inputs with the functional API

Build `combo`, a model with two inputs: the 10 numeric features, and `k_cat` passed through an `Embedding(20, 4)` layer. Flatten the embedding, concatenate it with the numeric input, add a 32-unit ReLU layer and a sigmoid output. Compile it for the binary target and train for 10 epochs.

<details>
<summary>Solution</summary>

```python
num_in = keras.Input(shape=(10,), name="numeric")
cat_in = keras.Input(shape=(1,), dtype="int32", name="store")
emb = layers.Flatten()(layers.Embedding(input_dim=20, output_dim=4)(cat_in))
h = layers.Concatenate()([num_in, emb])
h = layers.Dense(32, activation="relu")(h)
out = layers.Dense(1, activation="sigmoid")(h)

combo = keras.Model(inputs=[num_in, cat_in], outputs=out)
combo.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
combo.fit({"numeric": kx, "store": k_cat}, k_bin, epochs=10, verbose=0)
combo.summary(line_length=90)
```

**How it works**

- In the functional API you call layers on tensors and connect them yourself, which is how you build models with several inputs or outputs.
- An `Embedding` learns a small vector for each category id. Similar stores end up with similar vectors, which scales far better than one-hot encoding thousands of ids.
- Naming the inputs lets you pass a dictionary to `fit` and `predict`, so you can't feed the arrays in the wrong order.

</details>

```python
# Check your answer
assert len(combo.inputs) == 2 and combo.output_shape == (None, 1)
assert any(isinstance(l, layers.Embedding) for l in combo.layers)
p = combo.predict({"numeric": kx[:5], "store": k_cat[:5]}, verbose=0)
assert p.shape == (5, 1) and ((p >= 0) & (p <= 1)).all()
print("✓ Correct")
```

### 5. Save and reload

Save `es_model` to a `.keras` file in a temporary folder, load it into `reloaded`, and confirm both give the same predictions on the first 10 rows.

<details>
<summary>Solution</summary>

```python
import tempfile
from pathlib import Path

keras_path = Path(tempfile.mkdtemp()) / "early_stopped.keras"
es_model.save(keras_path)
reloaded = keras.models.load_model(keras_path)
np.abs(es_model.predict(kx[:10], verbose=0) - reloaded.predict(kx[:10], verbose=0)).max()
```

**How it works**

- The `.keras` format stores the architecture, the weights and the optimizer state in one file. Keras 3 needs the `.keras` extension for this.
- Loading needs no code that rebuilds the model, unless you used custom layers, which have to be registered first.
- Comparing predictions before and after loading is a cheap test worth adding to any deployment script.

</details>

```python
# Check your answer
assert np.allclose(es_model.predict(kx[:10], verbose=0), reloaded.predict(kx[:10], verbose=0), atol=1e-6)
print("✓ Correct")
```
