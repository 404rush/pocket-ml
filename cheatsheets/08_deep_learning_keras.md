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

---

## Compile: Loss, Output & Metrics

```python
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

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

<!-- norun -->
```python
callbacks.TensorBoard(log_dir="logs")    # then run: tensorboard --logdir logs
```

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

Custom layers or models need `@keras.saving.register_keras_serializable()` and a `get_config` method to load back.

---

## GPU & Speed

```python
tf.config.list_physical_devices("GPU")            # empty list = CPU only
keras.mixed_precision.set_global_policy("mixed_float16")   # faster on modern GPUs
keras.mixed_precision.set_global_policy("float32")         # back to default
```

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
