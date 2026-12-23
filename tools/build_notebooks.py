"""Builds the five project notebooks from the cell lists below.

Usage: python tools/build_notebooks.py
Each notebook ends by printing one RESULTS_JSON line, which is what the
numbers in the READMEs and the figures are made from.
"""

import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# 1. Breast cancer
# ---------------------------------------------------------------------------

P1 = [
    ("md", """# 1. Breast cancer prediction

569 tumour samples from the Breast Cancer Wisconsin (Diagnostic) dataset, each with 30 measurements of the cell nuclei. The job is to tell malignant from benign.

No GPU needed. The data ships with scikit-learn."""),
    ("code", """import json

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)   # 0 = malignant, 1 = benign
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)"""),
    ("md", """## Logistic regression

`max_iter=5000` gives the solver enough room to finish on unscaled features."""),
    ("code", """logreg = LogisticRegression(max_iter=5000)
logreg.fit(X_train, y_train)
pred_lr = logreg.predict(X_test)

print("accuracy:", round(logreg.score(X_test, y_test), 4))
print(classification_report(y_test, pred_lr, target_names=["malignant", "benign"]))"""),
    ("md", """## Random forest"""),
    ("code", """forest = RandomForestClassifier(random_state=42)
forest.fit(X_train, y_train)
pred_rf = forest.predict(X_test)

print("accuracy:", round(forest.score(X_test, y_test), 4))
print(classification_report(y_test, pred_rf, target_names=["malignant", "benign"]))"""),
    ("md", """## Where each model goes wrong

The number that matters most is the top right box: malignant tumours the model called benign."""),
    ("code", """fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, name, pred in [(axes[0], "Logistic regression", pred_lr), (axes[1], "Random forest", pred_rf)]:
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["malignant", "benign"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=150)
plt.show()"""),
    ("code", """results = {
    "n_train": len(y_train), "n_test": len(y_test),
    "logreg": {"accuracy": logreg.score(X_test, y_test),
               "recall_malignant": recall_score(y_test, pred_lr, pos_label=0),
               "confusion": confusion_matrix(y_test, pred_lr).tolist()},
    "forest": {"accuracy": forest.score(X_test, y_test),
               "recall_malignant": recall_score(y_test, pred_rf, pos_label=0),
               "confusion": confusion_matrix(y_test, pred_rf).tolist()},
}
print("RESULTS_JSON " + json.dumps(results))"""),
]

# ---------------------------------------------------------------------------
# 2. Heart disease
# ---------------------------------------------------------------------------

P2 = [
    ("md", """# 2. Heart disease prediction

303 patients from the Cleveland heart disease data, 13 details each (age, cholesterol, chest pain type and so on). The job is to say whether the patient has heart disease, and to read which details the model leans on.

No GPU needed. The data comes from the UCI repository through `ucimlrepo`."""),
    ("code", """!pip install -q ucimlrepo"""),
    ("code", """import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

heart = fetch_ucirepo(id=45)
df = heart.data.features.join(heart.data.targets)
print("patients:", len(df))
df = df.dropna()   # a few rows are missing ca or thal
print("after dropping incomplete rows:", len(df))"""),
    ("md", """## Numbers and categories together

`cp`, `restecg`, `slope` and `thal` are codes, not amounts, so they get one-hot encoded. The target `num` runs 0 to 4. Anything above 0 means disease."""),
    ("code", """X = pd.get_dummies(df.drop(columns="num"), columns=["cp", "restecg", "slope", "thal"])
y = (df["num"] > 0).astype(int)   # 0 = no disease, 1 = disease
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("accuracy:", round(model.score(X_test, y_test), 4))
print(classification_report(y_test, pred, target_names=["no disease", "disease"]))"""),
    ("md", """## What the model relies on"""),
    ("code", """importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
top5 = importances.head(5)
print(top5)

fig, ax = plt.subplots(figsize=(7, 3.5))
top5[::-1].plot.barh(ax=ax, color="#c8451d")
ax.set_xlabel("importance")
ax.set_title("Top 5 details the random forest relies on")
fig.tight_layout()
fig.savefig("feature_importance.png", dpi=150)
plt.show()"""),
    ("code", """results = {
    "n_patients": int(len(heart.data.features)), "n_used": int(len(df)),
    "n_train": int(len(y_train)), "n_test": int(len(y_test)),
    "accuracy": float(model.score(X_test, y_test)),
    "recall_disease": float(recall_score(y_test, pred)),
    "confusion": confusion_matrix(y_test, pred).tolist(),
    "importances": {k: round(float(v), 4) for k, v in importances.head(10).items()},
}
print("RESULTS_JSON " + json.dumps(results))"""),
]

# ---------------------------------------------------------------------------
# 3. Pneumonia from chest X-rays
# ---------------------------------------------------------------------------

P3 = [
    ("md", """# 3. Pneumonia from chest X-rays

About 5,860 chest X-rays sorted into NORMAL and PNEUMONIA folders. A MobileNetV2 that already knows ImageNet is frozen and gets one new output on top (transfer learning).

Turn on the GPU first: Runtime > Change runtime type > T4 GPU."""),
    ("code", """!pip install -q kagglehub"""),
    ("code", """import json, os

import kagglehub
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_auc_score

path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")

# the archive nests a second copy of itself, so take the shallowest folder that has train/NORMAL
roots = [r for r, d, f in os.walk(path) if os.path.isdir(os.path.join(r, "train", "NORMAL")) and "__MACOSX" not in r]
data = min(roots, key=len) + "/"
print(data, os.listdir(data))"""),
    ("md", """## Load the images

The official `val` folder has only 16 images, so the validation set is cut from `train` instead. Folder names become the labels: NORMAL is 0, PNEUMONIA is 1."""),
    ("code", """load = tf.keras.utils.image_dataset_from_directory
opts = dict(image_size=(224, 224), batch_size=32, label_mode="binary", seed=42)
train = load(data + "train", validation_split=0.2, subset="training", **opts)
val = load(data + "train", validation_split=0.2, subset="validation", **opts)
test = load(data + "test", shuffle=False, **opts)
n_train = len(train.file_paths)

train = train.cache().prefetch(tf.data.AUTOTUNE)
val = val.cache().prefetch(tf.data.AUTOTUNE)"""),
    ("md", """## Frozen MobileNetV2 with one new output"""),
    ("code", """base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
base.trainable = False   # keep what it already learned

model = tf.keras.Sequential([
    tf.keras.Input(shape=(224, 224, 3)),
    tf.keras.layers.Rescaling(1 / 127.5, offset=-1),
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy",
              metrics=["accuracy", tf.keras.metrics.Recall(name="recall")])
history = model.fit(train, validation_data=val, epochs=5)"""),
    ("md", """## Test set

Recall on PNEUMONIA is the share of sick patients the model catches. Recall on NORMAL is the share of healthy patients it leaves alone."""),
    ("code", """y_true = np.concatenate([y.numpy() for _, y in test]).ravel().astype(int)
prob = model.predict(test).ravel()
pred = (prob > 0.5).astype(int)

cm = confusion_matrix(y_true, pred)
print(cm)
results = {
    "n_train": n_train, "n_test": int(len(y_true)),
    "accuracy": float((pred == y_true).mean()),
    "recall_pneumonia": float(cm[1, 1] / cm[1].sum()),
    "recall_normal": float(cm[0, 0] / cm[0].sum()),
    "precision_pneumonia": float(cm[1, 1] / max(cm[:, 1].sum(), 1)),
    "auc": float(roc_auc_score(y_true, prob)),
    "confusion": cm.tolist(),
    "val_accuracy_by_epoch": [round(float(v), 4) for v in history.history["val_accuracy"]],
}
print("RESULTS_JSON " + json.dumps(results))"""),
    ("md", """## X-rays it got wrong

The few pneumonia cases it missed, and the healthy X-rays it was most sure were pneumonia."""),
    ("code", """import matplotlib.pyplot as plt

files = np.array(test.file_paths)   # same order as the predictions, because shuffle=False
missed = np.where((y_true == 1) & (pred == 0))[0]
false_alarms = np.where((y_true == 0) & (pred == 1))[0]
false_alarms = false_alarms[np.argsort(-prob[false_alarms])]   # most confident mistakes first

picks = [(i, "pneumonia, called normal") for i in missed[:4]]
picks += [(i, "normal, called pneumonia") for i in false_alarms[:8 - len(picks)]]

fig, axes = plt.subplots(2, 4, figsize=(16, 9))
for ax, (i, label) in zip(axes.ravel(), picks):
    img = tf.keras.utils.load_img(files[i], color_mode="grayscale", target_size=(320, 320))
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{label}\\nP(pneumonia) = {prob[i]:.2f}", fontsize=12)
    ax.axis("off")
for ax in axes.ravel()[len(picks):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig("wrong_xrays.png", dpi=120)
plt.show()"""),
]

# ---------------------------------------------------------------------------
# 4. Skin cancer (HAM10000)
# ---------------------------------------------------------------------------

P4 = [
    ("md", """# 4. Skin cancer classifier

10,015 skin lesion photos in 7 types from HAM10000. Two out of three are ordinary moles (`nv`), so a model that always says "mole" already scores about 67%. The point of this project is to deal with that.

Turn on the GPU first: Runtime > Change runtime type > T4 GPU."""),
    ("code", """!pip install -q kagglehub"""),
    ("code", """import glob, json, os

import kagglehub
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
meta = pd.read_csv(path + "/HAM10000_metadata.csv")
files = glob.glob(path + "/**/*.jpg", recursive=True)
meta["path"] = meta["image_id"].map({os.path.basename(f)[:-4]: f for f in files})
print(len(meta), "photos,", meta["path"].isna().sum(), "without a file")"""),
    ("md", """## Split by lesion

Many lesions were photographed more than once. Splitting by `lesion_id` keeps every photo of one lesion on the same side, so the test score is not inflated by near duplicates."""),
    ("code", """def split_by_lesion(frame, test_size, seed):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(frame, groups=frame["lesion_id"]))
    return frame.iloc[a], frame.iloc[b]

train_all, test = split_by_lesion(meta, 0.2, 42)
train, val = split_by_lesion(train_all, 0.15, 42)

classes = np.unique(meta["dx"])
print(train["dx"].value_counts())   # see how unbalanced it is
weights = compute_class_weight("balanced", classes=classes, y=train["dx"])
class_weight = dict(enumerate(weights))
print(dict(zip(classes.tolist(), weights.round(2).tolist())))"""),
    ("code", """index = {c: i for i, c in enumerate(classes)}

def make_ds(frame, shuffle):
    def read(file, label):
        img = tf.io.decode_jpeg(tf.io.read_file(file), channels=3)
        return tf.cast(tf.image.resize(img, (224, 224)), tf.uint8), label
    ds = tf.data.Dataset.from_tensor_slices((frame["path"].values, frame["dx"].map(index).values))
    ds = ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(2000, seed=42)
    return ds.batch(32).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = make_ds(train, True), make_ds(val, False), make_ds(test, False)"""),
    ("md", """## Stage 1: the project 3 model with 7 outputs and class weights

The class weights make a mistake on a rare type cost more than a mistake on a mole. Random flips and small rotations are added because a lesion has no "right way up", so the model sees each photo a little differently every epoch."""),
    ("code", """base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
base.trainable = False

augment = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                               tf.keras.layers.RandomRotation(0.1)])
inputs = tf.keras.Input(shape=(224, 224, 3))
x = augment(inputs)
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)   # keep batch norm in inference mode, also while fine tuning
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(len(classes), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history1 = model.fit(train_ds, validation_data=val_ds, epochs=8, class_weight=class_weight)"""),
    ("code", """y_true = test["dx"].map(index).values
mel, nv = index["mel"], index["nv"]

def evaluate(name):
    pred = model.predict(test_ds, verbose=0).argmax(axis=1)
    cm = confusion_matrix(y_true, pred, labels=range(len(classes)))
    recall = cm.diagonal() / cm.sum(axis=1)
    print(f"{name}: accuracy {(pred == y_true).mean():.3f} | balanced accuracy {balanced_accuracy_score(y_true, pred):.3f} | melanoma recall {recall[mel]:.3f}")
    return {"accuracy": float((pred == y_true).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
            "recall_by_class": {c: round(float(r), 4) for c, r in zip(classes, recall)},
            "recall_melanoma": float(recall[mel]),
            "precision_melanoma": float(cm[mel, mel] / max(cm[:, mel].sum(), 1)),
            "confusion": cm.tolist()}

print("always guessing mole:", round(float((y_true == nv).mean()), 3))
stage1 = evaluate("stage 1, frozen")"""),
    ("md", """## Stage 2: fine tune the top of MobileNetV2

ImageNet never taught MobileNetV2 what a melanoma looks like. Unfreezing its last 40 layers with a learning rate 100 times smaller lets those layers adjust to skin without wrecking what they already know."""),
    ("code", """base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history2 = model.fit(train_ds, validation_data=val_ds, epochs=10, class_weight=class_weight)"""),
    ("md", """## Test set

Accuracy alone hides the rare types, so melanoma gets its own recall."""),
    ("code", """stage2 = evaluate("stage 2, fine tuned")
print(pd.DataFrame(stage2["confusion"], index=classes, columns=classes))

results = {
    "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
    "classes": classes.tolist(),
    "always_mole_accuracy": float((y_true == nv).mean()),
    "class_weights": {c: round(float(w), 3) for c, w in zip(classes, weights)},
    "stage1": stage1, **stage2,
    "val_accuracy_by_epoch": [round(float(v), 4) for v in history1.history["val_accuracy"] + history2.history["val_accuracy"]],
}
print("RESULTS_JSON " + json.dumps(results))"""),
]

# ---------------------------------------------------------------------------
# 5. Diabetic retinopathy (APTOS 2019)
# ---------------------------------------------------------------------------

P5 = [
    ("md", """# 5. Diabetic retinopathy grading

3,662 retina photos from APTOS 2019, each graded 0 (no disease) to 4 (proliferative). This is grading severity, not yes or no, so being one grade off should cost much less than being four grades off. Quadratic weighted kappa scores exactly that.

Turn on the GPU first: Runtime > Change runtime type > T4 GPU."""),
    ("code", """!pip install -q datasets"""),
    ("code", """import json

import numpy as np
import tensorflow as tf
from datasets import load_dataset
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ds = load_dataset("bumbledeep/aptos", split="train")
print(ds)   # image, label_code, label
ds = ds.train_test_split(test_size=0.2, seed=42)   # it comes as one set, so make a test set

def to_arrays(split):
    x = np.stack([np.array(im.convert("RGB").resize((224, 224))) for im in split["image"]])
    return x, np.array(split["label_code"])

x_train, y_train = to_arrays(ds["train"])
x_test, y_test = to_arrays(ds["test"])
print(x_train.shape, x_test.shape, np.bincount(y_train))"""),
    ("md", """## How the score works

One grade off barely moves the kappa. Four grades off wrecks it."""),
    ("code", """y_demo = [0, 1, 2, 3, 4]
print(cohen_kappa_score(y_demo, [0, 1, 2, 4, 3], weights="quadratic"))   # one grade off, twice
print(cohen_kappa_score(y_demo, [0, 1, 2, 3, 0], weights="quadratic"))   # four grades off, once"""),
    ("md", """## Stage 1: the project 3 model with 5 outputs, one per grade"""),
    ("code", """base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
base.trainable = False

augment = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                               tf.keras.layers.RandomRotation(0.1)])
inputs = tf.keras.Input(shape=(224, 224, 3))
x = augment(inputs)
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(5, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history1 = model.fit(x_train, y_train, validation_split=0.15, epochs=10, batch_size=32)"""),
    ("code", """def evaluate(name):
    pred = model.predict(x_test, batch_size=64, verbose=0).argmax(axis=1)
    kappa = cohen_kappa_score(y_test, pred, weights="quadratic")
    print(f"{name}: accuracy {(pred == y_test).mean():.3f} | quadratic kappa {kappa:.3f} | within one grade {(np.abs(pred - y_test) <= 1).mean():.3f}")
    return {"accuracy": float((pred == y_test).mean()), "quadratic_kappa": float(kappa),
            "within_one_grade": float((np.abs(pred - y_test) <= 1).mean()),
            "confusion": confusion_matrix(y_test, pred, labels=range(5)).tolist()}

stage1 = evaluate("stage 1, frozen")"""),
    ("md", """## Stage 2: fine tune the top of MobileNetV2"""),
    ("code", """base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history2 = model.fit(x_train, y_train, validation_split=0.15, epochs=8, batch_size=32)"""),
    ("md", """## Test set"""),
    ("code", """stage2 = evaluate("stage 2, fine tuned")
print(np.array(stage2["confusion"]))

results = {
    "n_train": int(len(y_train)), "n_test": int(len(y_test)),
    "grade_counts_train": np.bincount(y_train, minlength=5).tolist(),
    "stage1": stage1, **stage2,
    "val_accuracy_by_epoch": [round(float(v), 4) for v in history1.history["val_accuracy"] + history2.history["val_accuracy"]],
}
print("RESULTS_JSON " + json.dumps(results))"""),
]

NOTEBOOKS = {
    "01-breast-cancer/breast_cancer.ipynb": (P1, False),
    "02-heart-disease/heart_disease.ipynb": (P2, False),
    "03-pneumonia-xray/pneumonia_xray.ipynb": (P3, True),
    "04-skin-cancer/skin_cancer.ipynb": (P4, True),
    "05-diabetic-retinopathy/diabetic_retinopathy.ipynb": (P5, True),
}


def build():
    for rel, (cells, gpu) in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
        nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"},
                       "colab": {"provenance": [], **({"gpuType": "T4"} if gpu else {})}}
        if gpu:
            nb.metadata["accelerator"] = "GPU"
        out = os.path.join(ROOT, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        nbf.write(nb, out)
        print("wrote", rel)


if __name__ == "__main__":
    build()
