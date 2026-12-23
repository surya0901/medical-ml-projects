"""Draws the README figures from the numbers in results/*.json.

The figures are made from the exact numbers each notebook printed, so they
match the notebook runs. Usage: python tools/figures.py [breast heart pneumonia skin retina]
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Validated categorical slots 1 and 2, the blue ramp for magnitude, and neutral inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#f5f9ff", "#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": AXIS,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK})


def load(name):
    path = os.path.join(ROOT, "results", name + ".json")
    return json.load(open(path)) if os.path.exists(path) else None


def title(ax, text):
    ax.set_title(text, color=INK, fontsize=12.5, fontweight="bold", pad=10, loc="left")


def confusion(ax, cm, labels, heading, xlabel="predicted", ylabel="actual"):
    """Counts as text, shade by share of each actual class so rare rows stay readable."""
    cm = np.array(cm)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(share, cmap=RAMP, vmin=0, vmax=1)
    small = cm.shape[0] > 3
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=10 if small else 13,
                    fontweight="bold", color="white" if share[i, j] > 0.5 else INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    title(ax, heading)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def bars(ax, labels, values, color, fmt="{:.0%}", xlabel="", xmax=1.0):
    ys = np.arange(len(labels))[::-1]
    ax.barh(ys, values, color=color, height=0.62)
    for y, v in zip(ys, values):
        ax.text(v + xmax * 0.012, y, fmt.format(v), va="center", color=INK, fontsize=10.5)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, xmax * 1.1)
    ax.set_xlabel(xlabel)
    if "%" in fmt:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def note(fig, text):
    fig.text(0.01, -0.02, text, color=MUTED, fontsize=9.5, ha="left", va="top")


def save(fig, rel):
    out = os.path.join(ROOT, rel)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", rel)


SHADE_NOTE = "Numbers are counts. Shading is the share of each actual row."


def breast():
    r = load("01-breast-cancer")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, key, name in [(axes[0], "logreg", "Logistic regression"), (axes[1], "forest", "Random forest")]:
        m = r[key]
        missed = m["confusion"][0][1]
        confusion(ax, m["confusion"], ["malignant", "benign"], f"{name}: {m['accuracy']:.1%} accurate\n{missed} of 43 cancers called benign")
    fig.tight_layout(w_pad=4)
    note(fig, f"Test set of {r['n_test']} tumour samples. " + SHADE_NOTE)
    save(fig, "01-breast-cancer/results.png")


def heart():
    r = load("02-heart-disease")
    names = {"ca": "major vessels seen (ca)", "thalach": "max heart rate (thalach)",
             "oldpeak": "ST depression (oldpeak)", "age": "age", "chol": "cholesterol (chol)"}
    top = list(r["importances"].items())[:5]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    bars(a1, [names.get(k, k) for k, _ in top], [v for _, v in top], BLUE, fmt="{:.3f}",
         xlabel="importance in the random forest", xmax=max(v for _, v in top))
    title(a1, "Top 5 details the model relies on")
    confusion(a2, r["confusion"], ["no disease", "disease"], f"{r['accuracy']:.1%} accurate on {r['n_test']} patients")
    fig.tight_layout(w_pad=3)
    note(fig, SHADE_NOTE)
    save(fig, "02-heart-disease/results.png")


def pneumonia():
    r = load("03-pneumonia-xray")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    labels = ["validation accuracy", "test accuracy", "pneumonia caught", "healthy X-rays cleared"]
    values = [r["val_accuracy_by_epoch"][-1], r["accuracy"], r["recall_pneumonia"], r["recall_normal"]]
    bars(a1, labels, values, BLUE, fmt="{:.1%}")
    title(a1, "Great at catching pneumonia, poor at clearing healthy chests")
    confusion(a2, r["confusion"], ["normal", "pneumonia"], f"Test set, {r['n_test']} chest X-rays")
    fig.tight_layout(w_pad=3)
    note(fig, f"ROC AUC on the test set: {r['auc']:.3f}. " + SHADE_NOTE)
    save(fig, "03-pneumonia-xray/results.png")


def skin():
    r = load("04-skin-cancer")
    full = {"akiec": "actinic keratosis", "bcc": "basal cell carcinoma", "bkl": "benign keratosis",
            "df": "dermatofibroma", "mel": "melanoma", "nv": "mole (nevus)", "vasc": "vascular lesion"}
    classes = r["classes"]
    cm = np.array(r["confusion"])
    support = dict(zip(classes, cm.sum(axis=1)))
    rec1, rec2 = r["stage1"]["recall_by_class"], r["recall_by_class"]
    order = sorted(classes, key=lambda c: rec2[c], reverse=True)
    ys = np.arange(len(order))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1, 1.05]})
    a1.barh(ys + 0.2, [rec1[c] for c in order], height=0.38, color=BLUE)
    a1.barh(ys - 0.2, [rec2[c] for c in order], height=0.38, color=ORANGE)
    for y, c in zip(ys, order):
        a1.text(rec2[c] + 0.012, y - 0.2, f"{rec2[c]:.0%}", va="center", color=INK, fontsize=9.5)
    a1.set_yticks(ys, [f"{full[c]}  ({support[c]})" for c in order])
    for lab in a1.get_yticklabels():
        if lab.get_text().startswith("melanoma"):
            lab.set_fontweight("bold")
            lab.set_color(INK)
    a1.set_xlim(0, 1.1)
    a1.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a1.set_xlabel("share of each type caught on the test set (photos in brackets)")
    a1.grid(axis="x", color=GRID)
    a1.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a1.spines[s].set_visible(False)
    a1.tick_params(length=0)
    a1.legend(handles=[Patch(color=BLUE, label="stage 1, frozen"), Patch(color=ORANGE, label="stage 2, fine tuned")],
              frameon=False, loc="lower right", fontsize=9.5)
    title(a1, "How many of each type the model catches")
    confusion(a2, cm, classes, f"Fine tuned, {r['n_test']:,} test photos")
    fig.tight_layout(w_pad=3)
    note(fig, SHADE_NOTE)
    save(fig, "04-skin-cancer/results.png")


def retina():
    r = load("05-diabetic-retinopathy")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    for ax, part, name in [(axes[0], r["stage1"], "Stage 1, frozen"), (axes[1], r, "Stage 2, fine tuned")]:
        confusion(ax, part["confusion"], ["0", "1", "2", "3", "4"], f"{name}: kappa {part['quadratic_kappa']:.2f}",
                  xlabel="predicted grade", ylabel="actual grade")
    fig.tight_layout(w_pad=4)
    note(fig, f"Test set of {r['n_test']} retina photos. " + SHADE_NOTE)
    save(fig, "05-diabetic-retinopathy/results.png")


if __name__ == "__main__":
    for fn in sys.argv[1:] or ["breast", "heart", "pneumonia", "skin", "retina"]:
        globals()[fn]()
