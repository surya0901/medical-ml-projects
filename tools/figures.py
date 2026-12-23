"""Draws the README figures from the numbers in results/*.json.

The figures are made from the exact numbers each notebook printed, so they
match the notebook runs. Usage: python tools/figures.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, ACCENT, GRID = "#1c1c1c", "#5c5c5c", "#c8451d", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11})


def load(name):
    path = os.path.join(ROOT, "results", name + ".json")
    return json.load(open(path)) if os.path.exists(path) else None


def confusion(ax, cm, labels, title, cmap="Blues"):
    cm = np.array(cm)
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max() * 1.15)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13 if cm.shape[0] < 4 else 10,
                    color="white" if cm[i, j] > cm.max() * 0.55 else INK, fontweight="bold")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, color=INK, fontsize=12.5, fontweight="bold", pad=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def save(fig, rel):
    out = os.path.join(ROOT, rel)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", rel)


def heart():
    r = load("02-heart-disease")
    if not r:
        return
    names = {"ca": "major vessels coloured (ca)", "thalach": "max heart rate (thalach)",
             "oldpeak": "ST depression (oldpeak)", "age": "age", "chol": "cholesterol (chol)",
             "trestbps": "resting blood pressure", "thal_3.0": "thal = normal", "thal_7.0": "thal = reversible defect",
             "cp_4": "chest pain = asymptomatic", "exang": "exercise angina (exang)"}
    imp = list(r["importances"].items())[:5][::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [1.7, 1]})
    a1.barh([names.get(k, k) for k, _ in imp], [v for _, v in imp], color=ACCENT, height=0.6)
    for y, (_, v) in enumerate(imp):
        a1.text(v + 0.002, y, f"{v:.3f}", va="center", color=INK, fontsize=10)
    a1.set_xlabel("importance in the random forest")
    a1.set_title("Top 5 details the model relies on", color=INK, fontsize=12.5, fontweight="bold", pad=10)
    a1.grid(axis="x", color=GRID)
    a1.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a1.spines[s].set_visible(False)
    a1.tick_params(length=0)
    confusion(a2, r["confusion"], ["no disease", "disease"], f"Test set, {r['n_test']} patients")
    fig.tight_layout(w_pad=3)
    save(fig, "02-heart-disease/results.png")


if __name__ == "__main__":
    for fn in sys.argv[1:] or ["heart"]:
        globals()[fn]()
