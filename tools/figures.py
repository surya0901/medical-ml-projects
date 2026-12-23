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


def pneumonia():
    r = load("03-pneumonia-xray")
    if not r:
        return
    fig, ax = plt.subplots(figsize=(5, 4.2))
    confusion(ax, r["confusion"], ["normal", "pneumonia"], f"Test set, {r['n_test']} chest X-rays")
    save(fig, "03-pneumonia-xray/results.png")


def skin():
    r = load("04-skin-cancer")
    if not r:
        return
    full = {"akiec": "actinic keratosis", "bcc": "basal cell carcinoma", "bkl": "benign keratosis",
            "df": "dermatofibroma", "mel": "melanoma", "nv": "mole (nevus)", "vasc": "vascular lesion"}
    cm = np.array(r["confusion"])
    support = cm.sum(axis=1)
    rec = r["recall_by_class"]
    order = sorted(r["classes"], key=lambda c: rec[c])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.05]})
    rec1 = r["stage1"]["recall_by_class"]
    ys = np.arange(len(order))
    a1.barh(ys + 0.19, [rec1[c] for c in order], height=0.36, color="#b9c2cb", label="stage 1, frozen")
    a1.barh(ys - 0.19, [rec[c] for c in order], height=0.36, color=[ACCENT if c == "mel" else "#56687a" for c in order],
            label="stage 2, fine tuned")
    for y, c in zip(ys, order):
        a1.text(rec[c] + 0.01, y - 0.19, f"{rec[c]:.0%}", va="center", color=INK, fontsize=9.5)
    a1.set_yticks(ys, [f"{full[c]}  ({support[r['classes'].index(c)]})" for c in order])
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color="#b9c2cb", label="stage 1, frozen"), Patch(color="#56687a", label="stage 2, fine tuned"),
                       Patch(color=ACCENT, label="melanoma, fine tuned")], frameon=False, loc="lower right", fontsize=9.5)
    a1.set_xlim(0, 1.08)
    a1.set_xlabel("recall on the test set (photos in brackets)")
    a1.set_title("How many of each type the model catches", color=INK, fontsize=12.5, fontweight="bold", pad=10)
    a1.grid(axis="x", color=GRID)
    a1.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        a1.spines[s_].set_visible(False)
    a1.tick_params(length=0)
    confusion(a2, cm, r["classes"], f"Fine tuned, test set of {r['n_test']:,} photos")
    fig.tight_layout(w_pad=3)
    save(fig, "04-skin-cancer/results.png")


def retina():
    r = load("05-diabetic-retinopathy")
    if not r:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, part, title in [(axes[0], r["stage1"], "Stage 1, frozen"), (axes[1], r, "Stage 2, fine tuned")]:
        confusion(ax, part["confusion"], ["0", "1", "2", "3", "4"], f"{title}: kappa {part['quadratic_kappa']:.2f}")
        ax.set_xlabel("predicted grade")
        ax.set_ylabel("actual grade")
    fig.suptitle(f"Test set, {r['n_test']} retina photos", color=MUTED, fontsize=11, y=0.02)
    fig.tight_layout(w_pad=3)
    save(fig, "05-diabetic-retinopathy/results.png")


if __name__ == "__main__":
    for fn in sys.argv[1:] or ["heart"]:
        globals()[fn]()
