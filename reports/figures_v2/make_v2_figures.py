"""Three-model comparison figures: original (v0) vs release v1 vs dataset-v2 model.

Every plotted number is read from the measured one-shot report written by evaluation/final_test_v2.py
(all three models scored by the same code on the same images in the same Kaggle session). Nothing is re-run here.

Usage:  python reports/figures_v2/make_v2_figures.py reports/final_test_v2_<id>.json
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
RP = Path(sys.argv[1]); R = json.loads(RP.read_text())["models"]
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
# validated categorical slots 2, 1, 3 (the first three slots pass all-pairs CVD checks); kept consistent with v1 figures
MODELS = [("original", "Original v0 (ResNet-50 @96, STL-10 5k)", "#f47230"),
          ("v1", "Release v1 (ConvNeXt-T @160, STL-10 5k)", "#257de0"),
          ("v2", "v2 (ConvNeXt-T @160, STL-10 + Open Images 87k)", "#00b894")]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2, "axes.edgecolor": "#bbbbbb",
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11})
SRC = f"Source: {RP.as_posix().split('/')[-1]} (measured once, same images and code for all three models)"


def legend(ax, loc="lower center", anchor=(0.5, 1.0), ncol=3):
    h = [Line2D([], [], marker="o", ls="", ms=8, color=c, label=l) for _, l, c in MODELS]
    ax.legend(handles=h, loc=loc, bbox_to_anchor=anchor, ncol=ncol, fontsize=8.5, handletextpad=0.3, columnspacing=1.2)


def finish(fig, name):
    fig.text(0.01, -0.02, SRC, fontsize=7.5, color=TXT2, ha="left", va="top")
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


def dots(ax, labels, vals, xlim, fmt="{:.1f}"):
    """vals: list per row of [orig, v1, v2]. Each model sits on its own sub-line so close values never hide each other;
    a thin grey stem from the axis start keeps the length readable; value labels in text ink."""
    y = np.arange(len(labels))[::-1]; off = (0.25, 0.0, -0.25)
    for yi, row in zip(y, vals):
        best = int(np.argmax(row))
        for k, (key, _, c) in enumerate(MODELS):
            yy = yi + off[k]
            ax.plot([xlim[0], row[k]], [yy, yy], color="#d9d9d9", lw=1.2, zorder=1, solid_capstyle="round")
            ax.scatter(row[k], yy, s=55, color=c, zorder=3, edgecolor="white", linewidth=1.5)
            ax.text(row[k] + (xlim[1] - xlim[0]) * 0.012, yy, fmt.format(row[k]), ha="left", va="center", fontsize=7.8,
                    color=TXT if k == best else TXT2, fontweight="bold" if k == best else "normal")
    ax.set_xlim(*xlim); ax.set_xticks([t for t in ax.get_xticks() if xlim[0] <= t <= 100]); ax.set_yticks(y, labels); ax.set_ylim(-0.6, len(labels) - 0.4); ax.grid(axis="y", visible=False)


# 1. headline: accuracy on every common test set
rows = [("STL-10 official test (8000)", lambda r: r["stl10_test"]["accuracy"]),
        ("Open Images test crops (4.6k, balanced acc.)", lambda r: r["openimages_test"]["balanced_accuracy"]),
        ("STL-10 test, mean over 25 corruptions", lambda r: r["robustness_test"]["_mean_corrupted_acc"]),
        ("CIFAR-10 test, 9 shared classes (upscaled 32 px)", lambda r: r["cifar10_9class"]["accuracy"]),
        ("Caltech-101, in-class images", lambda r: r["caltech_inclass"]["accuracy"]),
        ("Imagewoof (dog breeds -> dog)", lambda r: r["imagewoof_dog"]["accuracy"])]
vals = [[100 * f(R[k]) for k, _, _ in MODELS] for _, f in rows]
fig, ax = plt.subplots(figsize=(9, 6.2))
dots(ax, [r[0] for r in rows], vals, (min(min(v) for v in vals) - 5, 106))
ax.set_xlabel("accuracy (%)"); ax.set_title("Three models on the same test sets", pad=34, loc="left"); legend(ax)
finish(fig, "09_three_models_accuracy.png")

# 2. per-class accuracy (recall) on the Open Images test and STL-10 test
fig, axs = plt.subplots(1, 2, figsize=(11, 7.5), sharey=True)
for ax, key, title in ((axs[0], "stl10_test", "STL-10 test: per-class recall"), (axs[1], "openimages_test", "Open Images test: per-class recall")):
    v = [[100 * R[k][key]["per_class"][c]["recall"] for k, _, _ in MODELS] for c in CLASSES]
    lo = min(min(x) for x in v); dots(ax, CLASSES, v, (max(0, lo - 5), 108)); ax.set_title(title, loc="left"); ax.set_xlabel("recall (%)")
legend(axs[0], anchor=(1.05, 1.06))
fig.subplots_adjust(wspace=0.08, top=0.84)
finish(fig, "10_three_models_per_class.png")

# 3. robustness groups (STL-10 test corruptions)
groups = list(R["v2"]["robustness_test"]["_groups"])
v = [[100 * R[k]["robustness_test"]["_groups"][g] for k, _, _ in MODELS] for g in groups]
v.insert(0, [100 * R[k]["robustness_test"]["clean"]["acc"] for k, _, _ in MODELS]); labels = ["clean"] + groups
fig, ax = plt.subplots(figsize=(8, 6.2))
dots(ax, labels, v, (min(min(x) for x in v) - 5, 106))
ax.set_xlabel("accuracy on corrupted STL-10 test (%)"); ax.set_title("Robustness by corruption group", pad=34, loc="left"); legend(ax)
finish(fig, "11_three_models_robustness.png")
