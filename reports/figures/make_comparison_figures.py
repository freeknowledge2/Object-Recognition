"""Comparison figures for the three models: original v0, release v1 and v2 (Open Images).

Every plotted number is read from measured result files in this repository:
  reports/final_test_v2_convnext_t160_oi_v2_s42.json  (joint final test: all three models scored by the same code
                                                       on the same images, including OOD and Open Images test crops)
  reports/baseline_original_history.json              (v0 training log, from the original audit)
  release/convnext_t160_v1/training_history.csv       (v1 training log)
  reports/v2/training_history_v2.csv                  (v2 training log)
No test data is re-read and nothing is estimated; this script only plots.

Each figure is written twice, for GitHub's light theme (NAME.png) and dark theme (NAME-dark.png);
the README picks one with <picture> / prefers-color-scheme.

Usage:  python reports/figures/make_comparison_figures.py      (needs matplotlib and numpy)
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
R = json.loads((ROOT / "reports/final_test_v2_convnext_t160_oi_v2_s42.json").read_text(encoding="utf-8"))["models"]
KEYS = ["original", "v1", "v2"]
M = [R[k] for k in KEYS]
NAMES = ["v0 original", "v1 release", "v2 + Open Images"]
LONG = ["v0 original · ResNet-50 @96 px", "v1 release · ConvNeXt-Tiny @160 px", "v2 · ConvNeXt-Tiny @160 px + Open Images"]
SHORT = ["v0", "v1", "v2"]
MARK = ["o", "s", "D"]                     # shape is a second encoding next to colour
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
NOTE_TEST = ("Official STL-10 test set (8,000 images); all three models scored by the same code on the same images, "
             "after each model was frozen.")

# Series colours: validated categorical slots 1-3 of the dataviz reference palette (all-pairs check passes in both modes).
THEMES = {
    "light": dict(bg="#ffffff", txt="#1f2328", txt2="#59636e", grid="#e8eaed", axis="#d1d9e0", conn="#d5d9de",
                  s=["#f47230", "#257de0", "#00b894"], band="#f6f8fa",
                  seq=["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]),
    "dark": dict(bg="#0d1117", txt="#e6edf3", txt2="#9198a1", grid="#21262d", axis="#3d444d", conn="#30363d",
                 s=["#e76624", "#338ced", "#00a888"], band="#151b23",
                 seq=["#0d1117", "#0f2a4d", "#1757ac", "#2370cd", "#519ced", "#b6d5f8"]),
}
T = THEMES["light"]

FONT = "DejaVu Sans"
for cand in ("Inter", "Helvetica Neue", "Arial"):
    if any(f.name == cand for f in font_manager.fontManager.ttflist):
        FONT = cand
        break


def set_theme(name):
    global T
    T = THEMES[name]
    plt.rcParams.update({
        "font.family": FONT, "font.size": 11.5, "text.color": T["txt"],
        "axes.labelcolor": T["txt2"], "axes.edgecolor": T["axis"], "axes.facecolor": T["bg"],
        "figure.facecolor": T["bg"], "savefig.facecolor": T["bg"],
        "xtick.color": T["txt2"], "ytick.color": T["txt"], "xtick.labelsize": 10.5, "ytick.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "grid.color": T["grid"], "grid.linewidth": 1.0, "axes.axisbelow": True,
        "axes.labelsize": 10.5, "figure.dpi": 100, "savefig.dpi": 160,
        "legend.frameon": False, "legend.fontsize": 10.5, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 8,
    })


# ---------------------------------------------------------------- shared anatomy
def header(fig, title, subtitle, legend=True, top=0.985):
    s = 6.5 / fig.get_figheight()
    fig.text(0.012, top, title, fontsize=17, fontweight="bold", color=T["txt"], ha="left", va="top")
    fig.text(0.012, top - 0.062 * s, subtitle, fontsize=11.5, color=T["txt2"], ha="left", va="top")
    if legend:
        h = [Line2D([], [], marker=MARK[i], ls="", ms=9, color=T["s"][i], markeredgecolor=T["bg"], label=LONG[i])
             for i in range(3)]
        fig.legend(handles=h, loc="upper left", ncol=3, bbox_to_anchor=(0.004, top - 0.105 * s),
                   handletextpad=0.3, columnspacing=1.4, fontsize=10.5)


def footer(fig, note):
    fig.text(0.012, 0.012, note, fontsize=9.5, color=T["txt2"], ha="left", va="bottom")


def save(fig, name, theme):
    path = OUT / (f"{name}.png" if theme == "light" else f"{name}-dark.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path.name)


def panel_title(ax, t, size=12.5):
    ax.set_title(t, loc="left", fontsize=size, fontweight="bold", color=T["txt"], pad=10)


def dotrows(ax, labels, series, xlim, cols=None, fmt="{:.1f}", ms=85, sublabels=None):
    """One row per label: the three models as dots on a shared line, values in aligned columns on the right."""
    y = np.arange(len(labels))[::-1]
    arr = np.array(series)                                    # shape (3, rows)
    for j, yi in enumerate(y):
        ax.plot([arr[:, j].min(), arr[:, j].max()], [yi, yi], color=T["conn"], lw=3, zorder=1, solid_capstyle="round")
    for i in range(3):
        ax.scatter(arr[i], y, s=ms, marker=MARK[i], color=T["s"][i], zorder=3 + i, edgecolor=T["bg"], linewidth=1.8)
    if cols:
        for i, cx in enumerate(cols):
            ax.text(cx, 1.0, SHORT[i], transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5,
                    color=T["txt"], fontweight="bold")
            for j, yi in enumerate(y):
                best = round(arr[i, j], 1) == round(arr[:, j].max(), 1)
                ax.text(cx, yi, fmt.format(arr[i, j]), transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=10.5, color=T["txt"] if best else T["txt2"], fontweight="bold" if best else "normal")
    if sublabels:
        ax.set_yticks(y, [""] * len(labels))
        for yi, lab, sub in zip(y, labels, sublabels):
            ax.annotate(lab, (0, yi), xycoords=ax.get_yaxis_transform(), xytext=(-12, 3), textcoords="offset points",
                        ha="right", va="bottom", fontsize=11.5, color=T["txt"])
            ax.annotate(sub, (0, yi), xycoords=ax.get_yaxis_transform(), xytext=(-12, -3), textcoords="offset points",
                        ha="right", va="top", fontsize=9.5, color=T["txt2"])
    else:
        ax.set_yticks(y, labels)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(False)
    return y


def acc(m, k):
    return m[k]["accuracy"] * 100


# ---------------------------------------------------------------- 1. headline
def headline(theme):
    rows = [("STL-10 test set", "8,000 images", lambda m: acc(m, "stl10_test")),
            ("CIFAR-10, 9 shared classes", "9,000 images, 32 px upscaled", lambda m: acc(m, "cifar10_9class")),
            ("Caltech-101, shared classes", "1,528 images", lambda m: acc(m, "caltech_inclass")),
            ("Imagewoof dog breeds → dog", "3,929 images", lambda m: acc(m, "imagewoof_dog")),
            ("Open Images test crops *", "4,529 images, balanced accuracy",
             lambda m: m["openimages_test"]["balanced_accuracy"] * 100),
            ("Corrupted test images", "mean over 25 corruption types",
             lambda m: m["robustness_test"]["_mean_corrupted_acc"] * 100)]
    series = [[f(m) for _, _, f in rows] for m in M]
    fig = plt.figure(figsize=(11.5, 6.9))
    ax = fig.add_axes([0.25, 0.15, 0.53, 0.6])
    dotrows(ax, [r[0] for r in rows], series, xlim=(28, 101), cols=[1.13, 1.24, 1.35],
            sublabels=[r[1] for r in rows])
    ax.set_xlabel("Accuracy (%); balanced accuracy for Open Images")
    header(fig, "v2 and v1 are close on STL-10; v2 is more accurate on the other test sets",
           "Accuracy on the STL-10 test set and on four other test sets. Bold = best of the three.")
    footer(fig, "* v2 was trained on other images from Open Images, so that row favours v2. No model was trained on CIFAR-10, "
                "Caltech-101 or Imagewoof,\nbut Imagewoof is part of ImageNet, used to pretrain all three.")
    save(fig, "01_headline_accuracy", theme)


# ---------------------------------------------------------------- 2. per class
def recall(cm):
    cm = np.array(cm, float)
    return np.diag(cm) / cm.sum(1) * 100


def per_class(theme):
    fig = plt.figure(figsize=(13, 7.0))
    ax1 = fig.add_axes([0.08, 0.13, 0.25, 0.6])
    ax2 = fig.add_axes([0.58, 0.13, 0.25, 0.6])
    s1 = [recall(m["stl10_test"]["confusion"]) for m in M]
    s2 = [recall(m["openimages_test"]["confusion"]) for m in M]
    dotrows(ax1, CLASSES, s1, xlim=(82, 101), cols=[1.24, 1.42, 1.6])
    dotrows(ax2, CLASSES, s2, xlim=(45, 101), cols=[1.24, 1.42, 1.6])
    panel_title(ax1, "STL-10 test, recall per class (%)")
    panel_title(ax2, "Open Images test *, recall (%)")
    ax1.set_xticks([85, 90, 95, 100])
    ax2.set_xticks([50, 60, 70, 80, 90, 100])
    header(fig, "On STL-10 every class is above 97%; Open Images shows where v1 was weak",
           "Share of each class's images recognised. On Open Images, v1 called most trucks (often pickups) \"car\"; v2 fixes that.")
    footer(fig, "* v2 was trained on other Open Images crops, so the right panel favours v2. STL-10: 800 images per class.")
    save(fig, "02_per_class", theme)


# ---------------------------------------------------------------- 3. confusion
def confusion(theme):
    cmap = LinearSegmentedColormap.from_list("seq", T["seq"])
    mats = []
    for m in M:
        cm = np.array(m["stl10_test"]["confusion"])
        off = cm.copy()
        np.fill_diagonal(off, 0)
        mats.append((cm, off))
    vmax = max(off.max() for _, off in mats)
    fig = plt.figure(figsize=(15, 6.6))
    xs = [0.06, 0.375, 0.69]
    axes = [fig.add_axes([x, 0.2, 0.27, 0.53]) for x in xs]
    for idx, (ax, (cm, off), name) in enumerate(zip(axes, mats, NAMES)):
        im = ax.imshow(off, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(10):
            for j in range(10):
                v = cm[i, j]
                if i == j:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=T["band"], edgecolor="none"))
                    ax.text(j, i, "✓", ha="center", va="center", fontsize=8.5, color=T["txt2"])
                elif v:
                    strong = (v / vmax > 0.45) if theme == "light" else (v / vmax > 0.6)
                    ax.text(j, i, f"{v}", ha="center", va="center", fontsize=9,
                            color=("#ffffff" if theme == "light" else "#0d1117") if strong else T["txt"])
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=9.5)
        ax.set_yticks(range(10), CLASSES if idx == 0 else [""] * 10, fontsize=9.5)
        ax.set_xticks(np.arange(-.5, 10), minor=True)
        ax.set_yticks(np.arange(-.5, 10), minor=True)
        ax.grid(which="minor", color=T["bg"], linewidth=2)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("predicted class")
        if idx == 0:
            ax.set_ylabel("true class")
        panel_title(ax, f"{name}:  {off.sum()} errors", 13)
    cax = fig.add_axes([0.968, 0.2, 0.009, 0.53])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9.5, colors=T["txt2"])
    cb.set_label("misclassified images", color=T["txt2"])
    e = [off.sum() for _, off in mats]
    header(fig, f"Errors on the STL-10 test set: {e[0]} → {e[1]} → {e[2]} out of 8,000",
           "Confusion matrices with only the mistakes coloured (✓ = correct). Darker cell = more images confused.",
           legend=False)
    footer(fig, NOTE_TEST)
    save(fig, "03_confusion_matrices", theme)


# ---------------------------------------------------------------- 4. robustness
GROUPS = [
    ("Noise & compression", [("gauss_noise_s10", "Gaussian noise σ=10"), ("gauss_noise_s25", "Gaussian noise σ=25"),
                             ("gauss_noise_s50", "Gaussian noise σ=50"), ("jpeg_q30", "JPEG quality 30"), ("jpeg_q10", "JPEG quality 10")]),
    ("Blur", [("blur_r1", "Gaussian blur r=1"), ("blur_r2", "Gaussian blur r=2")]),
    ("Low resolution", [("lowres_48", "Down-sampled to 48 px"), ("lowres_32", "Down-sampled to 32 px"), ("lowres_24", "Down-sampled to 24 px")]),
    ("Occlusion & crop", [("occlusion_25pct", "25% occluded"), ("occlusion_50pct", "50% occluded"), ("center_crop_zoom_60pct", "Centre crop, 60% zoom")]),
    ("Geometry", [("hflip", "Horizontal flip"), ("rotate_15", "Rotate 15°"), ("rotate_45", "Rotate 45°"), ("rotate_90", "Rotate 90°"),
                  ("rotate_180", "Rotate 180°"), ("vflip", "Vertical flip")]),
    ("Lighting & colour", [("dark_b0.4", "Darker ×0.4"), ("dark_b0.2", "Darker ×0.2"), ("bright_b1.8", "Brighter ×1.8"),
                           ("low_contrast_0.3", "Low contrast 0.3"), ("underexposed_gamma2.5", "Under-exposed γ=2.5"), ("grayscale", "Greyscale")]),
]


def robustness(theme):
    labels, starts = [], []
    series = [[], [], []]
    for g, items in GROUPS:
        starts.append((len(labels), len(items), g))
        for k, lab in items:
            labels.append(lab)
            for i, m in enumerate(M):
                series[i].append(m["robustness_test"][k]["acc"] * 100)
    N = len(labels)
    fig = plt.figure(figsize=(11.5, 13.5))
    ax = fig.add_axes([0.32, 0.07, 0.45, 0.82])
    dotrows(ax, labels, series, xlim=(18, 101), ms=70, cols=[1.15, 1.27, 1.39])
    for k, (start, cnt, g) in enumerate(starts):
        top = N - 1 - start + 0.5
        bot = top - cnt
        if k % 2 == 0:
            ax.axhspan(bot, top, color=T["band"], zorder=0, lw=0)
        ax.text(-0.66, (top + bot) / 2, g.upper().replace(" ", "\n", 1), transform=ax.get_yaxis_transform(), fontsize=9.5,
                fontweight="bold", color=T["txt2"], va="center", ha="left", linespacing=1.4)
    ax.set_ylim(-0.5, N - 0.5)
    ax.set_xlabel("Accuracy on the corrupted copy of the STL-10 test set (%)")
    mean = [m["robustness_test"]["_mean_corrupted_acc"] * 100 for m in M]
    header(fig, f"Robustness: mean accuracy under corruption {mean[0]:.1f}% → {mean[1]:.1f}% → {mean[2]:.1f}%",
           "25 corrupted copies of the test set. v1 and v2 are within noise of each other; upside-down images stay the weak spot.",
           top=0.99)
    footer(fig, NOTE_TEST)
    save(fig, "04_robustness_per_corruption", theme)


# ---------------------------------------------------------------- 5. severity curves
def severity(theme):
    panels = [
        ("Blur", "blur radius (px)", [(0, "clean"), (1, "blur_r1"), (2, "blur_r2")], False),
        ("Low resolution", "image side before upscaling (px)", [(96, "clean"), (48, "lowres_48"), (32, "lowres_32"), (24, "lowres_24")], True),
        ("Gaussian noise", "noise σ (0–255 scale)", [(0, "clean"), (10, "gauss_noise_s10"), (25, "gauss_noise_s25"), (50, "gauss_noise_s50")], False),
        ("Occlusion", "share of image hidden (%)", [(0, "clean"), (25, "occlusion_25pct"), (50, "occlusion_50pct")], False),
        ("Rotation", "angle (°)", [(0, "clean"), (15, "rotate_15"), (45, "rotate_45"), (90, "rotate_90"), (180, "rotate_180")], False),
        ("JPEG compression", "quality (lower = stronger)", [(100, "clean"), (30, "jpeg_q30"), (10, "jpeg_q10")], True),
    ]
    fig = plt.figure(figsize=(12, 8.4))
    gs = fig.add_gridspec(2, 3, left=0.065, right=0.96, bottom=0.13, top=0.75, hspace=0.62, wspace=0.18)
    for idx, (title, xl, pts, inv) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        x = [p[0] for p in pts]
        last = []
        for i, m in enumerate(M):
            yv = [m["robustness_test"][k]["acc"] * 100 for _, k in pts]
            ax.plot(x, yv, color=T["s"][i], lw=2.3, marker=MARK[i], ms=7, markeredgecolor=T["bg"], markeredgewidth=1.6,
                    zorder=3 + i)
            last.append(yv[-1])
        ax.annotate(f"v0 {last[0]:.0f}%", (x[-1], last[0]), xytext=(0, -17), textcoords="offset points", fontsize=9.5,
                    color=T["txt2"], ha="right")
        ax.annotate(f"v1 {last[1]:.0f}% · v2 {last[2]:.0f}%", (x[-1], max(last[1:])), xytext=(0, 11),
                    textcoords="offset points", fontsize=9.5, color=T["txt"], ha="right",
                    fontweight="bold")
        panel_title(ax, title)
        ax.set_xlabel(xl)
        ax.set_xticks(x)
        if inv:
            ax.invert_xaxis()
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", labelcolor=T["txt2"])
        if idx % 3:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("accuracy (%)")
    header(fig, "v1 and v2 degrade gracefully as corruptions get stronger",
           "Accuracy at each severity level; the first point of each line is the clean test set. Labels give the strongest level.")
    footer(fig, NOTE_TEST)
    save(fig, "05_degradation_curves", theme)


# ---------------------------------------------------------------- 6. calibration
def calibration(theme):
    fig = plt.figure(figsize=(12.5, 6.8))
    ax = fig.add_axes([0.19, 0.14, 0.28, 0.56])
    mets = [("Top-1 error", None), ("Expected calibration error", "ece"), ("Brier score", "brier"), ("Negative log-likelihood", "nll")]
    y = np.arange(len(mets))[::-1]
    h = 0.24
    for j, (lab, k) in enumerate(mets):
        vals = [(m["stl10_test"][k] if k else 1 - m["stl10_test"]["accuracy"]) for m in M]
        for i, v in enumerate(vals):
            yy = y[j] + (1 - i) * (h + 0.03)
            ax.barh(yy, v, h, color=T["s"][i])
            best = round(v, 3) == round(min(vals), 3)
            ax.text(v + 0.007, yy, f"{v:.3f}", va="center", fontsize=9.5,
                    color=T["txt"] if best else T["txt2"], fontweight="bold" if best else "normal")
    ax.set_yticks(y, [m[0] for m in mets])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.42)
    panel_title(ax, "Clean test set (lower is better)")
    ax.set_xlabel("v1 / v2 temperature-scaled on validation data (T = 0.567 / 0.664)")

    ax = fig.add_axes([0.57, 0.14, 0.41, 0.56])
    keys = [k for k in M[0]["robustness_test"] if not k.startswith("_")]
    ax.fill_between([0, 100], [0, 100], [100, 100], color=T["band"], zorder=0, lw=0)
    ax.plot([0, 100], [0, 100], color=T["txt2"], lw=1.2, ls=(0, (4, 3)))
    ax.text(97, 101.5, "over-confident", fontsize=9.5, color=T["txt2"], ha="right", va="bottom", style="italic")
    ax.text(60, 54, "confidence = accuracy", fontsize=9.5, color=T["txt2"], rotation=38, rotation_mode="anchor", ha="left")
    for i, m in enumerate(M):
        r = m["robustness_test"]
        ax.scatter([r[k]["acc"] * 100 for k in keys], [r[k]["mean_conf"] * 100 for k in keys], s=55, marker=MARK[i],
                   color=T["s"][i], edgecolor=T["bg"], linewidth=1.5, zorder=3 + i)
    ro = M[0]["robustness_test"]
    for k, lab, off in (("blur_r2", "blur r=2 · 24 px", (-2, 12)), ("occlusion_50pct", "50% occluded", (8, -12))):
        ax.annotate(lab, (ro[k]["acc"] * 100, ro[k]["mean_conf"] * 100), xytext=off, textcoords="offset points",
                    fontsize=9.5, color=T["txt2"])
    rv = M[1]["robustness_test"]["vflip"]
    ax.annotate("vertical flip", (rv["acc"] * 100, rv["mean_conf"] * 100), xytext=(-10, 6), textcoords="offset points",
                fontsize=9.5, color=T["txt2"], ha="right")
    ax.set_xlim(15, 102)
    ax.set_ylim(15, 106)
    ax.set_xlabel("accuracy on the corrupted copy (%)")
    ax.set_ylabel("mean confidence (%)")
    panel_title(ax, "Under corruption (one marker per corruption type)")
    header(fig, "v1 and v2 confidence can be trusted; v0 stays ~80% sure while being wrong",
           "Probability quality on the clean test set (left) and on the 25 corrupted copies (right).")
    footer(fig, NOTE_TEST)
    save(fig, "06_calibration_confidence", theme)


# ---------------------------------------------------------------- 7. OOD
def ood(theme):
    sets = [("caltech_ood_test", "Caltech-101, 1,400 images\nof unseen categories"), ("synthetic", "Synthetic: 200 noise and\n100 solid-colour images")]
    det = ["msp", "mahalanobis", "mahalanobis"]   # v0 has no OOD head: max-softmax is its natural detector
    fig = plt.figure(figsize=(12, 6.0))
    axes = [fig.add_axes([0.2, 0.17, 0.33, 0.5]), fig.add_axes([0.64, 0.17, 0.33, 0.5])]
    for ax, metric, title, xl, xlim, fmt in (
            (axes[0], "auroc", "AUROC (higher is better)", "AUROC  (0.5 = chance)", (0.5, 1.08), "{:.3f}"),
            (axes[1], "fpr95", "Unknowns accepted, FPR@95 (lower is better)", "% of OOD images accepted", (0, 90), "{:.1f}%")):
        y = np.arange(len(sets))[::-1]
        h = 0.24
        for yi, (k, _) in zip(y, sets):
            for i, m in enumerate(M):
                v = m["ood"][k][det[i]][metric] * (100 if metric == "fpr95" else 1)
                yy = yi + (1 - i) * (h + 0.03)
                base = xlim[0]
                ax.barh(yy, max(v - base, 0.004 if metric == "auroc" else 0.4), h, left=base, color=T["s"][i])
                pad = 0.006 if metric == "auroc" else 1.4
                ax.text(max(v, base) + pad, yy, fmt.format(v), va="center", fontsize=10,
                        color=T["txt2"] if i == 0 else T["txt"], fontweight="normal" if i == 0 else "bold")
        ax.set_yticks(y, [s[1] for s in sets] if ax is axes[0] else [""] * len(sets))
        for lab in ax.get_yticklabels():
            lab.set_linespacing(1.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xl)
        panel_title(ax, title, 12)
    header(fig, "v1 and v2 separate the ten classes from the unrelated images tested here",
           "Out-of-distribution detection. v0: max-softmax score (it has no unknown output). v1, v2: shipped Mahalanobis detector.")
    footer(fig, "Same run as the test results; categories close to the ten classes were left out. Abstention thresholds were chosen on validation data only.")
    save(fig, "07_ood_detection", theme)


# ---------------------------------------------------------------- 8. training
def read_csv(p):
    rows = list(csv.DictReader(open(p)))
    e = np.array([int(r["epoch"]) + 1 for r in rows])
    return e, [float(r["train_acc"]) * 100 for r in rows], [float(r["val_acc"]) * 100 for r in rows]


def training(theme):
    h0 = json.loads((ROOT / "reports/baseline_original_history.json").read_text())
    e0 = np.arange(1, len(h0["train_acc"]) + 1)
    e1, t1, v1 = read_csv(ROOT / "release/convnext_t160_v1/training_history.csv")
    e2, t2, v2 = read_csv(ROOT / "reports/v2/training_history_v2.csv")
    runs = [(e0, h0["train_acc"], h0["test_acc"], "test (used to pick the checkpoint)",
             f"v0 original: {len(e0)} epochs, picked on test"),
            (e1, t1, v1, "validation (500 held-out images)", f"v1 release: {len(e1)} epochs, early stop on val"),
            (e2, t2, v2, "validation (500 held-out images)", f"v2: {len(e2)} epochs, ~17× more images each")]
    fig = plt.figure(figsize=(13.5, 5.9))
    gs = fig.add_gridspec(1, 3, left=0.055, right=0.985, bottom=0.17, top=0.72, wspace=0.1)
    first = None
    for i, (e, tr, he, hl, title) in enumerate(runs):
        ax = fig.add_subplot(gs[0, i], sharey=first)
        first = first or ax
        ax.plot(e, tr, color=T["s"][i], lw=2.2)
        ax.plot(e, he, color=T["s"][i], lw=2.2, ls=(0, (4, 2.5)))
        upper, lower = (hl, "train") if he[-1] >= tr[-1] else ("train", hl)
        ax.text(e[-1], max(he[-1], tr[-1]) + 2.5, upper, ha="right", va="bottom", fontsize=9.5, color=T["txt"])
        ax.text(e[-1], min(min(tr[-5:]), min(he[-5:])) - 5, lower, ha="right", va="top", fontsize=9.5, color=T["txt"])
        panel_title(ax, title, 11.5)
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 106)
        ax.grid(axis="x", visible=False)
        if i:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("accuracy (%)")
    header(fig, "Training: a clean protocol instead of test-set selection",
           "Solid = train accuracy, dashed = held-out accuracy. v1 and v2 train on MixUp / erased images, so their train line sits low by design.",
           legend=False)
    footer(fig, "Sources: reports/baseline_original_history.json, release/convnext_t160_v1/training_history.csv, "
                "reports/v2/training_history_v2.csv.")
    save(fig, "08_training_curves", theme)


if __name__ == "__main__":
    for th in ("light", "dark"):
        set_theme(th)
        for f in (headline, per_class, confusion, robustness, severity, calibration, ood, training):
            f(th)
