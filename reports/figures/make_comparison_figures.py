"""Before/after comparison figures: original model (v0) vs rebuilt model (v1).

Every plotted number is read from measured result files in this repository:
  reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json  (one-shot official test, both models, same images; OOD too)
  reports/baseline_original_history.json                      (v0 training log, from the original audit)
  release/convnext_t160_v1/training_history.csv               (v1 training log)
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
R = json.loads((ROOT / "reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json").read_text())
NEW, OLD = R["new_model"], R["original_model"]
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
L_NEW, L_OLD = "v1 rebuilt · ConvNeXt-Tiny @160 px", "v0 original · ResNet-50 @96 px"
NOTE_TEST = "Official STL-10 test set (8,000 images), both models on identical images, measured once after the model was frozen."

# Two themes. Series colours are the validated categorical slots 1-2 of the dataviz reference palette
# (light: blue #257de0 / orange #f47230; dark: #338ced / #e76624, validated against GitHub's #0d1117 surface).
THEMES = {
    "light": dict(bg="#ffffff", txt="#1f2328", txt2="#59636e", grid="#e8eaed", axis="#d1d9e0", conn="#c9ced4",
                  new="#257de0", old="#f47230", band="#f6f8fa",
                  seq=["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]),
    "dark": dict(bg="#0d1117", txt="#e6edf3", txt2="#9198a1", grid="#21262d", axis="#3d444d", conn="#3d444d",
                 new="#338ced", old="#e76624", band="#151b23",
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
    """Title, one-line subtitle and the series key, left-aligned above the plot area."""
    fig.text(0.012, top, title, fontsize=17, fontweight="bold", color=T["txt"], ha="left", va="top")
    fig.text(0.012, top - 0.062 * 6.5 / fig.get_figheight(), subtitle, fontsize=11.5, color=T["txt2"], ha="left", va="top")
    if legend:
        h = [Line2D([], [], marker="o", ls="", ms=10, color=T["old"], markeredgecolor=T["bg"], label=L_OLD),
             Line2D([], [], marker="o", ls="", ms=10, color=T["new"], markeredgecolor=T["bg"], label=L_NEW)]
        fig.legend(handles=h, loc="upper left", ncol=2, bbox_to_anchor=(0.004, top - 0.105 * 6.5 / fig.get_figheight()),
                   handletextpad=0.3, columnspacing=1.6, fontsize=11)


def footer(fig, note):
    fig.text(0.012, 0.012, note, fontsize=9.5, color=T["txt2"], ha="left", va="bottom")


def save(fig, name, theme):
    path = OUT / (f"{name}.png" if theme == "light" else f"{name}-dark.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path.name)


def dumbbell(ax, labels, old, new, xlim, fmt="{:.1f}", ci_old=None, ci_new=None, ms=95, sublabels=None):
    y = np.arange(len(labels))[::-1]
    for i, (yi, o, n) in enumerate(zip(y, old, new)):
        ax.plot([o, n], [yi, yi], color=T["conn"], lw=3, zorder=1, solid_capstyle="round")
        for ci, c in ((ci_old, T["old"]), (ci_new, T["new"])):
            if ci is not None:
                ax.plot(ci[i], [yi, yi], color=c, lw=6, alpha=0.35, zorder=2, solid_capstyle="round")
    ax.scatter(old, y, s=ms, color=T["old"], zorder=3, edgecolor=T["bg"], linewidth=2)
    ax.scatter(new, y, s=ms, color=T["new"], zorder=3, edgecolor=T["bg"], linewidth=2)
    for i, (yi, o, n) in enumerate(zip(y, old, new)):
        lo_v, hi_v = sorted((o, n))
        # anchor value labels outside the CI band so they never sit on it
        lo_x = min([lo_v] + [c[i][0] for c in (ci_old, ci_new) if c is not None])
        hi_x = max([hi_v] + [c[i][1] for c in (ci_old, ci_new) if c is not None])
        ax.annotate(fmt.format(lo_v), (lo_x, yi), xytext=(-11, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=10.5, color=T["txt2"])
        ax.annotate(fmt.format(hi_v), (hi_x, yi), xytext=(11, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=10.5, color=T["txt"], fontweight="bold")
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
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(False)
    return y


def delta_column(ax, y, old, new, x_axes=1.0, unit=" pp", header_txt="Change"):
    ax.text(x_axes, 1.0, header_txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color=T["txt2"])
    for yi, o, n in zip(y, old, new):
        ax.text(x_axes, yi, f"{n - o:+.1f}{unit}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=11, color=T["txt"], fontweight="bold")


# ---------------------------------------------------------------- 1. headline
def headline(theme):
    rows = [("STL-10 test set", "stl10_test", "8,000 images"),
            ("CIFAR-10, 9 shared classes", "cifar10_9class", "9,000 images, 32 px upscaled"),
            ("Caltech-101, shared classes", "caltech_inclass", "1,528 images"),
            ("Imagewoof dog breeds → dog", "imagewoof_dog", "3,929 images")]
    labels = [a for a, _, _ in rows] + ["Corrupted test images"]
    subs = [c for _, _, c in rows] + ["mean over 25 corruption types"]
    o = [OLD[k]["accuracy"] * 100 for _, k, _ in rows] + [OLD["robustness_test"]["_mean_corrupted_acc"] * 100]
    n = [NEW[k]["accuracy"] * 100 for _, k, _ in rows] + [NEW["robustness_test"]["_mean_corrupted_acc"] * 100]
    ci_o = [[v * 100 for v in OLD[k]["accuracy_ci95"]] for _, k, _ in rows] + [None]
    ci_n = [[v * 100 for v in NEW[k]["accuracy_ci95"]] for _, k, _ in rows] + [None]
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_axes([0.25, 0.16, 0.63, 0.58])
    ci_o = [c if c else [v, v] for c, v in zip(ci_o, o)]
    ci_n = [c if c else [v, v] for c, v in zip(ci_n, n)]
    y = dumbbell(ax, labels, o, n, xlim=(25, 104), ci_old=ci_o, ci_new=ci_n, sublabels=subs)
    delta_column(ax, y, o, n, x_axes=1.13)
    ax.set_xlabel("Top-1 accuracy (%)   ·   shaded band = 95% bootstrap CI")
    header(fig, "The rebuilt model is more accurate everywhere, most of all off STL-10",
           "Accuracy of the original and the rebuilt classifier on STL-10 and on three datasets neither model was trained on.")
    footer(fig, NOTE_TEST)
    save(fig, "01_headline_accuracy", theme)


# ---------------------------------------------------------------- 2. per class
def prf(cm):
    cm = np.array(cm, float)
    rec = np.diag(cm) / cm.sum(1)
    prec = np.diag(cm) / cm.sum(0)
    return rec * 100, prec * 100


def per_class(theme):
    ro, po = prf(OLD["stl10_test"]["confusion"])
    rn, pn = prf(NEW["stl10_test"]["confusion"])
    fig = plt.figure(figsize=(11, 6.6))
    ax1 = fig.add_axes([0.1, 0.14, 0.38, 0.6])
    ax2 = fig.add_axes([0.6, 0.14, 0.38, 0.6], sharey=ax1)
    dumbbell(ax1, CLASSES, ro, rn, xlim=(79, 102.5))
    dumbbell(ax2, CLASSES, po, pn, xlim=(79, 102.5))
    ax2.set_yticks(ax1.get_yticks(), CLASSES)
    for ax, t in ((ax1, "Recall: share of each class found"), (ax2, "Precision: share of predictions that are right")):
        ax.set_title(t, loc="left", fontsize=12, fontweight="bold", color=T["txt"], pad=10)
        ax.set_xticks([80, 85, 90, 95, 100])
    ax1.set_xlabel("recall (%)")
    ax2.set_xlabel("precision (%)")
    header(fig, "Every class improves; the old cat / dog / monkey weakness is gone",
           f"Per-class recall and precision on the STL-10 test set (800 images per class). Worst class: "
           f"v0 {CLASSES[int(np.argmin(ro))]} {ro.min():.1f}% → v1 {CLASSES[int(np.argmin(rn))]} {rn.min():.1f}% recall.")
    footer(fig, NOTE_TEST)
    save(fig, "02_per_class", theme)


# ---------------------------------------------------------------- 3. confusion
def confusion(theme):
    cmap = LinearSegmentedColormap.from_list("seq", T["seq"])
    mats = []
    for m in (OLD, NEW):
        cm = np.array(m["stl10_test"]["confusion"])
        off = cm.copy()
        np.fill_diagonal(off, 0)
        mats.append((cm, off))
    vmax = max(off.max() for _, off in mats)
    fig = plt.figure(figsize=(12, 6.9))
    axes = [fig.add_axes([0.075, 0.2, 0.38, 0.56]), fig.add_axes([0.565, 0.2, 0.38, 0.56])]
    for ax, (cm, off), name in zip(axes, mats, ("v0 original", "v1 rebuilt")):
        im = ax.imshow(off, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(10):
            for j in range(10):
                v = cm[i, j]
                if i == j:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=T["band"], edgecolor="none"))
                    ax.text(j, i, "✓", ha="center", va="center", fontsize=9, color=T["txt2"])
                elif v:
                    dark_cell = (v / vmax > 0.45) if theme == "light" else (v / vmax > 0.6)
                    ax.text(j, i, f"{v}", ha="center", va="center", fontsize=9.5,
                            color=(T["bg"] if theme == "light" else "#0d1117") if dark_cell else T["txt"])
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=10)
        ax.set_yticks(range(10), CLASSES, fontsize=10)
        ax.set_xticks(np.arange(-.5, 10), minor=True)
        ax.set_yticks(np.arange(-.5, 10), minor=True)
        ax.grid(which="minor", color=T["bg"], linewidth=2)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{name}:  {off.sum()} errors", loc="left", fontsize=13, fontweight="bold", color=T["txt"], pad=10)
    cax = fig.add_axes([0.958, 0.2, 0.012, 0.56])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9.5, colors=T["txt2"])
    cb.set_label("misclassified images", color=T["txt2"])
    e0, e1 = mats[0][1].sum(), mats[1][1].sum()
    header(fig, f"Errors fall from {e0} to {e1} out of 8,000 test images",
           "Confusion matrices with only the mistakes coloured (✓ = correct diagonal). Darker cell = more images confused.",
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
    ro, rn = OLD["robustness_test"], NEW["robustness_test"]
    labels, o, n, starts = [], [], [], []
    for g, items in GROUPS:
        starts.append((len(labels), len(items), g))
        for k, lab in items:
            labels.append(lab)
            o.append(ro[k]["acc"] * 100)
            n.append(rn[k]["acc"] * 100)
    N = len(labels)
    fig = plt.figure(figsize=(11, 13.5))
    ax = fig.add_axes([0.33, 0.07, 0.52, 0.82])
    y = dumbbell(ax, labels, o, n, xlim=(15, 104), ms=80)
    delta_column(ax, y, o, n, x_axes=1.25)
    for k, (start, cnt, g) in enumerate(starts):
        top = N - 1 - start + 0.5
        bot = top - cnt
        if k % 2 == 0:
            ax.axhspan(bot, top, color=T["band"], zorder=0, lw=0)
        ax.text(-0.55, (top + bot) / 2, g.upper().replace(" ", "\n", 1), transform=ax.get_yaxis_transform(), fontsize=9.5,
                fontweight="bold", color=T["txt2"], va="center", ha="left", linespacing=1.4)
    ax.set_ylim(-0.5, N - 0.5)
    ax.set_xlabel("Accuracy on the corrupted copy of the STL-10 test set (%)")
    header(fig, f"Robustness: mean accuracy under corruption {ro['_mean_corrupted_acc']*100:.1f}% → {rn['_mean_corrupted_acc']*100:.1f}%",
           f"25 corrupted copies of the test set. Clean accuracy for reference: v0 {ro['clean']['acc']*100:.1f}%, "
           f"v1 {rn['clean']['acc']*100:.1f}%. Upside-down images remain v1's weak spot.", top=0.99)
    footer(fig, NOTE_TEST)
    save(fig, "04_robustness_per_corruption", theme)


# ---------------------------------------------------------------- 5. severity curves
def severity(theme):
    ro, rn = OLD["robustness_test"], NEW["robustness_test"]
    panels = [
        ("Blur", "blur radius (px)", [(0, "clean"), (1, "blur_r1"), (2, "blur_r2")], False),
        ("Low resolution", "image side before upscaling (px)", [(96, "clean"), (48, "lowres_48"), (32, "lowres_32"), (24, "lowres_24")], True),
        ("Gaussian noise", "noise σ (0–255 scale)", [(0, "clean"), (10, "gauss_noise_s10"), (25, "gauss_noise_s25"), (50, "gauss_noise_s50")], False),
        ("Occlusion", "share of image hidden (%)", [(0, "clean"), (25, "occlusion_25pct"), (50, "occlusion_50pct")], False),
        ("Rotation", "angle (°)", [(0, "clean"), (15, "rotate_15"), (45, "rotate_45"), (90, "rotate_90"), (180, "rotate_180")], False),
        ("JPEG compression", "quality (lower = stronger)", [(100, "clean"), (30, "jpeg_q30"), (10, "jpeg_q10")], True),
    ]
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 3, left=0.065, right=0.975, bottom=0.13, top=0.76, hspace=0.62, wspace=0.16)
    for idx, (title, xl, pts, inv) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        x = [p[0] for p in pts]
        for r, c in ((ro, T["old"]), (rn, T["new"])):
            yv = [r[k]["acc"] * 100 for _, k in pts]
            ax.plot(x, yv, color=c, lw=2.5, marker="o", ms=8, markeredgecolor=T["bg"], markeredgewidth=2, zorder=3)
            ax.annotate(f"{yv[-1]:.0f}%", (x[-1], yv[-1]), xytext=(0, 10 if c == T["new"] else -16), textcoords="offset points",
                        fontsize=10, color=T["txt"], ha="center", fontweight="bold" if c == T["new"] else "normal")
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=T["txt"], pad=8)
        ax.set_xlabel(xl)
        ax.set_xticks(x)
        if inv:
            ax.invert_xaxis()
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", labelcolor=T["txt2"])
        if idx % 3:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("accuracy (%)")
    header(fig, "v1 degrades gracefully as corruptions get stronger",
           "Accuracy at each severity level; the first point of each line is the clean test set. Labels show the strongest level.")
    footer(fig, NOTE_TEST)
    save(fig, "05_degradation_curves", theme)


# ---------------------------------------------------------------- 6. calibration
def calibration(theme):
    fig = plt.figure(figsize=(12, 6.4))
    ax = fig.add_axes([0.2, 0.16, 0.28, 0.54])
    mets = [("Top-1 error", None), ("Expected calibration error", "ece"), ("Brier score", "brier"), ("Negative log-likelihood", "nll")]
    y = np.arange(len(mets))[::-1]
    h = 0.34
    for i, (lab, k) in enumerate(mets):
        vo = OLD["stl10_test"][k] if k else 1 - OLD["stl10_test"]["accuracy"]
        vn = NEW["stl10_test"][k] if k else 1 - NEW["stl10_test"]["accuracy"]
        ax.barh(y[i] + h / 2 + 0.03, vo, h, color=T["old"])
        ax.barh(y[i] - h / 2 - 0.03, vn, h, color=T["new"])
        ax.text(vo + 0.008, y[i] + h / 2 + 0.03, f"{vo:.3f}", va="center", fontsize=10, color=T["txt2"])
        ax.text(vn + 0.008, y[i] - h / 2 - 0.03, f"{vn:.3f}", va="center", fontsize=10, color=T["txt"], fontweight="bold")
    ax.set_yticks(y, [m[0] for m in mets])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.42)
    ax.set_title("Clean test set (lower is better)", loc="left", fontsize=12.5, fontweight="bold", color=T["txt"], pad=10)
    ax.set_xlabel("v1 probabilities are temperature-scaled (T = 0.567, fitted on validation data)")

    ax = fig.add_axes([0.56, 0.16, 0.42, 0.54])
    ro, rn = OLD["robustness_test"], NEW["robustness_test"]
    keys = [k for k in ro if not k.startswith("_")]
    ax.fill_between([0, 100], [0, 100], [100, 100], color=T["band"], zorder=0, lw=0)
    ax.plot([0, 100], [0, 100], color=T["txt2"], lw=1.2, ls=(0, (4, 3)))
    ax.text(97, 101.5, "over-confident", fontsize=9.5, color=T["txt2"], ha="right", va="bottom", style="italic")
    ax.text(60, 54, "confidence = accuracy", fontsize=9.5, color=T["txt2"], rotation=38, rotation_mode="anchor", ha="left")
    for r, c in ((ro, T["old"]), (rn, T["new"])):
        ax.scatter([r[k]["acc"] * 100 for k in keys], [r[k]["mean_conf"] * 100 for k in keys], s=70, color=c,
                   edgecolor=T["bg"], linewidth=1.8, zorder=3)
    for k, lab, off, m in (("blur_r2", "blur r=2 · 24 px", (-2, 12), ro),
                           ("occlusion_50pct", "50% occluded", (8, -12), ro), ("vflip", "vertical flip", (-10, 6), rn)):
        ax.annotate(lab, (m[k]["acc"] * 100, m[k]["mean_conf"] * 100), xytext=off, textcoords="offset points",
                    fontsize=9.5, color=T["txt2"], ha="right" if off[0] < 0 else "left")
    ax.set_xlim(15, 102)
    ax.set_ylim(15, 106)
    ax.set_xlabel("accuracy on the corrupted copy (%)")
    ax.set_ylabel("mean confidence (%)")
    ax.set_title("Under corruption (one dot per corruption type)", loc="left", fontsize=12.5,
                 fontweight="bold", color=T["txt"], pad=10)
    header(fig, "v1's confidence can be trusted; v0 stays ~80% sure while being wrong",
           "Probability quality on the clean test set (left) and on the 25 corrupted copies (right). Dots on the dashed line are perfectly calibrated.")
    footer(fig, NOTE_TEST)
    save(fig, "06_calibration_confidence", theme)


# ---------------------------------------------------------------- 7. OOD
def ood(theme):
    sets = [("caltech_ood_test", "Caltech-101, 1,400 images\nof unseen categories"), ("synthetic", "Synthetic: noise,\ntextures, blank images")]
    # v0 has no OOD head: max-softmax (MSP) is its natural detector. v1 ships the Mahalanobis detector.
    fig = plt.figure(figsize=(12, 5.6))
    axes = [fig.add_axes([0.2, 0.18, 0.33, 0.47]), fig.add_axes([0.64, 0.18, 0.33, 0.47])]
    for ax, metric, title, xl, xlim, fmt in (
            (axes[0], "auroc", "AUROC (higher is better)", "AUROC  (0.5 = chance)", (0.5, 1.07), "{:.3f}"),
            (axes[1], "fpr95", "Unknowns accepted, FPR@95 (lower is better)", "% of OOD images accepted", (0, 90), "{:.1f}%")):
        y = np.arange(len(sets))[::-1]
        h = 0.32
        for yi, (k, _) in zip(y, sets):
            vo = OLD["ood"][k]["msp"][metric]
            vn = NEW["ood"][k]["mahalanobis"][metric]
            if metric == "fpr95":
                vo, vn = vo * 100, vn * 100
            base = xlim[0]
            ax.barh(yi + h / 2 + 0.03, vo - base, h, left=base, color=T["old"])
            ax.barh(yi - h / 2 - 0.03, max(vn - base, 0.004 if metric == "auroc" else 0.4), h, left=base, color=T["new"])
            pad = 0.006 if metric == "auroc" else 1.0
            ax.text(vo + pad, yi + h / 2 + 0.03, fmt.format(vo), va="center", fontsize=10.5, color=T["txt2"])
            ax.text(max(vn, base) + pad + (0.4 if metric == "fpr95" else 0), yi - h / 2 - 0.03, fmt.format(vn),
                    va="center", fontsize=10.5, color=T["txt"], fontweight="bold")
        ax.set_yticks(y, [s[1] for s in sets] if ax is axes[0] else [""] * len(sets))
        for lab in ax.get_yticklabels():
            lab.set_linespacing(1.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xl)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=T["txt"], pad=10)
    header(fig, "v1 recognises images that belong to none of the ten classes",
           "Out-of-distribution detection. v0: max-softmax score (it has no unknown output). v1: shipped Mahalanobis detector.")
    footer(fig, "Same one-shot evaluation as the test results; the v1 abstention threshold was chosen on validation data only.")
    save(fig, "07_ood_detection", theme)


# ---------------------------------------------------------------- 8. training
def training(theme):
    h0 = json.loads((ROOT / "reports/baseline_original_history.json").read_text())
    rows = list(csv.DictReader(open(ROOT / "release/convnext_t160_v1/training_history.csv")))
    fig = plt.figure(figsize=(12, 5.8))
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.975, bottom=0.17, top=0.72, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    e0 = np.arange(1, len(h0["train_acc"]) + 1)
    ax.plot(e0, h0["train_acc"], color=T["old"], lw=2.2)
    ax.plot(e0, h0["test_acc"], color=T["old"], lw=2.2, ls=(0, (4, 2.5)))
    ax.text(e0[-1], h0["train_acc"][-1] + 2.5, "train", ha="right", va="bottom", fontsize=10, color=T["txt"])
    ax.text(e0[-1], h0["test_acc"][-1] - 4, "test (used to pick the checkpoint)", ha="right", va="top", fontsize=10, color=T["txt"])
    ax.set_title(f"v0 original: {len(e0)} epochs, checkpoint chosen on the test set", loc="left", fontsize=12,
                 fontweight="bold", color=T["txt"], pad=10)
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
    e1 = np.array([int(r["epoch"]) + 1 for r in rows])
    tr = [float(r["train_acc"]) * 100 for r in rows]
    va = [float(r["val_acc"]) * 100 for r in rows]
    ax2.axvspan(0.5, 2.5, color=T["band"], zorder=0, lw=0)
    ax2.text(1.5, 4, "head\nwarm-up", ha="center", fontsize=9.5, color=T["txt2"])
    ax2.plot(e1, tr, color=T["new"], lw=2.2)
    ax2.plot(e1, va, color=T["new"], lw=2.2, ls=(0, (4, 2.5)))
    ax2.text(e1[-1], va[-1] + 2.5, "validation (500 held-out images)", ha="right", va="bottom", fontsize=10, color=T["txt"])
    ax2.text(e1[-1], min(tr[-8:]) - 6, "train (on MixUp / erased images)", ha="right", va="top", fontsize=10, color=T["txt"])
    ax2.set_title(f"v1 rebuilt: {len(e1)} epochs, early stopping on validation", loc="left", fontsize=12,
                  fontweight="bold", color=T["txt"], pad=10)
    ax2.set_xlabel("epoch")
    ax2.tick_params(axis="y", labelleft=False)
    ax2.grid(axis="x", visible=False)
    header(fig, "Training: a clean protocol instead of test-set selection",
           "Solid line = train accuracy, dashed = held-out accuracy. Train accuracy is not comparable across panels (v1 trains on mixed images).",
           legend=False)
    footer(fig, "Sources: reports/baseline_original_history.json, release/convnext_t160_v1/training_history.csv.")
    save(fig, "08_training_curves", theme)


if __name__ == "__main__":
    for th in ("light", "dark"):
        set_theme(th)
        for f in (headline, per_class, confusion, robustness, severity, calibration, ood, training):
            f(th)
