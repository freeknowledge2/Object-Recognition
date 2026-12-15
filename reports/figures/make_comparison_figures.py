"""Before/after comparison figures: original model (v0) vs rebuilt model (v1).

Every plotted number is read from measured result files in this repository:
  reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json  (one-shot official test, both models, same images)
  reports/baseline_original_history.json                      (v0 training log, from the original audit)
  release/convnext_t160_v1/training_history.csv               (v1 training log)
OOD numbers are copied from release/convnext_t160_v1/evaluation_report.md (Phase 7, measured).
No test data is re-read; this script only plots.

Usage:  python reports/figures/make_comparison_figures.py
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
R = json.loads((ROOT / "reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json").read_text())
NEW, OLD = R["new_model"], R["original_model"]
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]

C_NEW, C_OLD = "#257de0", "#f47230"          # validated categorical slots 1 and 2
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
L_NEW, L_OLD = "Rebuilt v1 (ConvNeXt-T @160)", "Original v0 (ResNet-50 @96)"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TXT,
    "axes.labelcolor": TXT2, "axes.edgecolor": "#bbbbbb", "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11,
})
SRC = "Source: reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json (official STL-10 test, 8000 images, measured once)"


def legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", ls="", ms=8, color=C_OLD, label=L_OLD),
            Line2D([], [], marker="o", ls="", ms=8, color=C_NEW, label=L_NEW)]


def finish(fig, name, source=SRC):
    fig.text(0.01, -0.02, source, fontsize=7.5, color=TXT2, ha="left", va="top")
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def dumbbell(ax, labels, old, new, xlim=(0, 100), fmt="{:.1f}"):
    y = np.arange(len(labels))[::-1]
    for yi, o, n in zip(y, old, new):
        ax.plot([o, n], [yi, yi], color="#c8c8c8", lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(old, y, s=60, color=C_OLD, zorder=3, edgecolor="white", linewidth=1.5)
    ax.scatter(new, y, s=60, color=C_NEW, zorder=3, edgecolor="white", linewidth=1.5)
    for yi, o, n in zip(y, old, new):
        lo, hi = (o, n) if o <= n else (n, o)
        ax.annotate(fmt.format(o if o <= n else n), (lo, yi), xytext=(-7, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=TXT2)
        ax.annotate(fmt.format(n if o <= n else o), (hi, yi), xytext=(7, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=TXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


# 1. Headline -----------------------------------------------------------------
def headline():
    rows = [("STL-10 test accuracy", "stl10_test"), ("CIFAR-10, 9 mapped classes\n(32 px, upscaled)", "cifar10_9class"),
            ("Caltech-101, in-class images", "caltech_inclass"), ("Imagewoof dog breeds → dog", "imagewoof_dog")]
    labels = [r[0] for r in rows] + ["Mean accuracy over\n25 corrupted test copies"]
    o = [OLD[k]["accuracy"] * 100 for _, k in rows] + [OLD["robustness_test"]["_mean_corrupted_acc"] * 100]
    n = [NEW[k]["accuracy"] * 100 for _, k in rows] + [NEW["robustness_test"]["_mean_corrupted_acc"] * 100]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    dumbbell(ax, labels, o, n, xlim=(20, 108))
    # 95% bootstrap CIs
    y = np.arange(len(labels))[::-1]
    for yi, (_, k) in zip(y, rows):
        for m, c in ((OLD, C_OLD), (NEW, C_NEW)):
            lo, hi = (v * 100 for v in m[k]["accuracy_ci95"])
            ax.plot([lo, hi], [yi + 0.22, yi + 0.22], color=c, lw=1.5)
    ax.set_xlabel("Accuracy (%)  ·  thin bars above the dots = 95% bootstrap CI")
    ax.set_title("Accuracy: original vs rebuilt model", loc="left")
    ax.legend(handles=legend_handles(), loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2, fontsize=8.5)
    ax.set_title("Accuracy: original vs rebuilt model", loc="left", pad=36)
    finish(fig, "01_headline_accuracy.png")


# 2. Per-class ----------------------------------------------------------------
def per_class():
    def prf(cm):
        cm = np.array(cm, float)
        rec = np.diag(cm) / cm.sum(1)
        prec = np.diag(cm) / cm.sum(0)
        return rec * 100, prec * 100, 2 * rec * prec / (rec + prec) * 100
    ro, po, fo = prf(OLD["stl10_test"]["confusion"])
    rn, pn, fn = prf(NEW["stl10_test"]["confusion"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    dumbbell(axes[0], CLASSES, ro, rn, xlim=(78, 103))
    axes[0].set_title("Recall per class (%)", loc="left")
    dumbbell(axes[1], CLASSES, po, pn, xlim=(78, 103))
    axes[1].set_title("Precision per class (%)", loc="left")
    fig.legend(handles=legend_handles(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05), fontsize=9)
    finish(fig, "02_per_class.png")
    return dict(old=dict(recall=ro, precision=po, f1=fo), new=dict(recall=rn, precision=pn, f1=fn))


# 3. Confusion matrices -------------------------------------------------------
def confusion():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    vmax = 0
    mats = []
    for m in (OLD, NEW):
        cm = np.array(m["stl10_test"]["confusion"])
        off = cm.copy(); np.fill_diagonal(off, 0)
        mats.append((cm, off)); vmax = max(vmax, off.max())
    for ax, (cm, off), title in zip(axes, mats, ("Original v0", "Rebuilt v1")):
        im = ax.imshow(off, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(10):
            for j in range(10):
                v = cm[i, j]
                if i == j:
                    ax.text(j, i, f"{v}", ha="center", va="center", fontsize=7.5, color=TXT2, style="italic")
                elif v:
                    ax.text(j, i, f"{v}", ha="center", va="center", fontsize=8,
                            color="white" if v > vmax * 0.55 else TXT)
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASSES)
        ax.grid(False); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        errs = off.sum()
        ax.set_title(f"{title}: {errs} errors / 8000", loc="left")
        for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Misclassified images (off-diagonal); diagonal = correct, in grey italics")
    finish(fig, "03_confusion_matrices.png")


# 4. Robustness per corruption -----------------------------------------------
GROUPS = [
    ("Noise", [("gauss_noise_s10", "Gaussian noise σ=10"), ("gauss_noise_s25", "Gaussian noise σ=25"), ("gauss_noise_s50", "Gaussian noise σ=50"),
               ("jpeg_q30", "JPEG q=30"), ("jpeg_q10", "JPEG q=10")]),
    ("Blur", [("blur_r1", "Gaussian blur r=1"), ("blur_r2", "Gaussian blur r=2")]),
    ("Low resolution", [("lowres_48", "Down-sampled to 48 px"), ("lowres_32", "Down-sampled to 32 px"), ("lowres_24", "Down-sampled to 24 px")]),
    ("Occlusion / crop", [("occlusion_25pct", "25% occluded"), ("occlusion_50pct", "50% occluded"), ("center_crop_zoom_60pct", "Centre-crop zoom 60%")]),
    ("Geometry", [("hflip", "Horizontal flip"), ("rotate_15", "Rotate 15°"), ("rotate_45", "Rotate 45°"), ("rotate_90", "Rotate 90°"),
                  ("rotate_180", "Rotate 180°"), ("vflip", "Vertical flip")]),
    ("Lighting / colour", [("dark_b0.4", "Darker ×0.4"), ("dark_b0.2", "Darker ×0.2"), ("bright_b1.8", "Brighter ×1.8"),
                           ("low_contrast_0.3", "Low contrast 0.3"), ("underexposed_gamma2.5", "Under-exposed γ=2.5"), ("grayscale", "Greyscale")]),
]


def robustness():
    ro, rn = OLD["robustness_test"], NEW["robustness_test"]
    labels, o, n, seps = [], [], [], []
    for g, items in GROUPS:
        seps.append((len(labels), g))
        for k, lab in items:
            labels.append(lab); o.append(ro[k]["acc"] * 100); n.append(rn[k]["acc"] * 100)
    fig, ax = plt.subplots(figsize=(9, 10))
    dumbbell(ax, labels, o, n, xlim=(10, 108))
    N = len(labels)
    for start, g in seps:
        yy = N - 1 - start + 0.55
        if start: ax.axhline(yy, color="#bbbbbb", lw=0.8)
        ax.text(10.5, yy - 0.08, g.upper(), fontsize=7.5, color=TXT2, va="top", fontweight="bold")
    ax.axvline(ro["clean"]["acc"] * 100, color=C_OLD, ls=":", lw=1)
    ax.axvline(rn["clean"]["acc"] * 100, color=C_NEW, ls=":", lw=1)
    ax.set_xlabel("Accuracy on the corrupted STL-10 test set (%)  ·  dotted lines = clean accuracy")
    ax.set_title(f"Robustness to 25 corruptions  (mean: {ro['_mean_corrupted_acc']*100:.1f}% → {rn['_mean_corrupted_acc']*100:.1f}%)", loc="left")
    ax.legend(handles=legend_handles(), loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=8.5)
    finish(fig, "04_robustness_per_corruption.png")


# 5. Degradation curves -------------------------------------------------------
def severity():
    ro, rn = OLD["robustness_test"], NEW["robustness_test"]
    panels = [
        ("Blur", "blur radius (px)", [(0, "clean"), (1, "blur_r1"), (2, "blur_r2")]),
        ("Low resolution", "image side before upscaling (px)", [(96, "clean"), (48, "lowres_48"), (32, "lowres_32"), (24, "lowres_24")]),
        ("Gaussian noise", "noise σ (0–255 scale)", [(0, "clean"), (10, "gauss_noise_s10"), (25, "gauss_noise_s25"), (50, "gauss_noise_s50")]),
        ("Occlusion", "share of image occluded (%)", [(0, "clean"), (25, "occlusion_25pct"), (50, "occlusion_50pct")]),
        ("Rotation", "rotation angle (°)", [(0, "clean"), (15, "rotate_15"), (45, "rotate_45"), (90, "rotate_90"), (180, "rotate_180")]),
        ("JPEG compression", "JPEG quality (lower = worse)", [(100, "clean"), (30, "jpeg_q30"), (10, "jpeg_q10")]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharey=True)
    for ax, (title, xl, pts) in zip(axes.flat, panels):
        x = [p[0] for p in pts]
        for r, c, lab in ((ro, C_OLD, "v0"), (rn, C_NEW, "v1")):
            y = [r[k]["acc"] * 100 for _, k in pts]
            ax.plot(x, y, color=c, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.2)
            ax.annotate(f"{y[-1]:.0f}%", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=TXT, va="center")
        ax.set_title(title, loc="left"); ax.set_xlabel(xl, fontsize=8.5)
        ax.set_xticks(x)
        if title in ("Low resolution", "JPEG compression"): ax.invert_xaxis()
        ax.set_ylim(0, 105)
    for ax in axes[:, 0]: ax.set_ylabel("Accuracy (%)")
    fig.legend(handles=legend_handles(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=9)
    fig.suptitle("Accuracy as corruption gets stronger (first point = clean test set)", x=0.01, ha="left", y=1.05, fontweight="bold")
    fig.tight_layout()
    finish(fig, "05_degradation_curves.png")


# 6. Calibration and confidence ----------------------------------------------
def calibration():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    mets = [("NLL", "nll"), ("ECE", "ece"), ("Brier score", "brier"), ("Top-1 error", None)]
    y = np.arange(len(mets))[::-1]; h = 0.36
    for i, (lab, k) in enumerate(mets):
        vo = OLD["stl10_test"][k] if k else 1 - OLD["stl10_test"]["accuracy"]
        vn = NEW["stl10_test"][k] if k else 1 - NEW["stl10_test"]["accuracy"]
        ax.barh(y[i] + h / 2 + 0.02, vo, h, color=C_OLD)
        ax.barh(y[i] - h / 2 - 0.02, vn, h, color=C_NEW)
        ax.text(vo + 0.006, y[i] + h / 2, f"{vo:.3f}", va="center", fontsize=8, color=TXT)
        ax.text(vn + 0.006, y[i] - h / 2, f"{vn:.3f}", va="center", fontsize=8, color=TXT)
    ax.set_yticks(y, [m[0] for m in mets]); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.43)
    ax.set_title("Probability quality on the clean test set (lower is better)", loc="left")
    ax.set_xlabel("v1 is temperature-scaled (T = 0.567, fitted on validation only)", fontsize=8.5)

    ax = axes[1]
    ro, rn = OLD["robustness_test"], NEW["robustness_test"]
    keys = [k for k in ro if not k.startswith("_")]
    ax.plot([0, 100], [0, 100], color="#999999", lw=1, ls="--")
    ax.text(28, 25, "perfectly calibrated\n(confidence = accuracy)", fontsize=7.5, color=TXT2, rotation=0)
    for r, c in ((ro, C_OLD), (rn, C_NEW)):
        ax.scatter([r[k]["acc"] * 100 for k in keys], [r[k]["mean_conf"] * 100 for k in keys], s=55, color=c,
                   edgecolor="white", linewidth=1.5, zorder=3)
    for k, lab, off in (("blur_r2", "blur r=2", (6, -12)), ("lowres_24", "24 px", (-4, 8)), ("gauss_noise_s50", "noise σ=50", (6, 4)),
                        ("occlusion_50pct", "50% occl.", (6, -10)), ("vflip", "v-flip / 180°", (-62, -4))):
        ax.annotate(lab, (rn[k]["acc"] * 100 if k == "vflip" else ro[k]["acc"] * 100,
                          rn[k]["mean_conf"] * 100 if k == "vflip" else ro[k]["mean_conf"] * 100),
                    xytext=off, textcoords="offset points", fontsize=7.5, color=TXT2)
    ax.set_xlim(15, 102); ax.set_ylim(15, 102)
    ax.set_xlabel("Accuracy on the corrupted copy (%)"); ax.set_ylabel("Mean top-1 confidence (%)")
    ax.set_title("Over-confidence under corruption (one dot per corruption)", loc="left")
    ax.legend(handles=legend_handles(), loc="lower right", fontsize=8.5)
    fig.tight_layout()
    finish(fig, "06_calibration_confidence.png")


# 7. OOD detection ------------------------------------------------------------
def ood():
    # Measured in Phase 7, copied from release/convnext_t160_v1/evaluation_report.md
    sets = ["Caltech-101 OOD_TEST\n(1400 images, unseen categories)", "Synthetic OOD\n(noise, textures, blank)"]
    au = {"v0 · max softmax": (0.695, 0.804), "v0 · energy": (0.688, 0.821),
          "v1 · max softmax": (0.995, 0.999), "v1 · energy": (0.998, 1.000), "v1 · Mahalanobis (shipped)": (0.999, 0.970)}
    fpr = {"v0 · max softmax": (64.6, 75.3), "v0 · energy": (61.6, 74.3),
           "v1 · max softmax": (1.7, 0.0), "v1 · energy": (1.1, 0.0), "v1 · Mahalanobis (shipped)": (0.0, 0.3)}
    shade = {"v0 · max softmax": C_OLD, "v0 · energy": "#f9a77d", "v1 · max softmax": "#84b9f3",
             "v1 · energy": "#519ced", "v1 · Mahalanobis (shipped)": "#1757ac"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for ax, data, title, xl, lim in ((axes[0], au, "AUROC (higher is better)", "AUROC", (0.5, 1.06)),
                                     (axes[1], fpr, "FPR at 95% TPR (lower is better)", "% of OOD images accepted", (0, 88))):
        names = list(data); h = 0.15
        for si in range(2):
            for i, nm in enumerate(names):
                yy = (1 - si) + (2 - i) * (h + 0.02)
                v = data[nm][si]
                ax.barh(yy, v - (lim[0] if xl == "AUROC" else 0), h, left=lim[0] if xl == "AUROC" else 0, color=shade[nm],
                        label=nm if si == 0 else None)
                ax.text(v + (0.005 if xl == "AUROC" else 0.8), yy, f"{v:.3f}" if xl == "AUROC" else f"{v:.1f}%",
                        va="center", fontsize=7.5, color=TXT)
        ax.set_yticks([1, 0], sets); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
        ax.set_xlim(*lim); ax.set_title(title, loc="left"); ax.set_xlabel(xl)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, fontsize=8)
    finish(fig, "07_ood_detection.png",
           "Source: release/convnext_t160_v1/evaluation_report.md (Phase 7, measured; threshold chosen on validation data only)")


# 8. Training curves ----------------------------------------------------------
def training():
    h0 = json.loads((ROOT / "reports/baseline_original_history.json").read_text())
    rows = list(csv.DictReader(open(ROOT / "release/convnext_t160_v1/training_history.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    ax = axes[0]
    e0 = np.arange(1, len(h0["train_acc"]) + 1)
    ax.plot(e0, h0["train_acc"], color=C_OLD, lw=2, label="train accuracy")
    ax.plot(e0, h0["test_acc"], color=C_OLD, lw=2, ls="--", label="test accuracy (used for checkpoint selection)")
    ax.set_title(f"Original v0: {len(e0)} epochs, selected on test set", loc="left")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.legend(loc="lower right", fontsize=8)
    ax.annotate(f"train {h0['train_acc'][-1]:.1f}% vs test {h0['test_acc'][-1]:.1f}%\n→ large generalisation gap",
                (len(e0), h0["test_acc"][-1]), xytext=(-150, -60), textcoords="offset points", fontsize=8, color=TXT2,
                arrowprops=dict(arrowstyle="-", color="#999999"))
    ax = axes[1]
    e1 = np.array([int(r["epoch"]) + 1 for r in rows])
    ax.plot(e1, [float(r["train_acc"]) * 100 for r in rows], color=C_NEW, lw=2,
            label="train accuracy (with MixUp + erasing, so it stays low)")
    ax.plot(e1, [float(r["val_acc"]) * 100 for r in rows], color=C_NEW, lw=2, ls="--", label="validation accuracy (500 held-out train images)")
    ax.axvspan(0.5, 2.5, color="#f2f2f2", zorder=0); ax.text(1.5, 5, "head\nwarm-up", ha="center", fontsize=7.5, color=TXT2)
    ax.set_title(f"Rebuilt v1: {len(e1)} epochs, early stop on val", loc="left")
    ax.set_xlabel("Epoch"); ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(0, 102)
    finish(fig, "08_training_curves.png",
           "Sources: reports/baseline_original_history.json, release/convnext_t160_v1/training_history.csv. "
           "Train accuracy is not comparable across panels (v1 trains on mixed/erased images).")


if __name__ == "__main__":
    headline(); per_class(); confusion(); robustness(); severity(); calibration(); ood(); training()
