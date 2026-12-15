"""Sample predictions of the v2 model (README gallery). Inference only, after the one-shot test.

Picks a fixed random sample (seed 0) of STL-10 test images and Open Images test crops, plus two synthetic
out-of-distribution images, and runs release.predict.Predictor on them. Printed under each image: the model's
answer, its calibrated probability (or "unknown" when it abstains) and the true label.

  python reports/figures_v2/make_sample_predictions.py --model-dir <v2 release dir> --stl <stl10 dir> --oi <OI crops root>
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from release.predict import Predictor
from datasets import stl10, openimages

ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", required=True); ap.add_argument("--stl", required=True)
ap.add_argument("--oi", required=True); a = ap.parse_args()
rng = np.random.default_rng(0); C = stl10.CLASSES
X, y = stl10.load_raw(a.stl, "test")
idx = rng.choice(len(X), 9, replace=False)
items = [(Image.fromarray(X[i]), C[y[i]], "STL-10") for i in idx]
paths, ys = openimages.list_split(a.oi, "test", allow_test=True)
for i in rng.choice(len(paths), 9, replace=False):
    items.append((Image.open(paths[i]).convert("RGB"), C[ys[i]], "Open Images"))
noise = Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8))
items += [(noise, "none (noise)", "synthetic")]
P = Predictor(a.model_dir)
res = P([im for im, _, _ in items])
fig, axs = plt.subplots(2, 10, figsize=(16, 4.3))
for ax, (im, true, src), r in zip(axs.flat, items, res):
    ax.imshow(im.resize((128, 128))); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ans = "unknown" if r["abstain"] else f"{r['class']} {100 * r['probability']:.1f}%"
    ok = (r["abstain"] and true.startswith("none")) or (not r["abstain"] and r["class"] == true)
    ax.set_title(f"{ans}\ntrue: {true}", fontsize=8.5, color="#191919" if ok else "#c0392b", pad=3)
    ax.set_xlabel(src, fontsize=7, color="#666666", labelpad=2)
axs.flat[-1].axis("off")
fig.suptitle("v2 predictions on held-out test images (fixed random sample, seed 0)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(h_pad=1.5); fig.savefig(Path(__file__).parent / "12_sample_predictions.png", dpi=130, facecolor="white", bbox_inches="tight")
print(sum(1 for (im, t, s), r in zip(items, res) if (not r["abstain"] and r["class"] == t) or (r["abstain"] and t.startswith("none"))), "/", len(items), "correct")
