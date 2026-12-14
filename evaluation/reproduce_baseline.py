"""Phase 0 completion check: re-evaluate the ORIGINAL checkpoint (checkpoints/baseline_original.pt, a
byte-identical copy of best_model_STL10.pt) with its ORIGINAL preprocessing on the official STL-10 test.
This model was already selected on the test set by its author, so re-running it is not a new selection
event; it only proves the evaluation code reproduces the known number (91.9625%).

  python -m evaluation.reproduce_baseline --data /data/stl10
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from datasets import stl10
from datasets.loaders import ArrayDataset
from datasets.transforms import eval_transform
from models.legacy import SmartModel, LEGACY_PREPROCESS
from evaluation.classification import predict, softmax, metrics

ORIG_SHA = "f49f430482d09bf778a3bac05e8bc5106ab8e145213abd860add4b08aa76db21"
CKPT = stl10.REPO_ROOT / "checkpoints" / "baseline_original.pt"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    a = ap.parse_args()
    sha = hashlib.sha256(CKPT.read_bytes()).hexdigest(); assert sha == ORIG_SHA, f"checkpoint changed: {sha}"
    m = SmartModel(); m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["model"]); m.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m.to(dev)
    p = LEGACY_PREPROCESS; tf = eval_transform(96, p["mean"], p["std"], "squash")
    X, y = stl10.load_split(a.data, a.split, allow_test=(a.split == "test"))
    m.features = lambda x: x  # predict() without features
    L, Y = predict(m, DataLoader(ArrayDataset(X, y, tf), 256, num_workers=4), dev, amp=False)
    r = metrics(softmax(L), Y); r["checkpoint_sha256"] = sha; r["split"] = a.split
    if a.split != "test":
        r["warning"] = "original model was trained on all 5000 labelled images: val/train scores are NOT held-out"
    out = stl10.REPO_ROOT / "reports" / f"baseline_original_{a.split}.json"; out.write_text(json.dumps(r, indent=1))
    print(a.split, "accuracy", r["accuracy"], r["accuracy_ci95"], "macroF1", r["macro_f1"], "ECE", r["ece"])
