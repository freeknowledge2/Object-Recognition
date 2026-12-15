"""Phase 8 — build the deployment package from the frozen manifest (validation/train data only, no test access).

  python -m release.build_release --manifest reports/frozen/<id>.json --ckpt <full best.pt> --data <stl10 dir> --out <dir>

Writes: best_model.pt (weights only), ood_stats.npz (Mahalanobis class means + shared precision, fitted on the 4500
train images), model_config.yaml, class_mapping.json, preprocessing.json, training_config.yaml, training_history.csv,
and checks that the val accuracy / Mahalanobis threshold recorded at freeze time are reproduced.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np, torch, yaml
from torch.utils.data import DataLoader
from datasets import stl10
from datasets.loaders import ArrayDataset
from datasets.transforms import eval_transform
from models.factory import build_model, IMAGENET_MEAN, IMAGENET_STD
from evaluation.classification import predict, softmax, metrics
from evaluation import ood


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(a.manifest).read_text())
    if sha(a.ckpt) != man["checkpoint_sha256"]: raise SystemExit("checkpoint hash differs from frozen manifest")
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = s["config"]
    torch.save(s["model"], out / "best_model.pt")
    size, mode = cfg["data"]["img_size"], cfg["data"].get("eval_mode", "resize_crop")
    model_cfg = {"arch": cfg["model"]["arch"], "head": cfg["model"].get("head", "linear"), "num_classes": 10,
                 "dropout": cfg["model"].get("dropout", 0.2), "img_size": size, "params_M": None,
                 "manifest_id": man["id"], "weights_sha256": sha(out / "best_model.pt"),
                 "temperature": man["temperature"], "abstention": {"score": man["ood_score"], "threshold": man["ood_threshold"],
                 "rule": man["threshold_rule"], "stats_file": "ood_stats.npz"}}
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(s["model"]); m.eval()
    model_cfg["params_M"] = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)
    (out / "model_config.yaml").write_text(yaml.safe_dump(model_cfg, sort_keys=False))
    (out / "class_mapping.json").write_text(json.dumps({str(i): c for i, c in enumerate(stl10.CLASSES)}, indent=1))
    (out / "preprocessing.json").write_text(json.dumps({
        "input": "RGB image, any size", "resize": {"shorter_side": size, "interpolation": "bicubic"},
        "center_crop": size, "to_tensor": "uint8 [0,255] -> float [0,1]", "normalize": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "note": "aspect-preserving (the original model squashed to 96x96 with STL-10 statistics)"}, indent=1))
    (out / "training_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    hist = s["history"]
    with open(out / "training_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys())); w.writeheader(); w.writerows(hist)
    tf = eval_transform(size, IMAGENET_MEAN, IMAGENET_STD, mode)
    mk = lambda X, y: DataLoader(ArrayDataset(X, y, tf), 64, num_workers=a.workers)
    Xtr, ytr = stl10.load_split(a.data, "train"); Xva, yva = stl10.load_split(a.data, "val")
    _, _, Ftr = predict(m, mk(Xtr, ytr), torch.device("cpu"), return_features=True)
    maha = ood.Mahalanobis().fit(Ftr, ytr)
    np.savez_compressed(out / "ood_stats.npz", mu=maha.mu.astype(np.float32), P=maha.P.astype(np.float32))
    Lva, Yva, Fva = predict(m, mk(Xva, yva), torch.device("cpu"), return_features=True)
    mv = metrics(softmax(Lva, man["temperature"]), Yva, n_boot=0); sv = maha.score(Fva)
    check = {"val_accuracy": mv["accuracy"], "val_accuracy_at_freeze": man["val_summary"]["accuracy"],
             "val_coverage_at_threshold": float((sv >= man["ood_threshold"]).mean()), "expected_coverage": 0.95}
    (out / "release_check.json").write_text(json.dumps(check, indent=1)); print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
