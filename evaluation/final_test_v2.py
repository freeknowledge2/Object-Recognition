"""Final, one-shot evaluation for the dataset-v2 model, side by side with its two predecessors.

Evaluates on IDENTICAL test data and code:
  * original  — checkpoints/baseline_original.pt with its own legacy preprocessing (96 px squash)
  * v1        — release convnext_t160_degr_mixup_re_s42_v1 (frozen manifest reports/frozen/<v1>.json)
  * v2        — the new frozen manifest given with --manifest
Test sets: official STL-10 test (8000) + its 25 corruptions, CIFAR-10 (9 classes), Caltech in-class, Imagewoof,
OOD (Caltech OOD_TEST half, synthetic), and the sealed Open Images test crops (datasets/openimages.py).

Policy: refuses to run twice for the same v2 manifest id; checks every checkpoint hash; appends to
reports/test_access_log.jsonl. Original and v1 were frozen and tested before, so re-scoring them is not a selection
event; for v2 this is the first and only test-set access.

  python -m evaluation.final_test_v2 --manifest reports/frozen/<v2>.json --v1-run <dir with v1 best.pt> \
      --data $STL --ext $EXT --oi $OI --out /kaggle/working/out
"""
from __future__ import annotations
import argparse, datetime, hashlib, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from datasets import stl10, external, openimages
from datasets.loaders import PathDataset
from datasets.transforms import eval_transform
from models.factory import build_model, IMAGENET_MEAN, IMAGENET_STD
from models.legacy import SmartModel, LEGACY_PREPROCESS
from training import checkpoint as ck
from evaluation.classification import predict, softmax, metrics
from evaluation import ood
from evaluation.final_test import evaluate_model, _log, LOG
from training.validate import load_run

V1_MANIFEST = stl10.REPO_ROOT / "reports" / "frozen" / "convnext_t160_degr_mixup_re_s42_v1.json"


def _sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def oi_test(model, tf, dev, oi_root, T=1.0):
    paths, ys = openimages.list_split(oi_root, "test", allow_test=True)
    L, Y = predict(model, DataLoader(PathDataset(paths, ys, tf), 128, num_workers=4, pin_memory=True), dev)
    m = metrics(softmax(L, T), Y, n_boot=1000)
    m["balanced_accuracy"] = float(np.mean([v["recall"] for v in m["per_class"].values()]))
    rng = np.random.default_rng(0); pred = L.argmax(1); rec = lambda idx: np.mean([np.mean(pred[idx][Y[idx] == c] == c) for c in range(10)])
    boot = [rec(rng.integers(0, len(Y), len(Y))) for _ in range(500)]
    m["balanced_accuracy_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return m


def load_frozen(man, run_dir, dev):
    ck_path = Path(run_dir) / "best.pt"; sha = _sha(ck_path)
    if sha != man["checkpoint_sha256"]: raise SystemExit(f"{man['id']}: checkpoint hash differs from frozen manifest")
    m, cfg, _ = load_run(run_dir, dev)
    tf = eval_transform(cfg["data"]["img_size"], IMAGENET_MEAN, IMAGENET_STD, cfg["data"].get("eval_mode", "resize_crop"))
    maha = None
    if man.get("ood_score") == "mahalanobis":
        Xtr, ytr = stl10.load_split(args.data, "train")
        from datasets.loaders import ArrayDataset
        _, _, F = predict(m, DataLoader(ArrayDataset(Xtr, ytr, tf), 128, num_workers=4), dev, return_features=True)
        maha = ood.Mahalanobis().fit(F, ytr)
    return m, tf, maha, sha


def main():
    global args
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--v1-run", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--ext", required=True); ap.add_argument("--oi", required=True)
    ap.add_argument("--out", default=None); args = a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text()); man1 = json.loads(V1_MANIFEST.read_text())
    done = [json.loads(l) for l in LOG.read_text().splitlines()] if LOG.exists() else []
    if any(d.get("manifest_id") == man["id"] and d.get("status") == "completed" for d in done):
        raise SystemExit(f"manifest {man['id']} was already evaluated on the test set — one-shot policy")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for n in ("cifar10", "caltech101", "imagewoof"): external.download(n, a.ext)
    m2, tf2, maha2, sha2 = load_frozen(man, man["run_dir"], dev)
    m1, tf1, maha1, sha1 = load_frozen(man1, a.v1_run, dev)
    _log({"time": datetime.datetime.utcnow().isoformat() + "Z", "manifest_id": man["id"], "status": "started", "sha": sha2,
          "also_scored": {man1["id"]: sha1, "original": "checkpoints/baseline_original.pt"}, "sets": "stl10_test+externals+openimages_test"})
    from evaluation.reproduce_baseline import ORIG_SHA, CKPT
    if _sha(CKPT) != ORIG_SHA: raise SystemExit("original checkpoint hash differs")
    om = SmartModel(); om.load_state_dict(torch.load(stl10.REPO_ROOT / "checkpoints/baseline_original.pt", map_location="cpu", weights_only=False)["model"])
    om.to(dev).eval(); om.features = lambda x: x; p = LEGACY_PREPROCESS; tf0 = eval_transform(96, p["mean"], p["std"], "squash")
    rep = {"manifest": man, "v1_manifest_id": man1["id"], "models": {}}
    for name, (m, tf, T, maha, thr, score) in {
            "original": (om, tf0, 1.0, None, None, "msp"),
            "v1": (m1, tf1, man1.get("temperature", 1.0), maha1, man1.get("ood_threshold"), man1.get("ood_score", "msp")),
            "v2": (m2, tf2, man.get("temperature", 1.0), maha2, man.get("ood_threshold"), man.get("ood_score", "msp"))}.items():
        r = evaluate_model(m, tf, dev, a.data, a.ext, T, maha, thr, score)
        r["openimages_test"] = oi_test(m, tf, dev, a.oi, T)
        rep["models"][name] = r
        print(name, "STL-10 test", r["stl10_test"]["accuracy"], "OI test bal.acc", r["openimages_test"]["balanced_accuracy"],
              "corrupted", r["robustness_test"]["_mean_corrupted_acc"], flush=True)
    out = stl10.REPO_ROOT / "reports" / f"final_test_v2_{man['id']}.json"; out.write_text(json.dumps(rep, indent=1))
    _log({"time": datetime.datetime.utcnow().isoformat() + "Z", "manifest_id": man["id"], "status": "completed", "report": str(out)})
    if a.out:
        import shutil; Path(a.out).mkdir(parents=True, exist_ok=True); shutil.copy(out, a.out); shutil.copy(LOG, a.out)


if __name__ == "__main__":
    main()
