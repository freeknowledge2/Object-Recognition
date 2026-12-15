"""Phase 7 — the ONLY code path that evaluates a NEW model on the official STL-10 test set.

Requires a frozen manifest (reports/frozen/<id>.json) produced after all experiments are finished:
  {"id", "run_dir", "checkpoint_sha256", "config", "temperature", "ood_score", "ood_threshold", "created"}
Refuses to run twice for the same manifest id (one-shot), refuses if the checkpoint hash differs,
and appends every access to reports/test_access_log.jsonl. Also evaluates the original checkpoint on the
same corrupted images / external sets for the side-by-side comparison.

  python -m evaluation.final_test --manifest reports/frozen/<id>.json --data /data/stl10 --ext /data/external
"""
from __future__ import annotations
import argparse, datetime, hashlib, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
from datasets import stl10, external
from datasets.loaders import ArrayDataset, PathDataset
from datasets.transforms import eval_transform
from models.factory import build_model, IMAGENET_MEAN, IMAGENET_STD
from models.legacy import SmartModel, LEGACY_PREPROCESS
from training import checkpoint as ck
from evaluation.classification import predict, softmax, metrics
from evaluation import robustness, ood
from training.validate import synthetic_ood

LOG = stl10.REPO_ROOT / "reports" / "test_access_log.jsonl"


def _log(entry):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f: f.write(json.dumps(entry) + "\n")


def evaluate_model(model, tf, dev, data, ext, T=1.0, maha=None, thr=None, score="msp"):
    mk = lambda ds: DataLoader(ds, 128, num_workers=4, pin_memory=True)
    def pp(ims):
        class D(Dataset):
            def __len__(s): return len(ims)
            def __getitem__(s, i): return tf(ims[i].convert("RGB")), -1
        return predict(model, mk(D()), dev, return_features=maha is not None)
    Xt, yt = stl10.load_split(data, "test", allow_test=True)
    res = {}
    out = predict(model, mk(ArrayDataset(Xt, yt, tf)), dev, return_features=maha is not None)
    L, Y = out[0], out[1]; res["stl10_test"] = metrics(softmax(L, T), Y, n_boot=2000)
    res["robustness_test"] = robustness.evaluate(lambda ims: softmax(pp(ims)[0], T), Xt, yt)
    for name, (paths, ys) in {"cifar10_9class": external.cifar10_test(ext), "caltech_inclass": external.caltech_inclass(ext),
                              "imagewoof_dog": external.imagewoof_val(ext)}.items():
        o = predict(model, mk(PathDataset(paths, ys, tf)), dev, return_features=maha is not None)
        res[name] = {k: v for k, v in metrics(softmax(o[0], T), o[1], n_boot=1000).items() if k != "confusion"}
    sc = lambda o: {"msp": ood.msp(o[0], T), "energy": ood.energy(o[0], T), **({"mahalanobis": maha.score(o[2])} if maha else {})}
    s_in = sc(out); correct = softmax(L, T).argmax(1) == Y
    oods = {"caltech_ood_test": predict(model, mk(PathDataset(external.caltech_ood(ext, "test"), None, tf)), dev, return_features=maha is not None),
            "synthetic": pp(synthetic_ood(seed=123))}
    res["ood"] = {}
    for n, o in oods.items():
        so = sc(o)
        res["ood"][n] = {k: {"auroc": ood.auroc(s_in[k], so[k]), "fpr95": ood.fpr_at_tpr(s_in[k], so[k])[0]} for k in s_in}
        if thr is not None:
            res["ood"][n]["abstention_frozen_threshold"] = ood.abstention_report(s_in[score], correct, so[score], thr)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--out", default=None, help="also copy the report and the access log here (e.g. Kaggle /kaggle/working/out)")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    done = [json.loads(l) for l in LOG.read_text().splitlines()] if LOG.exists() else []
    if any(d.get("manifest_id") == man["id"] and d.get("status") == "completed" for d in done):
        raise SystemExit(f"manifest {man['id']} was already evaluated on the test set — one-shot policy")
    ckpt = Path(man["run_dir"]) / "best.pt"; sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if sha != man["checkpoint_sha256"]: raise SystemExit("checkpoint hash differs from frozen manifest")
    _log({"time": datetime.datetime.utcnow().isoformat() + "Z", "manifest_id": man["id"], "status": "started", "sha": sha})
    for n in ("cifar10", "caltech101", "imagewoof"): external.download(n, a.ext)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s = ck.load(ckpt, dev); cfg = s["config"]; m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
    m.load_state_dict(s["model"]); m.to(dev).eval(); size = cfg["data"]["img_size"]
    tf = eval_transform(size, IMAGENET_MEAN, IMAGENET_STD, cfg["data"].get("eval_mode", "resize_crop"))
    maha = None
    if man.get("ood_score") == "mahalanobis":
        Xtr, ytr = stl10.load_split(a.data, "train")
        _, _, F = predict(m, DataLoader(ArrayDataset(Xtr, ytr, tf), 128, num_workers=4), dev, return_features=True)
        maha = ood.Mahalanobis().fit(F, ytr)
    rep = {"manifest": man, "new_model": evaluate_model(m, tf, dev, a.data, a.ext, man.get("temperature", 1.0), maha,
                                                        man.get("ood_threshold"), man.get("ood_score", "msp"))}
    # original model, identical images / transforms of the degraded pixels, its own preprocessing
    om = SmartModel(); om.load_state_dict(torch.load(stl10.REPO_ROOT / "checkpoints/baseline_original.pt", map_location="cpu", weights_only=False)["model"])
    om.to(dev).eval(); om.features = lambda x: x
    p = LEGACY_PREPROCESS
    rep["original_model"] = evaluate_model(om, eval_transform(96, p["mean"], p["std"], "squash"), dev, a.data, a.ext)
    out = stl10.REPO_ROOT / "reports" / f"final_test_{man['id']}.json"; out.write_text(json.dumps(rep, indent=1))
    _log({"time": datetime.datetime.utcnow().isoformat() + "Z", "manifest_id": man["id"], "status": "completed", "report": str(out)})
    if a.out:
        import shutil; Path(a.out).mkdir(parents=True, exist_ok=True)
        shutil.copy(out, a.out); shutil.copy(LOG, a.out)
    print("new:", rep["new_model"]["stl10_test"]["accuracy"], rep["new_model"]["stl10_test"]["accuracy_ci95"],
          "original:", rep["original_model"]["stl10_test"]["accuracy"])


if __name__ == "__main__":
    main()
