"""Full validation-side evaluation of a trained run (never touches the official test set):
classification + calibration (temperature fitted on val) + robustness on val + OOD (synthetic +
Caltech OOD_VAL half) + latency. Writes <run>/val_report.json and reliability diagram.

  python -m training.validate --run experiments/<id> --data /data/stl10 [--ext /data/external]
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from datasets import stl10, external
from datasets.loaders import ArrayDataset, PathDataset
from datasets.transforms import eval_transform
from models.factory import build_model, IMAGENET_MEAN, IMAGENET_STD
from training import checkpoint as ck
from evaluation.classification import predict, softmax, metrics
from evaluation import calibration, robustness, ood


def synthetic_ood(n_noise=200, n_solid=100, seed=0):
    from PIL import Image
    r = np.random.default_rng(seed)
    ims = [Image.fromarray(r.integers(0, 256, (96, 96, 3), dtype=np.uint8)) for _ in range(n_noise)]
    ims += [Image.new("RGB", (96, 96), tuple(int(c) for c in r.integers(0, 256, 3))) for _ in range(n_solid)]
    return ims


def load_run(run, dev):
    s = ck.load(Path(run) / "best.pt", dev); cfg = s["config"]; m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
    m.load_state_dict(s["model"]); return m.to(dev).eval(), cfg, s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--ext", default=None); ap.add_argument("--no-robust", action="store_true"); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, state = load_run(a.run, dev); size = cfg["data"]["img_size"]
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if cfg["data"].get("norm", "imagenet") == "imagenet" else (cfg["data"]["mean"], cfg["data"]["std"])
    etf = eval_transform(size, mean, std, cfg["data"].get("eval_mode", "resize_crop"))
    Xva, yva = stl10.load_split(a.data, "val"); Xtr, ytr = stl10.load_split(a.data, "train")
    mk = lambda ds: DataLoader(ds, 128, num_workers=4, pin_memory=True)
    Lv, yv, Fv = predict(model, mk(ArrayDataset(Xva, yva, etf)), dev, return_features=True)
    T = calibration.fit_temperature(Lv, yv)
    rep = {"run": str(a.run), "best_epoch": state["best"]["epoch"], "temperature": T,
           "val": metrics(softmax(Lv), yv), "val_temp_scaled": {k: v for k, v in metrics(softmax(Lv, T), yv, n_boot=0).items() if k in ("nll", "ece", "brier", "accuracy")}}
    calibration.plot_reliability(softmax(Lv), yv, Path(a.run) / "reliability_val.png", "val (T=1)")
    # OOD: Mahalanobis fitted on train features (eval transform)
    Ltr, _, Ftr = predict(model, mk(ArrayDataset(Xtr, ytr, etf)), dev, return_features=True)
    maha = ood.Mahalanobis().fit(Ftr, ytr)
    def predict_pils(ims):
        from torch.utils.data import Dataset
        class D(Dataset):
            def __len__(s): return len(ims)
            def __getitem__(s, i): return etf(ims[i].convert("RGB")), -1
        return predict(model, mk(D()), dev, return_features=True)
    oods = {"synthetic": predict_pils(synthetic_ood())}
    if a.ext:
        external.download("caltech101", a.ext)
        p = external.caltech_ood(a.ext, "val"); oods["caltech_ood_val"] = predict(model, mk(PathDataset(p, None, etf)), dev, return_features=True)
    s_in = {"msp": ood.msp(Lv, T), "energy": ood.energy(Lv, T), "mahalanobis": maha.score(Fv)}
    correct = softmax(Lv).argmax(1) == yv; rep["ood"] = {}
    for name, (Lo, _, Fo) in oods.items():
        s_out = {"msp": ood.msp(Lo, T), "energy": ood.energy(Lo, T), "mahalanobis": maha.score(Fo)}
        rep["ood"][name] = {k: {"auroc": ood.auroc(s_in[k], s_out[k]), "fpr95": ood.fpr_at_tpr(s_in[k], s_out[k])[0],
                                "abstention@tpr95": ood.abstention_report(s_in[k], correct, s_out[k], ood.pick_threshold(s_in[k], correct, s_out[k]))}
                            for k in s_in}
    if not a.no_robust:
        def pf(ims):
            return softmax(predict_pils(ims)[0])
        rep["robustness_val"] = robustness.evaluate(pf, Xva, yva)
    # latency (batch 1 / 64)
    x1 = torch.randn(1, 3, size, size, device=dev); x64 = torch.randn(64, 3, size, size, device=dev); lat = {}
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for nm, x in (("bs1", x1), ("bs64", x64)):
            for _ in range(5): model(x)
            if dev.type == "cuda": torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(20): model(x)
            if dev.type == "cuda": torch.cuda.synchronize()
            lat[nm + "_ms"] = (time.perf_counter() - t) / 20 * 1000
    rep["latency"] = lat; rep["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
    (Path(a.run) / "val_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("best_epoch", "temperature", "val_temp_scaled", "latency")}, indent=1))
    print("val acc", rep["val"]["accuracy"], "macroF1", rep["val"]["macro_f1"])
    if "robustness_val" in rep: print("robust groups", rep["robustness_val"]["_groups"])


if __name__ == "__main__":
    main()
