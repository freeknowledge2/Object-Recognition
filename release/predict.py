"""CLI inference for the released model (Phase 8).

  python -m release.predict --model-dir <release dir> image1.jpg [image2.png ...] [--json]

For every image prints the predicted class, its temperature-calibrated probability, and whether the model abstains
(Mahalanobis distance on penultimate features above the threshold frozen on validation data → "unknown").
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch, yaml
from PIL import Image
from datasets.transforms import eval_transform
from models.factory import build_model, IMAGENET_MEAN, IMAGENET_STD


def load_weights(d):
    """state_dict from best_model.pt (fp32) if present, else model_fp16.safetensors (stored fp16, returned as fp32)."""
    d = Path(d)
    if (d / "best_model.pt").exists():
        return torch.load(d / "best_model.pt", map_location="cpu", weights_only=True)
    from safetensors.torch import load_file
    return {k: v.float() if v.is_floating_point() else v for k, v in load_file(d / "model_fp16.safetensors").items()}


class Predictor:
    def __init__(self, model_dir, device="cpu"):
        d = Path(model_dir); self.cfg = yaml.safe_load((d / "model_config.yaml").read_text())
        self.classes = [c for _, c in sorted(json.loads((d / "class_mapping.json").read_text()).items(), key=lambda kv: int(kv[0]))]
        c = self.cfg
        self.model = build_model({"model": {"arch": c["arch"], "head": c["head"], "pretrained": False, "dropout": c["dropout"]}})
        self.model.load_state_dict(load_weights(d))
        self.device = torch.device(device); self.model.to(self.device).eval()
        self.tf = eval_transform(c["img_size"], IMAGENET_MEAN, IMAGENET_STD)
        st = np.load(d / c["abstention"]["stats_file"]); self.mu, self.P = st["mu"].astype(np.float64), st["P"].astype(np.float64)
        self.T, self.thr = float(c["temperature"]), float(c["abstention"]["threshold"])

    @torch.no_grad()
    def __call__(self, images):
        x = torch.stack([self.tf(im.convert("RGB")) for im in images]).to(self.device)
        f = self.model.features(x); logits = self.model.head(f).float().cpu().numpy(); f = f.float().cpu().numpy().astype(np.float64)
        z = logits / self.T; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        d = np.stack([np.einsum("ij,jk,ik->i", f - m, self.P, f - m) for m in self.mu], 1); score = -d.min(1)
        return [{"class": self.classes[int(pi.argmax())], "probability": float(pi.max()), "ood_score": float(s),
                 "abstain": bool(s < self.thr), "probs": {c: float(v) for c, v in zip(self.classes, pi)}}
                for pi, s in zip(p, score)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("images", nargs="+"); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--json", action="store_true")
    a = ap.parse_args(); pr = Predictor(a.model_dir, a.device)
    for path in a.images:
        r = pr([Image.open(path)])[0]; r["image"] = path
        if a.json: print(json.dumps({k: v for k, v in r.items() if k != "probs"}))
        else:
            label = "unknown (abstain)" if r["abstain"] else r["class"]
            print(f"{path}: {label}  p={r['probability']:.3f}  (top class: {r['class']}, ood_score={r['ood_score']:.1f})")


if __name__ == "__main__":
    main()
