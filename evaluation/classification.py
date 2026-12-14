from __future__ import annotations
import numpy as np, torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from .calibration import ece, nll, brier

CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]


@torch.no_grad()
def predict(model, loader, device, amp=True, return_features=False):
    model.eval(); L, Y, F = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            if return_features:
                f = model.features(x); l = model.head(f); F.append(f.float().cpu())
            else:
                l = model(x)
        L.append(l.float().cpu()); Y.append(torch.as_tensor(y))
    out = (torch.cat(L).numpy(), torch.cat(Y).numpy())
    return out + (torch.cat(F).numpy(),) if return_features else out


def softmax(logits, T=1.0):
    z = logits / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def metrics(probs, y, n_boot=1000, seed=0):
    pred = probs.argmax(1); corr = pred == y
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(10), zero_division=0)
    rng = np.random.default_rng(seed)
    boot = [corr[rng.integers(0, len(y), len(y))].mean() for _ in range(n_boot)] if n_boot else [corr.mean()]
    top3 = float(np.mean([y[i] in np.argsort(-probs[i])[:3] for i in range(len(y))]))
    return {"n": int(len(y)), "accuracy": float(corr.mean()),
            "accuracy_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "macro_f1": float(f1_score(y, pred, average="macro")), "top3": top3,
            "nll": nll(probs, y), "ece": ece(probs, y), "brier": brier(probs, y),
            "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])} for i, c in enumerate(CLASSES)},
            "confusion": confusion_matrix(y, pred, labels=range(10)).tolist()}
