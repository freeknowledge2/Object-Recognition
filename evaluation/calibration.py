from __future__ import annotations
import numpy as np, torch


def ece(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1); e = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any(): e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)


def brier(probs, y):
    oh = np.eye(probs.shape[1])[y]
    return float(((probs - oh) ** 2).sum(1).mean())


def nll(probs, y):
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def reliability_bins(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1); edges = np.linspace(0, 1, n_bins + 1); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        out.append({"lo": float(lo), "hi": float(hi), "n": int(s.sum()),
                    "acc": float((pred[s] == y[s]).mean()) if s.any() else None,
                    "conf": float(conf[s].mean()) if s.any() else None})
    return out


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling — fit ONLY on validation logits."""
    L = torch.tensor(logits, dtype=torch.float64); Y = torch.tensor(y)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(L / logT.exp(), Y); loss.backward(); return loss
    opt.step(closure)
    return float(logT.exp())


def plot_reliability(probs, y, path, title=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    b = [x for x in reliability_bins(probs, y) if x["n"]]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.plot([x["conf"] for x in b], [x["acc"] for x in b], "o-")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(title); fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
