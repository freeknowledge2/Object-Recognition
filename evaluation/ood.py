"""OOD scoring and abstention. Scores: higher = more in-distribution.
MSP: max softmax. Energy: logsumexp(logits/T). Mahalanobis: -min_c (f-mu_c)^T S^-1 (f-mu_c) with class
means and tied covariance estimated on TRAIN features only."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import logsumexp


def msp(logits, T=1.0):
    z = logits / T; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True); return p.max(1)


def energy(logits, T=1.0):
    return T * logsumexp(logits / T, axis=1)


class Mahalanobis:
    def fit(self, feats, y, eps=1e-6):
        self.mu = np.stack([feats[y == c].mean(0) for c in range(10)])
        Xc = feats - self.mu[y]; cov = Xc.T @ Xc / len(feats)
        self.P = np.linalg.pinv(cov + eps * np.eye(cov.shape[0])); return self
    def score(self, feats):
        d = np.stack([np.einsum("ij,jk,ik->i", feats - m, self.P, feats - m) for m in self.mu], 1)
        return -d.min(1)


def auroc(s_in, s_out):
    return float(roc_auc_score(np.r_[np.ones(len(s_in)), np.zeros(len(s_out))], np.r_[s_in, s_out]))


def fpr_at_tpr(s_in, s_out, tpr=0.95):
    thr = np.quantile(s_in, 1 - tpr); return float((s_out >= thr).mean()), float(thr)


def pick_threshold(s_in_val, correct_in_val, s_out_val, target_tpr=0.95):
    """Threshold chosen on validation only: keep `target_tpr` of in-distribution val images."""
    _, thr = fpr_at_tpr(s_in_val, s_out_val, target_tpr)
    return thr


def abstention_report(s_in, correct_in, s_out, thr):
    keep = s_in >= thr
    return {"threshold": float(thr), "id_coverage": float(keep.mean()),
            "id_selective_acc": float(correct_in[keep].mean()) if keep.any() else None,
            "ood_accepted_rate": float((s_out >= thr).mean())}
