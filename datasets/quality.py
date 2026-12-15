"""Phase 1 data QC. Produces:
  datasets/splits/stl10_trainval_v1.json  (frozen split; refuses to overwrite)
  reports/dataset_report.json / .md
Checks: file hashes, shapes/corruption, constant images, class balance, near-duplicates
inside the labelled set (grouped so they stay on one side of the split), train<->val leakage
after splitting, and (counts only) labelled<->test overlap. The test set's labels are not read.

Usage: python -m datasets.quality --data /path/to/stl10 [--unlabeled]
"""
from __future__ import annotations
import argparse, json, datetime
from pathlib import Path
import numpy as np
import torch
from . import stl10

NEAR_DUP_COS = 0.97   # cosine on mean-centred 32x32 RGB thumbnails (+hflip); chosen by visual audit


def thumbs(X: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(X).permute(0, 3, 1, 2).float()
    t = torch.nn.functional.adaptive_avg_pool2d(t, 32).flatten(1)
    t = t - t.mean(1, keepdim=True)
    return torch.nn.functional.normalize(t, dim=1)


def near_dup_pairs(A, B=None, thr=NEAR_DUP_COS, block=2048):
    """Pairs (i,j) with max(cos(a_i,b_j), cos(a_i,flip(b_j))) > thr."""
    same = B is None
    Ea = thumbs(A); Eb = Ea if same else thumbs(B)
    Ebf = thumbs((A if same else B)[:, :, ::-1].copy())
    pairs = []
    for s in range(0, len(Ea), block):
        S = torch.maximum(Ea[s:s+block] @ Eb.T, Ea[s:s+block] @ Ebf.T)
        if same:
            S[torch.arange(S.shape[0]), torch.arange(s, s + S.shape[0])] = -1
        ii, jj = torch.where(S > thr)
        pairs += [(int(i) + s, int(j)) for i, j in zip(ii, jj) if not same or int(i) + s < int(j)]
    return pairs


def groups_from_pairs(n, pairs):
    parent = list(range(n))
    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in pairs:
        parent[f(a)] = f(b)
    return np.array([f(i) for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--unlabeled", action="store_true")
    ap.add_argument("--out", default=str(stl10.REPO_ROOT / "reports"))
    a = ap.parse_args()
    rep = {"generated": datetime.datetime.utcnow().isoformat() + "Z", "near_dup_threshold": NEAR_DUP_COS}
    stl10.download(a.data, unlabeled=a.unlabeled)
    rep["sha256"] = stl10.verify(a.data)
    X, y = stl10.load_raw(a.data, "train")
    rep["labelled"] = {"n": int(len(y)), "shape": list(X.shape[1:]),
                       "class_counts": dict(zip(stl10.CLASSES, np.bincount(y, minlength=10).tolist()))}
    flat = X.reshape(len(X), -1)
    rep["labelled"]["constant_images"] = int((flat.max(1) == flat.min(1)).sum())
    rep["labelled"]["exact_duplicates"] = int(len(X) - len({r.tobytes() for r in flat}))
    pairs = near_dup_pairs(X)
    groups = groups_from_pairs(len(X), pairs)
    sizes = np.bincount(groups)
    rep["labelled"]["near_dup_pairs"] = len(pairs)
    rep["labelled"]["near_dup_pairs_label_conflict"] = [(i, j) for i, j in pairs if y[i] != y[j]]
    rep["labelled"]["images_in_dup_groups"] = int((sizes[groups] > 1).sum())

    if stl10.SPLIT_FILE.exists():
        split = stl10.load_frozen_split(); rep["split"] = "existing frozen split reused"
    else:
        split = stl10.make_split(y, groups); stl10.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        stl10.SPLIT_FILE.write_text(json.dumps(split)); rep["split"] = "created"
    tr, va = np.array(split["train"]), np.array(split["val"])
    assert len(set(tr) & set(va)) == 0
    rep["split_stats"] = {"n_train": len(tr), "n_val": len(va),
        "train_counts": np.bincount(y[tr], minlength=10).tolist(), "val_counts": np.bincount(y[va], minlength=10).tolist(),
        "train_val_near_dup_pairs": len(near_dup_pairs(X[va], X[tr]))}
    # labelled<->test overlap: counts only, test labels never read
    Xt = np.fromfile(Path(a.data) / "test_X.bin", dtype=np.uint8).reshape(-1, 3, 96, 96).transpose(0, 3, 2, 1)
    rep["test_overlap_counts_only"] = {"near_dup_test_vs_labelled": len({i for i, _ in near_dup_pairs(np.ascontiguousarray(Xt), X)}),
        "note": "STL-10 property; reported, not used for any decision."}
    if a.unlabeled and (Path(a.data) / "unlabeled_X.bin").exists():
        U, _ = stl10.load_raw(a.data, "unlabeled")
        rep["unlabeled"] = {"n": int(U.shape[0])}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_report.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps({k: v for k, v in rep.items() if k != "sha256"}, indent=1, default=int))


if __name__ == "__main__":
    main()
