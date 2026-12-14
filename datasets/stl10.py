"""STL-10 data access with integrity checks and a frozen, deterministic train/val split.

Official files: https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz
The archive is streamed; only the needed members are written. SHA-256 of each binary is
verified so every run (local or Kaggle) uses byte-identical data.

Test-set policy: `load_split('test')` refuses to run unless the caller passes
`allow_test=True`, which only `evaluation/final_test.py` and the baseline reproduction do.
"""
from __future__ import annotations
import hashlib, json, os, tarfile, urllib.request
from pathlib import Path
import numpy as np

URL = "https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
SHA256 = {
    "train_X.bin": "fd6ff6b82df7f3bdb4c3a506888012a65a9a1e7fdf5efc0078570737bfa39d82",
    "train_y.bin": "0cd44363fdaae70fdc79bc8a500aef0436bf2476db3292726814afed629d40dc",
    "test_X.bin": "5763f4f98a73b2c85eba7ba4a846299df17a1f602287ab2bf94be020f931ac20",
    "test_y.bin": "fb12a5783a605f75bc6f5b9f2724596ce2eb5dd4dd82a14f6863c2d66e52560e",
    # unlabeled_X.bin hash is recorded on first download (reports/dataset_versions.json)
}
SPLIT_FILE = Path(__file__).parent / "splits" / "stl10_trainval_v1.json"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(root: str | os.PathLike, unlabeled: bool = False) -> None:
    """Stream the official archive and keep only the needed members."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    want = {"train_X.bin", "train_y.bin", "test_X.bin", "test_y.bin"}
    if unlabeled:
        want.add("unlabeled_X.bin")
    missing = {w for w in want if not (root / w).exists()}
    if not missing:
        return
    with urllib.request.urlopen(URL) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for m in tar:
            name = os.path.basename(m.name)
            if name in missing and m.isfile():
                src = tar.extractfile(m)
                with open(root / name, "wb") as f:
                    while True:
                        b = src.read(1 << 24)
                        if not b:
                            break
                        f.write(b)
                missing.discard(name)
            if not missing:
                break
    if missing:
        raise RuntimeError(f"STL-10 members not found in archive: {missing}")


def verify(root) -> dict:
    root = Path(root); out = {}
    for name, ref in SHA256.items():
        p = root / name
        if p.exists():
            got = _sha256(p)
            if got != ref:
                raise RuntimeError(f"SHA-256 mismatch for {name}: {got} != {ref}")
            out[name] = got
    if (root / "unlabeled_X.bin").exists():
        out["unlabeled_X.bin"] = _sha256(root / "unlabeled_X.bin")
    return out


def _read_X(path, lazy: bool = False):
    """Returns HWC uint8 images. Files are stored as (N, C, W, H).
    lazy=True returns a read-only memmap view (N, C, W, H); use `to_hwc` per item."""
    if lazy:
        return np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 3, 96, 96)
    X = np.fromfile(path, dtype=np.uint8).reshape(-1, 3, 96, 96)
    return np.ascontiguousarray(X.transpose(0, 3, 2, 1))


def to_hwc(x_cwh: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x_cwh).transpose(2, 1, 0))


def _read_y(path):
    return np.fromfile(path, dtype=np.uint8).astype(np.int64) - 1


def load_raw(root, split: str):
    root = Path(root)
    if split == "unlabeled":
        return _read_X(root / "unlabeled_X.bin", lazy=True), None  # (N,C,W,H) memmap
    return _read_X(root / f"{split}_X.bin"), _read_y(root / f"{split}_y.bin")


def make_split(y: np.ndarray, groups: np.ndarray, val_fraction=0.1, seed=42) -> dict:
    """Stratified, group-aware split of the 5000 labelled images.
    `groups[i]` is a near-duplicate group id; a whole group always lands on one side,
    so near-identical images cannot leak between train and val."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in range(10):
        idx = np.where(y == c)[0]
        gids = np.unique(groups[idx])
        gids = gids[rng.permutation(len(gids))]
        target = int(round(len(idx) * val_fraction)); taken = []
        for g in gids:
            members = idx[groups[idx] == g]
            if len(taken) + len(members) <= target:
                taken += members.tolist()
            if len(taken) == target:
                break
        tset = set(taken)
        val += taken; train += [i for i in idx.tolist() if i not in tset]
    return {"version": "v1", "seed": seed, "val_fraction": val_fraction,
            "n_train": len(train), "n_val": len(val),
            "train": sorted(int(i) for i in train), "val": sorted(int(i) for i in val)}


def load_frozen_split() -> dict:
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"{SPLIT_FILE} missing; run `python -m datasets.quality` once")
    return json.loads(SPLIT_FILE.read_text())


def load_split(root, split: str, allow_test: bool = False):
    """split in {'train','val','test','unlabeled','trainval'}"""
    if split == "test":
        if not allow_test:
            raise PermissionError("Official STL-10 test is sealed. Only evaluation/final_test.py may load it.")
        return load_raw(root, "test")
    if split == "unlabeled":
        return load_raw(root, "unlabeled")
    X, y = load_raw(root, "train")
    if split == "trainval":
        return X, y
    s = load_frozen_split()
    idx = np.array(s[split])
    return X[idx], y[idx]
