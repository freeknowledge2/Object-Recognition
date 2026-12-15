"""Open Images V7 object crops for the 10 STL-10 classes ("OI-STL10", dataset v2).

Built by scripts/openimages/ (select_boxes.py -> build_subset.py -> download_crops.py) from the official
Open Images V7 box annotations (CC BY 4.0) and images (CC BY 2.0, public S3 bucket). Each crop is a square
region around one human-verified box (+10% context), resized to 192x192, JPEG q92.

Layout:  <root>/{train,validation,test}/<class>/<imageid>_<row>.jpg
Class mapping (Open Images label -> STL-10 class): Fixed-wing aircraft -> airplane; Bird (+17 subclasses) -> bird;
Car (+Limousine, Van excluded) -> car; Cat; Deer; Dog; Horse; Monkey; Boat (+Barge, Gondola, Canoe) -> ship; Truck.
Filters: no group-of/depiction/inside boxes, min side >= 12% and area >= 3% of the image, images holding two
different target classes skipped, <= 2 crops per image in train, 1 in validation/test.

Test-set policy: the Open Images `test` split is sealed exactly like STL-10 test: only the final evaluation
(evaluation/final_test_v2.py) may load it. Near-duplicates of STL-10 test / OI test images found by
`python -m datasets.openimages dedup` are listed in splits/openimages_v1_exclude.json and always dropped.
"""
from __future__ import annotations
import json
from pathlib import Path
from .stl10 import CLASSES

EXCLUDE_FILE = Path(__file__).parent / "splits" / "openimages_v1_exclude.json"


def _excluded() -> set:
    if not EXCLUDE_FILE.exists():
        raise FileNotFoundError(f"{EXCLUDE_FILE} missing: run `python -m datasets.openimages dedup` first")
    return set(json.loads(EXCLUDE_FILE.read_text())["exclude"])


def list_split(root, split: str, allow_test: bool = False, apply_exclude: bool = True):
    """Returns (paths, labels) for split in {train, validation, test}, sorted for determinism."""
    if split == "test" and not allow_test:
        raise PermissionError("Open Images test is sealed. Only evaluation/final_test_v2.py may load it.")
    root = Path(root); ex = _excluded() if apply_exclude else set()
    paths, ys = [], []
    for ci, c in enumerate(CLASSES):
        for p in sorted((root / split / c).glob("*.jpg")):
            rel = f"{split}/{c}/{p.name}"
            if rel in ex: continue
            paths.append(str(p)); ys.append(ci)
    if not paths:
        raise FileNotFoundError(f"no images under {root / split}")
    return paths, ys


def _dedup(a):
    """Near-duplicate scan with an ImageNet ResNet-50 embedding (cosine similarity). Excludes from OI train /
    validation every crop that is a near-duplicate of an STL-10 test image or an OI test crop, and from OI test
    every crop that is a near-duplicate of STL-10 train. Writes the exclusion list + the top pairs for review."""
    import numpy as np, torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models as tvm, transforms as T
    from . import stl10
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2); net.fc = torch.nn.Identity(); net.eval().to(dev)
    tf = T.Compose([T.Resize((a.size, a.size)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class D(Dataset):
        def __init__(s, items): s.items = items
        def __len__(s): return len(s.items)
        def __getitem__(s, i):
            it = s.items[i]
            im = Image.fromarray(it) if isinstance(it, np.ndarray) else Image.open(it).convert("RGB")
            return tf(im)

    @torch.no_grad()
    def emb(items):
        out = []
        for x in DataLoader(D(items), 256, num_workers=a.workers):
            f = net(x.to(dev)).float(); out.append(torch.nn.functional.normalize(f, dim=1).cpu())
        return torch.cat(out)

    # images only: no labels and no model scoring touch the STL-10 test set here
    Xte, _ = stl10.load_raw(a.stl, "test"); Xtr, _ = stl10.load_raw(a.stl, "train")
    oi = {s: list_split(a.root, s, allow_test=True, apply_exclude=False)[0] for s in ("train", "validation", "test")}
    E = {"stl_test": emb(list(Xte)), "stl_train": emb(list(Xtr))}
    for s, ps in oi.items(): E["oi_" + s] = emb(ps)
    rel = lambda p: "/".join(Path(p).parts[-3:])

    def scan(q, ref):
        best, idx = [], []
        for i in range(0, len(E[q]), 4096):
            s = E[q][i:i + 4096] @ E[ref].T; v, j = s.max(1); best.append(v); idx.append(j)
        return torch.cat(best).numpy(), torch.cat(idx).numpy()

    exclude, pairs, stats = set(), [], {}
    for q, ref, qpaths in (("oi_train", "stl_test", oi["train"]), ("oi_validation", "stl_test", oi["validation"]),
                           ("oi_train", "oi_test", oi["train"]), ("oi_validation", "oi_test", oi["validation"]),
                           ("oi_test", "stl_train", oi["test"])):
        v, j = scan(q, ref); hit = np.where(v >= a.thr)[0]
        stats[f"{q}_vs_{ref}"] = {"n": int(len(v)), "n_ge_thr": int(len(hit)), "max": float(v.max()),
                                  "p99.9": float(np.quantile(v, 0.999))}
        exclude |= {rel(qpaths[i]) for i in hit}
        for i in np.argsort(-v)[:a.top]:
            pairs.append({"query": rel(qpaths[i]), "ref_set": ref, "ref_index": int(j[i]),
                          "ref_path": rel(oi[ref[3:]][j[i]]) if ref.startswith("oi_") else None, "cos": float(v[i])})
    out = {"version": "v1", "method": f"ResNet-50 IN1k V2 penultimate features, {a.size}px, cosine >= {a.thr}",
           "threshold": a.thr, "stats": stats, "exclude": sorted(exclude)}
    EXCLUDE_FILE.write_text(json.dumps(out, indent=1))
    Path(a.pairs).write_text(json.dumps(pairs, indent=1))
    print(json.dumps(stats, indent=1), "excluded", len(exclude))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("dedup"); d.add_argument("--root", required=True); d.add_argument("--stl", required=True)
    d.add_argument("--thr", type=float, default=0.90); d.add_argument("--size", type=int, default=128)
    d.add_argument("--top", type=int, default=40); d.add_argument("--workers", type=int, default=4)
    d.add_argument("--pairs", default="reports/v2/dedup_top_pairs.json")
    a = ap.parse_args()
    if a.cmd == "dedup": _dedup(a)
