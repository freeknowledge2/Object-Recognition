"""External generalisation / OOD datasets with explicit, conservative class mappings.
Sources: fast.ai public S3 mirror (https://s3.amazonaws.com/fast-ai-imageclas/<name>.tgz).
These sets are NEVER used for training or model selection; they are evaluated in Phase 7 only,
except OOD_VAL which is used to tune the abstention threshold."""
from __future__ import annotations
import glob, os, tarfile, urllib.request
from pathlib import Path

S3 = "https://s3.amazonaws.com/fast-ai-imageclas/"
ARCHIVES = {"cifar10": "cifar10.tgz", "caltech101": "caltech_101.tgz", "imagewoof": "imagewoof2-160.tgz"}

# STL index: 0 airplane 1 bird 2 car 3 cat 4 deer 5 dog 6 horse 7 monkey 8 ship 9 truck
CIFAR10_MAP = {"airplane": 0, "automobile": 2, "bird": 1, "cat": 3, "deer": 4, "dog": 5,
               "horse": 6, "ship": 8, "truck": 9}           # 'frog' excluded (no STL class)
CALTECH_INCLASS = {"airplanes": 0, "car_side": 2, "ketch": 8, "schooner": 8, "ferry": 8,
                   "dalmatian": 5, "pigeon": 1, "rooster": 1, "flamingo": 1, "emu": 1, "ibis": 1}
# Ambiguous Caltech classes deliberately excluded from both lists: animals that could be
# argued into STL classes (cougar, leopards, wild_cat, llama, kangaroo, ...), helicopter, Motorbikes.
_OOD = ("accordion anchor barrel binocular camera ceiling_fan cellphone chair chandelier cup "
        "dollar_bill electric_guitar ewer grand_piano headphone lamp laptop menorah metronome pizza "
        "revolver saxophone scissors soccer_ball stapler stop_sign strawberry sunflower umbrella watch "
        "wrench yin_yang Faces_easy pagoda minaret pyramid joshua_tree bonsai lotus").split()
# Disjoint halves: VAL is used to pick the abstention threshold, TEST only in Phase 7.
OOD_VAL = _OOD[0::2]
OOD_TEST = _OOD[1::2]


def download(name: str, root) -> Path:
    root = Path(root) / name
    if root.exists() and any(root.iterdir()):
        return root
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(S3 + ARCHIVES[name]) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        t.extractall(root, filter="data")
    return root


def cifar10_test(root):
    base = glob.glob(f"{root}/cifar10/*/test")[0]
    paths, ys = [], []
    for k, v in CIFAR10_MAP.items():
        f = sorted(glob.glob(f"{base}/{k}/*.png")); paths += f; ys += [v] * len(f)
    return paths, ys


def caltech_inclass(root):
    base = glob.glob(f"{root}/caltech101/*/")[0]
    paths, ys = [], []
    for k, v in CALTECH_INCLASS.items():
        f = sorted(glob.glob(f"{base}/{k}/*.jpg")); paths += f; ys += [v] * len(f)
    return paths, ys


def caltech_ood(root, part: str):
    base = glob.glob(f"{root}/caltech101/*/")[0]
    cats = OOD_VAL if part == "val" else OOD_TEST
    return [p for c in cats for p in sorted(glob.glob(f"{base}/{c}/*.jpg"))]


def imagewoof_val(root):
    f = sorted(glob.glob(f"{root}/imagewoof/*/val/*/*.JPEG"))
    return f, [5] * len(f)
