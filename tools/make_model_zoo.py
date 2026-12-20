"""Generate MODEL_ZOO.md from the measured result files in this repository.

Numbers in the output are read from a JSON / CSV / YAML file that is committed next to it:

* released models: reports/final_test_v2_convnext_t160_oi_v2_s42.json (joint official test of v0/v1/v2)
* baselines:       experiments/<run>/{config.yaml, history.csv, val_report.json} (validation split only)

Usage:  python tools/make_model_zoo.py            # rewrites MODEL_ZOO.md
        python tools/make_model_zoo.py --check    # exits 1 if MODEL_ZOO.md is out of date
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FINAL_TEST = ROOT / "reports" / "final_test_v2_convnext_t160_oi_v2_s42.json"
OUT = ROOT / "MODEL_ZOO.md"

ARCH = {"resnet50": "R-50", "convnext_tiny": "ConvNeXt-T", "efficientnet_v2_s": "EffNetV2-S"}
AUG = {
    "legacy": "legacy",
    "randaugment": "RandAug",
    "mixup": "MixUp",
    "cutmix": "CutMix",
    "random_erasing": "Erasing",
    "degradations": "Degr",
}

RELEASED = [
    # key in final-test JSON, name, backbone, input, training data, weights link, package dir
    ("original", "v0", "R-50 + MLP head", 96, "STL-10 train (5k)",
     "[LFS](best_model_STL10.pt)", None),
    ("v1", "v1", "ConvNeXt-T", 160, "STL-10 train (4.5k)",
     "[HF](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160)", "release/convnext_t160_v1"),
    ("v2", "**v2**", "ConvNeXt-T", 160, "STL-10 (4.5k) + Open Images (83.5k)",
     "[LFS](release/convnext_t160_v2/best_model.pt)", "release/convnext_t160_v2"),
]


def pct(x: float | None, nd: int = 1) -> str:
    return "—" if x is None else f"{100 * x:.{nd}f}"


def f3(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def released_table(ft: dict) -> list[str]:
    rows = [
        "| name | backbone | input | train data | STL-10 top-1 | 95% CI | ECE | corrupted mean | "
        "CIFAR-10 (9 cls) | Caltech-101 | Imagewoof | Open Images | Open Images, balanced | OOD AUROC | model id | weights |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, name, backbone, size, data, link, pkg in RELEASED:
        m = ft["models"][key]
        t = m["stl10_test"]
        lo, hi = t["accuracy_ci95"]
        ood = m["ood"]["caltech_ood_test"]
        auroc = ood["mahalanobis"]["auroc"] if "mahalanobis" in ood else None
        mid = {
            "original": "`baseline_original`",
            "v1": f"`{ft['v1_manifest_id']}`",
            "v2": f"`{ft['manifest']['id']}`",
        }[key]
        if pkg:
            name = f"[{name}]({pkg}/model_card.md)"
        rows.append(
            f"| {name} | {backbone} | {size} | {data} | {pct(t['accuracy'], 2)} | {pct(lo, 1)}–{pct(hi, 1)} | "
            f"{f3(t['ece'])} | {pct(m['robustness_test']['_mean_corrupted_acc'])} | "
            f"{pct(m['cifar10_9class']['accuracy'])} | {pct(m['caltech_inclass']['accuracy'])} | "
            f"{pct(m['imagewoof_dog']['accuracy'])} | {pct(m['openimages_test']['accuracy'])} | "
            f"{pct(m['openimages_test']['balanced_accuracy'])} | "
            f"{f3(auroc)} | {mid} | {link} |"
        )
    return rows


def robustness_table(ft: dict) -> list[str]:
    groups = ["blur", "noise", "occlusion", "lowres", "light", "geometry"]
    rows = ["| name | " + " | ".join(groups) + " | mean |", "|---" * (len(groups) + 2) + "|"]
    for key, name, *_ in RELEASED:
        r = ft["models"][key]["robustness_test"]
        rows.append(
            f"| {name} | " + " | ".join(pct(r["_groups"][g]) for g in groups)
            + f" | {pct(r['_mean_corrupted_acc'])} |"
        )
    return rows


def ood_table(ft: dict) -> list[str]:
    rows = [
        "| name | OOD set | MSP AUROC / FPR95 | energy AUROC / FPR95 | Mahalanobis AUROC / FPR95 | "
        "ID coverage @ frozen thr. | selective acc. | OOD accepted |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, name, *_ in RELEASED:
        for s, label in (("caltech_ood_test", "Caltech-101 OOD_TEST"), ("synthetic", "synthetic (300)")):
            o = ft["models"][key]["ood"][s]
            cells = []
            for score in ("msp", "energy", "mahalanobis"):
                cells.append(f"{f3(o[score]['auroc'])} / {pct(o[score]['fpr95'])}%" if score in o else "—")
            a = o.get("abstention_frozen_threshold")
            tail = (
                f"{pct(a['id_coverage'])}% | {pct(a['id_selective_acc'], 2)}% | {pct(a['ood_accepted_rate'], 2)}%"
                if a else "— | — | —"
            )
            rows.append(f"| {name} | {label} | " + " | ".join(cells) + f" | {tail} |")
    return rows


def per_class_table(ft: dict) -> list[str]:
    classes = list(ft["models"]["v2"]["stl10_test"]["per_class"].keys())
    rows = ["| name | " + " | ".join(classes) + " |", "|---" * (len(classes) + 1) + "|"]
    for key, name, *_ in RELEASED:
        pc = ft["models"][key]["stl10_test"]["per_class"]
        rows.append(f"| {name} | " + " | ".join(pct(pc[c]["f1"]) for c in classes) + " |")
    return rows


def baseline_rows() -> list[str]:
    rows = [
        "| model id | backbone | input | augmentation | seed | epochs (best) | train time | train mem | "
        "inference (bs1 / bs64) | val top-1 | 95% CI | ECE @T | corrupted mean | OOD AUROC | config |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in sorted((ROOT / "experiments").iterdir()):
        rep = d / "val_report.json"
        if not rep.exists():
            continue
        r = json.loads(rep.read_text(encoding="utf-8"))
        c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        hist = list(csv.DictReader((d / "history.csv").read_text(encoding="utf-8").splitlines()))
        train_min = sum(float(h["epoch_s"]) for h in hist) / 60
        mem_gb = max(float(h["max_mem_MB"]) for h in hist) / 1024
        model = c.get("model", {})
        arch = ARCH.get(model.get("arch"), model.get("arch"))
        if model.get("head") in ("mlp", "legacy"):
            arch += " + MLP"
        if c.get("train", {}).get("freeze_epochs", 1) == 0 and model.get("pretrained", True) and model.get("head") != "legacy":
            arch += " (no freeze)"
        if model.get("pretrained") is False:
            arch += " (scratch)"
        aug = c.get("aug", {})
        augs = [AUG[k] for k in AUG if k in aug] or ["base"]
        if c.get("ssl") or "fixmatch" in d.name.lower():
            augs.append("FixMatch")
        rob = r.get("robustness_val", {}).get("_mean_corrupted_acc")
        lo, hi = r["val"]["accuracy_ci95"]
        lat = r["latency"]
        auroc = r["ood"]["caltech_ood_val"]["mahalanobis"]["auroc"]
        rows.append(
            f"| `{d.name}` | {arch} | {c['data']['img_size']} | {' + '.join(augs)} | {c.get('seed', '—')} | "
            f"{len(hist)} ({r['best_epoch']}) | {train_min:.1f} min | {mem_gb:.1f} GB | "
            f"{lat['bs1_ms']:.1f} / {lat['bs64_ms']:.1f} ms | {pct(r['val']['accuracy'])} | "
            f"{pct(lo)}–{pct(hi)} | {f3(r['val_temp_scaled']['ece'])} | {pct(rob)} | {f3(auroc)} | "
            f"[yaml](experiments/{d.name}/config.yaml) |"
        )
    return rows


def render() -> str:
    ft = json.loads(FINAL_TEST.read_text(encoding="utf-8"))
    source = FINAL_TEST.relative_to(ROOT).as_posix()
    v2 = ft["manifest"]
    lines = [
        "# Model Zoo and Baselines",
        "",
        "<!-- Generated by tools/make_model_zoo.py from committed result files. Do not edit by hand. -->",
        "",
        "## Introduction",
        "",
        "This file documents the STL-10 classifiers trained in this repository: the released models, scored on the",
        "official test set, and every baseline run used to choose them, scored on the validation split only.",
        "",
        "## Common settings",
        "",
        "* Task: 10-class image classification on [STL-10](https://ai.stanford.edu/~acoates/stl10/)"
        " (airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck).",
        "* Data split: the 5,000 labelled STL-10 images are split once into 4,500 train / 500 val"
        " ([`datasets/splits/stl10_trainval_v1.json`](datasets/splits/stl10_trainval_v1.json)), group-aware so that"
        " near-duplicates stay on one side. The 8,000 official test images are read only by the"
        " final-test scripts, after a model is frozen. v1 was scored twice: alone, and again in the joint run with v0 and v2"
        " ([access log](reports/test_access_log.jsonl)); both runs gave the same confusion matrix.",
        "* Backbones are initialised from torchvision ImageNet-1k weights unless marked *scratch*.",
        "* Hardware: Kaggle, 2× NVIDIA T4, PyTorch DDP, AMP fp16, 64 images per GPU. Library versions per batch:"
        " `experiments/kaggle_versions_exp_*.txt`.",
        "* Training time is the sum of training-epoch wall times until early stopping (validation not included)."
        " Train memory is peak `torch.cuda.max_memory_allocated` on one GPU.",
        "* Inference time is the forward pass on one T4 in fp16 at the model's input size, batch 1 and batch 64,"
        " without data loading.",
        "* *ECE @T*: expected calibration error (15 bins) after temperature scaling fitted on the validation split.",
        "* *Corrupted mean*: mean top-1 over 25 corrupted copies of the evaluation set (noise, blur, JPEG, low resolution,"
        " lighting, occlusion, rotation, flips); definitions in"
        " [`evaluation/robustness.py`](evaluation/robustness.py).",
        "* *OOD AUROC*: Mahalanobis score on penultimate features. Released models: Caltech-101 OOD_TEST categories;"
        " baselines: Caltech-101 OOD_VAL categories. The two halves share no category.",
        "* Confidence intervals are 95% bootstrap intervals.",
        "",
        "## Released models",
        "",
        "Official STL-10 test set (8,000 images) and four external sets, mapped to the STL-10 classes. All numbers are",
        f"from one run of the same code on the same images: [`{source}`]({source}).",
        "Columns show plain accuracy (share of all images) unless the header says *balanced* (mean recall over classes).",
        "",
        *released_table(ft),
        "",
        "* v0 is the original checkpoint. It was selected on the test set by its author, so its test score is",
        "  optimistic by construction. It has no temperature scaling and no abstention threshold.",
        f"* v1 and v2 use temperature scaling (v2: T = {v2['temperature']:.3f}) and abstain when the OOD score is below"
        " a threshold set for 95% coverage of validation images. The score is the negative squared Mahalanobis distance to the"
        " nearest class mean, so higher means more typical.",
        "* External sets: CIFAR-10 test without `frog`, which STL-10 does not have (9,000 images, upscaled from 32 px), Caltech-101 images of"
        " STL-10 classes (1,528), Imagewoof dog breeds as `dog` (3,929), Open Images test crops after deduplication"
        " against STL-10 (4,529).",
        "* ConvNeXt-T @160: 27.8 M parameters, 6.9 ms at batch 1 and 52 ms at batch 64 on one T4 (fp16).",
        "",
        "### Per-class F1 on the STL-10 test set",
        "",
        *per_class_table(ft),
        "",
        "### Robustness by corruption family (STL-10 test, top-1)",
        "",
        *robustness_table(ft),
        "",
        "### Out-of-distribution detection",
        "",
        "*ID coverage*: share of the 8,000 test images answered. *Selective acc.*: accuracy among the answered images only.",
        "*OOD accepted*: share of the OOD images answered instead of rejected (1,400 Caltech-101, 300 synthetic).",
        "",
        *ood_table(ft),
        "",
        "## Baselines",
        "",
        "Every run in [`experiments/`](experiments/), scored on the 500-image validation split. These runs were used",
        "for model selection; their checkpoints are not distributed. Validation accuracy saturates near 99% for every",
        "pretrained backbone (95% CI about ±1–2 pp), so ties were broken by robustness, calibration and OOD detection.",
        "The full protocol and notes per run are in [`EXPERIMENTS.md`](EXPERIMENTS.md).",
        "",
        "Augmentation keys: *base* = RandomResizedCrop + ColorJitter + flip; *Degr* = synthetic blur, downscale, noise"
        " and JPEG; *legacy* = the v0 recipe at 96 px.",
        "",
        *baseline_rows(),
        "",
        "v2 was trained with a separate pipeline on Open Images crops"
        " (branch [`experiment/v2-openimages`](https://github.com/freeknowledge2/Object-Recognition/tree/experiment/v2-openimages));"
        " its runs are described in [`reports/v2/V2_REPORT.md`](reports/v2/V2_REPORT.md).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if MODEL_ZOO.md differs from the generated text")
    args = ap.parse_args()
    text = render()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print("MODEL_ZOO.md is out of date: run python tools/make_model_zoo.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
