"""Fast unit tests (CPU, no downloads except where STL10_DIR is set).  pytest -q tests"""
import json, os
from pathlib import Path
import numpy as np, pytest, torch
from datasets import stl10
from datasets.transforms import eval_transform, train_transform
from models.factory import Classifier, IMAGENET_MEAN, IMAGENET_STD
from evaluation import calibration, ood

DATA = os.environ.get("STL10_DIR")


def test_class_mapping_order():
    assert stl10.CLASSES == ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]


def test_frozen_split_disjoint_and_balanced():
    s = stl10.load_frozen_split()
    tr, va = set(s["train"]), set(s["val"])
    assert not tr & va and len(tr) == 4500 and len(va) == 500 and tr | va == set(range(5000))


def test_test_set_is_sealed():
    with pytest.raises(PermissionError):
        stl10.load_split(DATA or "/nonexistent", "test")


@pytest.mark.parametrize("arch", ["resnet50", "efficientnet_v2_s", "convnext_tiny"])
@pytest.mark.parametrize("head", ["linear", "mlp"])
def test_model_shapes(arch, head):
    m = Classifier(arch, head=head, pretrained=False).eval()
    x = torch.randn(2, 3, 96, 96)
    assert m(x).shape == (2, 10) and m.features(x).shape == (2, m.feat_dim)


def test_transforms_shape():
    from PIL import Image
    im = Image.fromarray(np.zeros((300, 200, 3), np.uint8))
    assert eval_transform(160, IMAGENET_MEAN, IMAGENET_STD)(im).shape == (3, 160, 160)
    assert train_transform(96, IMAGENET_MEAN, IMAGENET_STD, {"randaugment": {}, "degradations": {}, "random_erasing": 0.25})(im).shape == (3, 96, 96)


def test_deterministic_eval():
    m = Classifier("resnet50", pretrained=False).eval(); x = torch.randn(4, 3, 96, 96)
    with torch.no_grad(): assert torch.equal(m(x), m(x))


def test_temperature_and_ood_metrics():
    rng = np.random.default_rng(0); logits = rng.normal(size=(500, 10)) * 5; y = rng.integers(0, 10, 500)
    T = calibration.fit_temperature(logits, y); assert T > 1      # random labels -> soften
    assert abs(ood.auroc(np.ones(10), np.zeros(10)) - 1) < 1e-9


@pytest.mark.skipif(not DATA, reason="set STL10_DIR to run data-integrity tests")
def test_data_hashes():
    h = stl10.verify(DATA); assert h["train_X.bin"] == stl10.SHA256["train_X.bin"]


def test_config_override_scientific_notation(tmp_path):
    from training.train import load_config
    c = load_config("configs/resnet50.yaml", ["train.optim.lr_backbone=1e-3", "data.img_size=160", "model.head=mlp"])
    assert c["train"]["optim"]["lr_backbone"] == 1e-3 and c["data"]["img_size"] == 160 and c["model"]["head"] == "mlp"


def test_all_configs_load_without_malformed_keys():
    from training.train import load_config
    for f in sorted(Path("configs").glob("*.yaml")):
        cfg = load_config(f)
        for k, v in (cfg.get("aug") or {}).items():
            if isinstance(v, dict):
                assert all(x is not None for x in v.values()), (f, k, v)
    c = load_config("configs/fixmatch_convnext.yaml")
    assert c["ssl"]["T"] == 0.5 and c["model"]["arch"] == "convnext_tiny" and c["data"]["img_size"] == 160
