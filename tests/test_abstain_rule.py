"""Decision rule of release/predict.py and what the generated documentation says about it. No weights needed."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from datasets import external, stl10
from release.predict import Predictor

ROOT = Path(__file__).resolve().parents[1]


class ConstantFeatures:
    """Stands in for the network: every image gets the same two features."""

    def __init__(self, features):
        self.f = torch.tensor([features], dtype=torch.float64)

    def features(self, x):
        return self.f.repeat(len(x), 1)

    def head(self, f):
        return torch.zeros(len(f), 2)


def predictor(features, threshold):
    p = object.__new__(Predictor)
    p.model, p.device, p.classes = ConstantFeatures(features), torch.device("cpu"), ["a", "b"]
    p.tf = lambda im: torch.zeros(1)
    p.mu, p.P = np.array([[0.0, 0.0], [10.0, 0.0]]), np.diag([1.0, 4.0])
    p.T, p.thr = 1.0, threshold
    return p


def test_score_is_the_negative_squared_distance_to_the_nearest_mean():
    out = predictor([1.0, 2.0], -100.0)([Image.new("RGB", (4, 4))])[0]
    assert out["ood_score"] == -(1 * 1 ** 2 + 4 * 2 ** 2) == -17.0


@pytest.mark.parametrize("threshold, abstains", [(-18.0, False), (-17.0, False), (-16.0, True)])
def test_abstains_only_below_the_threshold(threshold, abstains):
    assert predictor([1.0, 2.0], threshold)([Image.new("RGB", (4, 4))])[0]["abstain"] is abstains


def zoo():
    spec = importlib.util.spec_from_file_location("make_model_zoo", ROOT / "tools" / "make_model_zoo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_zoo_text_is_portable_and_repeatable():
    z = zoo()
    text = z.render()
    assert text == z.render() and "\\" not in text
    assert z.OUT.read_bytes().decode("utf-8").replace("\r\n", "\n") == text


def test_model_zoo_names_the_excluded_cifar_class_and_the_right_direction():
    text = zoo().render()
    cifar = {"airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"}
    (excluded,) = cifar - set(external.CIFAR10_MAP)
    assert f"CIFAR-10 test without `{excluded}`" in text
    assert set(range(10)) - set(external.CIFAR10_MAP.values()) == {stl10.CLASSES.index("monkey")}
    assert "abstain above" not in text and "below" in text
