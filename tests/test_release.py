"""Release package tests. Weights are on Hugging Face: set RELEASE_WEIGHTS to the downloaded best_model.pt to best_model.pt (tests skip otherwise)."""
import json, os, shutil
from pathlib import Path
import numpy as np, pytest, yaml
from datasets import stl10

REL = Path(__file__).resolve().parents[1] / "release" / "convnext_t160_v1"
W = os.environ.get("RELEASE_WEIGHTS")


def test_release_metadata_consistent():
    cfg = yaml.safe_load((REL / "model_config.yaml").read_text())
    cm = json.loads((REL / "class_mapping.json").read_text())
    assert [cm[str(i)] for i in range(10)] == stl10.CLASSES
    man = json.loads((REL.parents[1] / "reports" / "frozen" / f"{cfg['manifest_id']}.json").read_text())
    assert cfg["temperature"] == man["temperature"] and cfg["abstention"]["threshold"] == man["ood_threshold"]
    st = np.load(REL / "ood_stats.npz"); assert st["mu"].shape[0] == 10 and st["P"].shape[0] == st["P"].shape[1] == st["mu"].shape[1]
    pp = json.loads((REL / "preprocessing.json").read_text()); assert pp["center_crop"] == cfg["img_size"]


@pytest.mark.skipif(not W, reason="RELEASE_WEIGHTS not set")
def test_predictor_outputs(tmp_path):
    from PIL import Image
    from release.predict import Predictor
    d = tmp_path / "rel"; shutil.copytree(REL, d); shutil.copy(W, d / "best_model.pt")
    pr = Predictor(d)
    rng = np.random.default_rng(0); imgs = [Image.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)) for _ in range(2)]
    out = pr(imgs); out2 = pr(imgs)
    for r, r2 in zip(out, out2):
        assert set(r) >= {"class", "probability", "abstain", "ood_score"} and r["class"] in stl10.CLASSES
        assert abs(sum(r["probs"].values()) - 1) < 1e-5 and r == r2          # calibrated probs, deterministic


@pytest.mark.skipif(not W or not os.environ.get("STL10_DIR"), reason="needs RELEASE_WEIGHTS and STL10_DIR")
def test_predictor_on_val_images(tmp_path):
    from PIL import Image
    from release.predict import Predictor
    d = tmp_path / "rel"; shutil.copytree(REL, d); shutil.copy(W, d / "best_model.pt")
    X, y = stl10.load_split(os.environ["STL10_DIR"], "val"); pr = Predictor(d)
    out = pr([Image.fromarray(np.asarray(x)) for x in X[:40]])
    assert np.mean([stl10.CLASSES.index(r["class"]) == t for r, t in zip(out, y[:40])]) >= 0.95
