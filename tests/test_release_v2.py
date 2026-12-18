"""v2 release package tests. The v2 weights are in git (float16 safetensors), so these tests need no downloads."""
import hashlib, json, os
from pathlib import Path
import numpy as np, pytest, yaml
from datasets import stl10

REL = Path(__file__).resolve().parents[1] / "release" / "convnext_t160_v2"


def test_v2_metadata_and_weights_hash():
    cfg = yaml.safe_load((REL / "model_config.yaml").read_text())
    cm = json.loads((REL / "class_mapping.json").read_text())
    assert [cm[str(i)] for i in range(10)] == stl10.CLASSES
    man = json.loads((REL.parents[1] / "reports" / "frozen" / f"{cfg['manifest_id']}.json").read_text())
    assert cfg["temperature"] == man["temperature"] and cfg["abstention"]["threshold"] == man["ood_threshold"]
    w = REL / cfg["weights_file"]
    if w.stat().st_size < 1000:
        pytest.skip("weights file is a pointer, not the real file")
    assert hashlib.sha256(w.read_bytes()).hexdigest() == cfg["weights_file_sha256"]


def test_v2_predictor_outputs():
    from PIL import Image
    from release.predict import Predictor
    pr = Predictor(REL)
    rng = np.random.default_rng(0); imgs = [Image.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)) for _ in range(2)]
    out = pr(imgs); out2 = pr(imgs)
    for r, r2 in zip(out, out2):
        assert set(r) >= {"class", "probability", "abstain", "ood_score"} and r["class"] in stl10.CLASSES
        assert abs(sum(r["probs"].values()) - 1) < 1e-5 and r == r2


@pytest.mark.skipif(not os.environ.get("STL10_DIR"), reason="needs STL10_DIR")
def test_v2_predictor_on_val_images():
    from PIL import Image
    from release.predict import Predictor
    X, y = stl10.load_split(os.environ["STL10_DIR"], "val"); pr = Predictor(REL)
    out = pr([Image.fromarray(np.asarray(x)) for x in X[:40]])
    assert np.mean([stl10.CLASSES.index(r["class"]) == t for r, t in zip(out, y[:40])]) >= 0.95
