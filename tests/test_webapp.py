"""Web test bench API tests. Needs fastapi + httpx; model tests skip when v2 weights are an LFS pointer."""
import io
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi"); pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from webapp.server import CLASSES, SPECS, create_app

client = TestClient(create_app("cpu"))
v2 = next(s for s in SPECS if s.id == "v2")


def _png(size=(120, 90)):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (*size[::-1], 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_models_listing_and_index():
    j = client.get("/api/models").json()
    assert j["classes"] == CLASSES and {m["id"] for m in j["models"]} == {"v0", "v1", "v2"}
    assert client.get("/").status_code == 200 and "Test bench" in client.get("/").text


def test_rejects_non_images_and_unknown_inputs():
    assert client.post("/api/predict", files={"file": ("x.txt", b"hello")}).status_code == 415
    assert client.post("/api/predict", files={"file": ("a.png", _png())}, data={"corruption": "x"}).status_code == 400
    assert client.post("/api/predict", files={"file": ("a.png", _png())}, data={"models": "nope"}).status_code == 404


@pytest.mark.skipif(not v2.available, reason="run git lfs pull for v2 weights")
@pytest.mark.parametrize("corruption", ["none", "blur", "noise", "lowres", "jpeg", "dark", "occlude"])
def test_predict_v2(corruption):
    r = client.post("/api/predict", files={"file": ("a.png", _png())},
                    data={"models": "v2", "corruption": corruption, "severity": "5"})
    assert r.status_code == 200, r.text
    j = r.json(); res = j["results"][0]
    assert (j["width"], j["height"]) == (120, 90) and res["class"] in CLASSES
    assert abs(sum(res["probs"]) - 1) < 1e-4 and isinstance(res["abstain"], bool)
    assert (j["preview"] is None) == (corruption == "none")


@pytest.mark.skipif(not v2.available, reason="run git lfs pull for v2 weights")
def test_sweep_v2():
    r = client.post("/api/sweep", files={"file": ("a.png", _png())}, data={"models": "v2", "corruption": "lowres"})
    assert r.status_code == 200, r.text
    lv = r.json()["levels"]
    assert [x["severity"] for x in lv] == [0, 1, 2, 3, 4, 5]
    assert lv[0]["preview"] is None and all(x["preview"] for x in lv[1:])
    assert all(x["results"][0]["class"] in CLASSES for x in lv)
    assert client.post("/api/sweep", files={"file": ("a.png", _png())}, data={"corruption": "none"}).status_code == 400
