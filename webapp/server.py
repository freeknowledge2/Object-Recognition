"""FastAPI backend of the model test bench.

Every model the repository knows about is listed; a model whose weights are missing is shown as unavailable
with the command that installs it. Models are loaded on first use and kept in memory.
"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
MAX_UPLOAD = 25 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 60_000_000


@dataclass
class ModelSpec:
    id: str
    name: str
    arch: str
    summary: str
    weights: Path
    kind: str                 # "release" (Predictor package) or "legacy" (original SmartModel checkpoint)
    stl10_test: float         # official STL-10 test accuracy, from release/convnext_t160_v2/evaluation_report.md
    cifar10: float
    install: str
    tags: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.weights.is_file() and self.weights.stat().st_size > 1000   # < 1 kB = Git LFS pointer


SPECS = [
    ModelSpec("v2", "v2", "ConvNeXt-Tiny, 160 px", "Current release, trained on STL-10 plus Open Images crops",
              ROOT / "release/convnext_t160_v2/best_model.pt", "release", 98.95, 95.69,
              "git lfs pull --include=release/convnext_t160_v2/best_model.pt", ["calibrated", "abstains on unknowns"]),
    ModelSpec("v1", "v1", "ConvNeXt-Tiny, 160 px", "Trained on STL-10 only, with degradation and MixUp augmentation",
              ROOT / "release/convnext_t160_v1/best_model.pt", "release", 98.88, 91.21,
              "Download best_model.pt from huggingface.co/jd73ydjia/stl10-convnext-tiny-160 "
              "into release/convnext_t160_v1/", ["calibrated", "abstains on unknowns"]),
    ModelSpec("v0", "v0", "ResNet-50, 96 px", "The original model from gui_classifier.py, input squashed to 96 px",
              ROOT / "best_model_STL10.pt", "legacy", 91.96, 33.17,
              "git lfs pull --include=best_model_STL10.pt", ["uncalibrated", "no unknown detection"]),
]


class LegacyPredictor:
    """The original SmartModel (ResNet-50 + 3-layer head), exactly as gui_classifier.py ran it."""

    def __init__(self, path: Path, device: torch.device):
        from torchvision import models, transforms
        import torch.nn as nn
        net = models.resnet50(weights=None)
        net.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.3),
                               nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.2), nn.Linear(256, 10))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        sd = {k.removeprefix("backbone."): v for k, v in sd.items()}
        net.load_state_dict(sd)
        self.model, self.device = net.to(device).eval(), device
        self.tf = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor(),
                                      transforms.Normalize((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713))])

    @torch.no_grad()
    def __call__(self, images):
        x = torch.stack([self.tf(im.convert("RGB")) for im in images]).to(self.device)
        p = torch.softmax(self.model(x).float(), 1).cpu().numpy()
        return [{"class": CLASSES[int(pi.argmax())], "probability": float(pi.max()), "ood_score": None,
                 "abstain": False, "probs": dict(zip(CLASSES, map(float, pi)))} for pi in p]


# ---------------------------------------------------------------- stress tests
def _noise(im, s):
    a = np.asarray(im, dtype=np.float32)
    a += np.random.default_rng(0).normal(0, 9 * s, a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def _lowres(im, s):
    w, h = im.size
    k = max(1.0, min(w, h) / (80, 56, 40, 28, 20)[s - 1])      # shorter side shrinks to 80 … 20 px
    return im.resize((max(4, round(w / k)), max(4, round(h / k))), Image.BILINEAR).resize((w, h), Image.BILINEAR)


def _jpeg(im, s):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=max(2, 40 - 8 * s))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _occlude(im, s):
    im = im.copy()
    w, h = im.size
    side = int(min(w, h) * (0.12 + 0.1 * s))
    x0, y0 = (w - side) // 2, (h - side) // 2
    ImageDraw.Draw(im).rectangle([x0, y0, x0 + side, y0 + side], fill=(128, 128, 128))
    return im


CORRUPTIONS = {
    "none": lambda im, s: im,
    "blur": lambda im, s: im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 160 * s)),
    "noise": _noise,
    "lowres": _lowres,
    "jpeg": _jpeg,
    "dark": lambda im, s: ImageEnhance.Brightness(im).enhance(1 - 0.17 * s),
    "occlude": _occlude,
}


def _thumb_data_url(im: Image.Image, side=640) -> str:
    im = im.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- app
def create_app(device: str | None = None) -> FastAPI:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    specs = {s.id: s for s in SPECS}
    loaded: dict[str, object] = {}
    lock = threading.Lock()
    app = FastAPI(title="STL-10 model test bench", docs_url="/api/docs", redoc_url=None)

    def get(mid: str):
        if mid not in specs:
            raise HTTPException(404, f"unknown model {mid!r}")
        s = specs[mid]
        if not s.available:
            raise HTTPException(409, f"weights for {mid} are not installed: {s.install}")
        with lock:
            if mid not in loaded:
                if s.kind == "release":
                    from release.predict import Predictor
                    loaded[mid] = Predictor(s.weights.parent, str(dev))
                else:
                    loaded[mid] = LegacyPredictor(s.weights, dev)
            return loaded[mid]

    @app.get("/api/models")
    def models():
        return {"device": str(dev), "torch": torch.__version__, "classes": CLASSES,
                "corruptions": [c for c in CORRUPTIONS if c != "none"],
                "models": [{"id": s.id, "name": s.name, "arch": s.arch, "crop": s.kind == "release", "summary": s.summary, "available": s.available,
                            "loaded": s.id in loaded, "kind": s.kind, "stl10_test": s.stl10_test,
                            "cifar10": s.cifar10, "install": s.install, "tags": s.tags} for s in SPECS]}

    def read_image(file: UploadFile) -> Image.Image:
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "image is larger than 25 MB")
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            return im.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(415, "not a readable image")

    def run(mids: str, images: list[Image.Image]):
        """Every requested model on every image. Returns one list of model results per image."""
        out = [[] for _ in images]
        for mid in [m for m in mids.split(",") if m][:len(specs)]:
            pr = get(mid)
            t0 = time.perf_counter()
            rs = pr(images)
            ms = (time.perf_counter() - t0) * 1000 / len(images)
            for slot, r in zip(out, rs):
                slot.append({"model": mid, "class": r["class"], "probability": r["probability"],
                             "abstain": bool(r["abstain"]), "ood_score": r["ood_score"],
                             "probs": [r["probs"][c] for c in CLASSES], "ms": round(ms, 1)})
        return out

    @app.post("/api/predict")
    def predict(file: UploadFile = File(...), models: str = Form("v2"),
                corruption: str = Form("none"), severity: int = Form(3)):
        """One image, one corruption level."""
        if corruption not in CORRUPTIONS:
            raise HTTPException(400, f"unknown corruption {corruption!r}")
        severity = min(5, max(1, severity))
        im = read_image(file)
        w, h = im.size
        im = CORRUPTIONS[corruption](im, severity)
        return {"width": w, "height": h, "corruption": corruption, "severity": severity,
                "preview": _thumb_data_url(im) if corruption != "none" else None, "results": run(models, [im])[0]}

    @app.post("/api/sweep")
    def sweep(file: UploadFile = File(...), models: str = Form("v2"), corruption: str = Form("blur")):
        """One image at every level of one corruption: clean (0) and severity 1 to 5, in one batch per model."""
        if corruption not in CORRUPTIONS or corruption == "none":
            raise HTTPException(400, f"unknown corruption {corruption!r}")
        im = read_image(file)
        w, h = im.size
        ims = [im] + [CORRUPTIONS[corruption](im, s) for s in range(1, 6)]
        res = run(models, ims)
        return {"width": w, "height": h, "corruption": corruption,
                "levels": [{"severity": s, "preview": _thumb_data_url(x, 360) if s else None, "results": r}
                           for s, (x, r) in enumerate(zip(ims, res))]}

    @app.exception_handler(HTTPException)
    def http_error(_, e: HTTPException):
        return JSONResponse({"error": e.detail}, status_code=e.status_code)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app
