"""Deterministic corruption benchmark (same definitions as the audit). Corruptions are applied to
the original 96x96 STL-10 image before the model's own eval preprocessing, so different input
resolutions/preprocessings are compared on identical degraded pixels."""
from __future__ import annotations
import io, numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def _noise(s):
    def f(im, r):
        a = np.asarray(im).astype(np.float32) + r.normal(0, s, np.asarray(im).shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return f


def _jpeg(q):
    def f(im, r):
        b = io.BytesIO(); im.save(b, "JPEG", quality=q); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return f


def _occl(frac):
    def f(im, r):
        a = np.asarray(im).copy(); s = int(a.shape[0] * np.sqrt(frac)); x0, y0 = r.integers(0, a.shape[0] - s + 1, 2)
        a[y0:y0 + s, x0:x0 + s] = 127; return Image.fromarray(a)
    return f


def _down(res): return lambda im, r: im.resize((res, res), Image.BILINEAR).resize(im.size, Image.BILINEAR)
def _gamma(g): return lambda im, r: Image.fromarray((255 * (np.asarray(im) / 255.0) ** g).astype(np.uint8))


CORRUPTIONS = {
    "clean": lambda im, r: im,
    "gauss_noise_s10": _noise(10), "gauss_noise_s25": _noise(25), "gauss_noise_s50": _noise(50),
    "blur_r1": lambda im, r: im.filter(ImageFilter.GaussianBlur(1)), "blur_r2": lambda im, r: im.filter(ImageFilter.GaussianBlur(2)),
    "jpeg_q30": _jpeg(30), "jpeg_q10": _jpeg(10),
    "lowres_48": _down(48), "lowres_32": _down(32), "lowres_24": _down(24),
    "dark_b0.4": lambda im, r: ImageEnhance.Brightness(im).enhance(0.4), "dark_b0.2": lambda im, r: ImageEnhance.Brightness(im).enhance(0.2),
    "bright_b1.8": lambda im, r: ImageEnhance.Brightness(im).enhance(1.8),
    "low_contrast_0.3": lambda im, r: ImageEnhance.Contrast(im).enhance(0.3), "underexposed_gamma2.5": _gamma(2.5),
    "grayscale": lambda im, r: ImageOps.grayscale(im).convert("RGB"),
    "occlusion_25pct": _occl(0.25), "occlusion_50pct": _occl(0.5),
    "center_crop_zoom_60pct": lambda im, r: im.crop((19, 19, 77, 77)),
    "rotate_15": lambda im, r: im.rotate(15, resample=Image.BILINEAR), "rotate_45": lambda im, r: im.rotate(45, resample=Image.BILINEAR),
    "rotate_90": lambda im, r: im.rotate(90), "rotate_180": lambda im, r: im.rotate(180),
    "hflip": lambda im, r: ImageOps.mirror(im), "vflip": lambda im, r: ImageOps.flip(im),
}
# Summary groups (Phase 3 ablation targets)
GROUPS = {"blur": ["blur_r1", "blur_r2"], "noise": ["gauss_noise_s10", "gauss_noise_s25", "gauss_noise_s50"],
          "occlusion": ["occlusion_25pct", "occlusion_50pct"], "lowres": ["lowres_48", "lowres_32", "lowres_24"],
          "light": ["dark_b0.4", "dark_b0.2", "bright_b1.8", "low_contrast_0.3", "underexposed_gamma2.5"],
          "geometry": ["rotate_45", "rotate_90", "rotate_180", "vflip", "center_crop_zoom_60pct"]}


def corrupt_all(X: np.ndarray, name: str, seed=1):
    r = np.random.default_rng(seed); f = CORRUPTIONS[name]
    return [f(Image.fromarray(a), r) for a in X]


def evaluate(predict_fn, X, y, names=None):
    """predict_fn(list[PIL]) -> probs. Returns per-corruption accuracy/confidence + group means."""
    names = names or list(CORRUPTIONS); res = {}; p0 = None
    for n in names:
        P = predict_fn(corrupt_all(X, n)); pred = P.argmax(1)
        if n == "clean": p0 = pred
        res[n] = {"acc": float((pred == y).mean()), "mean_conf": float(P.max(1).mean()),
                  "agree_with_clean": float((pred == p0).mean()) if p0 is not None else None}
    clean = res.get("clean", {}).get("acc")
    res["_groups"] = {g: float(np.mean([res[k]["acc"] for k in ks if k in res])) for g, ks in GROUPS.items()
                      if any(k in res for k in ks)}
    res["_mean_corrupted_acc"] = float(np.mean([v["acc"] for k, v in res.items() if not k.startswith("_") and k != "clean"]))
    return res
