"""Train/eval transforms built from config. Every augmentation is opt-in so ablations change
exactly one thing at a time. Eval preprocessing preserves aspect ratio (resize short side + centre crop)."""
from __future__ import annotations
import io, random
import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms as T


class RandomGaussianBlur:
    def __init__(self, p=0.3, radius=(0.1, 2.0)): self.p, self.r = p, radius
    def __call__(self, im):
        return im.filter(ImageFilter.GaussianBlur(random.uniform(*self.r))) if random.random() < self.p else im


class RandomNoise:
    def __init__(self, p=0.3, sigma=(2, 30)): self.p, self.s = p, sigma
    def __call__(self, im):
        if random.random() >= self.p: return im
        a = np.asarray(im).astype(np.float32) + np.random.normal(0, random.uniform(*self.s), np.asarray(im).shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


class RandomDownsample:
    def __init__(self, p=0.3, min_side=(20, 80)): self.p, self.m = p, min_side
    def __call__(self, im):
        if random.random() >= self.p: return im
        w, h = im.size; s = random.randint(*self.m) / max(w, h)
        small = im.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


class RandomJPEG:
    def __init__(self, p=0.3, q=(10, 90)): self.p, self.q = p, q
    def __call__(self, im):
        if random.random() >= self.p: return im
        b = io.BytesIO(); im.save(b, "JPEG", quality=random.randint(*self.q)); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def eval_transform(size: int, mean, std, mode="resize_crop"):
    if mode == "squash":   # legacy behaviour, kept only for baseline reproduction
        return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])
    return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                      T.ToTensor(), T.Normalize(mean, std)])


def train_transform(size: int, mean, std, aug: dict):
    t = []
    if aug.get("legacy"):   # the original repo's documented recipe
        t += [T.Resize((size, size)), T.RandomCrop(size, padding=size // 8), T.RandomHorizontalFlip(),
              T.RandomRotation(15), T.ColorJitter(0.3, 0.3, 0.3, 0.1), T.RandomGrayscale(0.1)]
    else:
        t += [T.RandomResizedCrop(size, scale=tuple(aug.get("rrc_scale", [0.35, 1.0])),
                                  interpolation=T.InterpolationMode.BICUBIC), T.RandomHorizontalFlip()]
        if aug.get("color_jitter"):
            cj = aug["color_jitter"]; t.append(T.RandomApply([T.ColorJitter(*cj)], p=0.8))
        if aug.get("randaugment"):
            t.append(T.RandAugment(num_ops=aug["randaugment"].get("n", 2), magnitude=aug["randaugment"].get("m", 9)))
        deg = aug.get("degradations")
        if deg:  # applied on PIL before tensor conversion
            t += [RandomGaussianBlur(deg.get("blur_p", 0.25)), RandomDownsample(deg.get("down_p", 0.25)),
                  RandomNoise(deg.get("noise_p", 0.25)), RandomJPEG(deg.get("jpeg_p", 0.2))]
            if deg.get("rotate_p"):
                t.append(T.RandomApply([T.RandomRotation(deg.get("rotate_deg", 30))], p=deg["rotate_p"]))
        if aug.get("grayscale_p"):
            t.append(T.RandomGrayscale(aug["grayscale_p"]))
    t += [T.ToTensor(), T.Normalize(mean, std)]
    if aug.get("random_erasing"):
        t.append(T.RandomErasing(p=aug["random_erasing"], value="random"))
    return T.Compose(t)


def strong_weak_pair(size, mean, std):
    """FixMatch weak / strong views."""
    weak = T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                      T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
    strong = T.Compose([T.RandomResizedCrop(size, scale=(0.35, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                        T.RandomHorizontalFlip(), T.RandAugment(2, 10), T.ToTensor(), T.Normalize(mean, std),
                        T.RandomErasing(p=0.5, value="random")])
    return weak, strong
