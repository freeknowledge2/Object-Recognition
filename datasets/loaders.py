from __future__ import annotations
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset
from .stl10 import to_hwc


class ArrayDataset(Dataset):
    """uint8 HWC array (or lazy CWH memmap when cwh=True) -> transformed tensor."""
    def __init__(self, X, y=None, transform=None, cwh=False, n_views=1, transforms=None):
        self.X, self.y, self.t, self.cwh = X, y, transform, cwh
        self.transforms = transforms   # list of transforms -> returns tuple of views (FixMatch)
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        a = to_hwc(self.X[i]) if self.cwh else self.X[i]
        im = Image.fromarray(a)
        if self.transforms is not None:
            views = tuple(t(im) for t in self.transforms)
            return views + ((self.y[i],) if self.y is not None else (i,))
        x = self.t(im)
        return (x, int(self.y[i])) if self.y is not None else (x, i)


class PathDataset(Dataset):
    def __init__(self, paths, ys, transform):
        self.p, self.y, self.t = list(paths), list(ys) if ys is not None else [-1] * len(paths), transform
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        return self.t(Image.open(self.p[i]).convert("RGB")), self.y[i]
