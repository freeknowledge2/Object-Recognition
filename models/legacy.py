"""The original architecture, unchanged (copied from predict_simple.py) so the original
checkpoint can be loaded and re-evaluated without touching the original files."""
import torch.nn as nn
from torchvision import models


class SmartModel(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=None)
        n = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(n, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.2), nn.Linear(256, 10))
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)


LEGACY_PREPROCESS = {"resize": [96, 96], "mode": "squash",
                     "mean": [0.4467, 0.4398, 0.4066], "std": [0.2603, 0.2566, 0.2713]}
