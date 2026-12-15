"""Model zoo. All backbones come from torchvision (ImageNet-1k weights) so no extra deps.
Each model exposes: .backbone (feature extractor -> pooled features), .head (classifier),
.forward(x) -> logits, .features(x) -> penultimate features (used for Mahalanobis OOD)."""
from __future__ import annotations
import torch, torch.nn as nn
from torchvision import models as tvm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_BACKBONES = {
    # name: (constructor, weights enum name, feature dim)
    "resnet50": (tvm.resnet50, "ResNet50_Weights", "IMAGENET1K_V2", 2048),
    "efficientnet_v2_s": (tvm.efficientnet_v2_s, "EfficientNet_V2_S_Weights", "IMAGENET1K_V1", 1280),
    "convnext_tiny": (tvm.convnext_tiny, "ConvNeXt_Tiny_Weights", "IMAGENET1K_V1", 768),
}


class Classifier(nn.Module):
    def __init__(self, arch: str, num_classes=10, head="linear", pretrained=True, drop=0.2, hidden=512, weights_name=None):
        super().__init__()
        ctor, wenum, wname, dim = _BACKBONES[arch]
        wname = weights_name or wname
        weights = getattr(tvm, wenum)[wname] if pretrained else None
        net = ctor(weights=weights)
        if arch == "resnet50":
            net.fc = nn.Identity()
        elif arch == "efficientnet_v2_s":
            net.classifier = nn.Identity()
        elif arch == "convnext_tiny":
            net.classifier[2] = nn.Identity()   # keep LayerNorm2d + Flatten
        self.backbone = net
        self.arch, self.feat_dim = arch, dim
        if head == "linear":
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, num_classes))
        elif head == "mlp":      # "improved head": single hidden layer, LayerNorm, GELU
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(drop), nn.Linear(dim, hidden), nn.GELU(),
                                      nn.Dropout(drop), nn.Linear(hidden, num_classes))
        elif head == "legacy":   # same shape as the original SmartModel head
            self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, 512), nn.ReLU(), nn.BatchNorm1d(512),
                                      nn.Dropout(0.3), nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256),
                                      nn.Dropout(0.2), nn.Linear(256, num_classes))
        else:
            raise ValueError(head)

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))

    def param_groups(self, lr_backbone, lr_head, weight_decay):
        """Discriminative LRs; no weight decay on norm/bias parameters."""
        groups = []
        for mod, lr in ((self.backbone, lr_backbone), (self.head, lr_head)):
            decay, no_decay = [], []
            for n, p in mod.named_parameters():
                (no_decay if p.ndim <= 1 else decay).append(p)
            groups += [{"params": decay, "lr": lr, "weight_decay": weight_decay, "base_lr": lr},
                       {"params": no_decay, "lr": lr, "weight_decay": 0.0, "base_lr": lr}]
        return groups

    def set_backbone_trainable(self, flag: bool):
        for p in self.backbone.parameters():
            p.requires_grad_(flag)


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    return Classifier(m["arch"], 10, m.get("head", "linear"), m.get("pretrained", True),
                      m.get("dropout", 0.2), m.get("hidden", 512), m.get("weights"))
