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
    def __init__(self, arch: str, num_classes=10, head="linear", pretrained=True, drop=0.2, hidden=512, weights_name=None,
                 drop_path=0.0):
        super().__init__()
        ctor, wenum, wname, dim = _BACKBONES[arch]
        wname = weights_name or wname
        weights = getattr(tvm, wenum)[wname] if pretrained else None
        kw = {"stochastic_depth_prob": drop_path} if drop_path and arch in ("convnext_tiny", "efficientnet_v2_s") else {}
        net = ctor(weights=weights, **kw)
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

    def _layer_id(self, name: str) -> int:
        """ConvNeXt depth index for layer-wise LR decay: stem=0, stage1=1, (downsample+)stage2..4=2..4, final norm=5."""
        if name.startswith("features."):
            i = int(name.split(".")[1])          # features: 0 stem, 1 s1, 2 ds, 3 s2, 4 ds, 5 s3, 6 ds, 7 s4
            return (i + 1) // 2
        return 5

    def param_groups(self, lr_backbone, lr_head, weight_decay, layer_decay=None):
        """Discriminative LRs; no weight decay on norm/bias parameters. Groups are tagged with `is_head`.
        layer_decay (ConvNeXt only): backbone layer k gets lr_backbone * layer_decay**(5-k)."""
        groups = []
        if layer_decay and self.arch == "convnext_tiny":
            buckets = {}
            for n, p in self.backbone.named_parameters():
                k = self._layer_id(n); nd = p.ndim <= 1
                buckets.setdefault((k, nd), []).append(p)
            for (k, nd), ps in sorted(buckets.items()):
                lr = lr_backbone * layer_decay ** (5 - k)
                groups.append({"params": ps, "lr": lr, "weight_decay": 0.0 if nd else weight_decay, "base_lr": lr, "is_head": False})
        else:
            decay, no_decay = [], []
            for n, p in self.backbone.named_parameters():
                (no_decay if p.ndim <= 1 else decay).append(p)
            groups += [{"params": decay, "lr": lr_backbone, "weight_decay": weight_decay, "base_lr": lr_backbone, "is_head": False},
                       {"params": no_decay, "lr": lr_backbone, "weight_decay": 0.0, "base_lr": lr_backbone, "is_head": False}]
        decay, no_decay = [], []
        for n, p in self.head.named_parameters():
            (no_decay if p.ndim <= 1 else decay).append(p)
        groups += [{"params": decay, "lr": lr_head, "weight_decay": weight_decay, "base_lr": lr_head, "is_head": True},
                   {"params": no_decay, "lr": lr_head, "weight_decay": 0.0, "base_lr": lr_head, "is_head": True}]
        return groups

    def set_backbone_trainable(self, flag: bool):
        for p in self.backbone.parameters():
            p.requires_grad_(flag)


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    return Classifier(m["arch"], 10, m.get("head", "linear"), m.get("pretrained", True),
                      m.get("dropout", 0.2), m.get("hidden", 512), m.get("weights"),
                      m.get("drop_path", 0.0))
