
"""Model construction for the PTv3 + ECT project: backbone, task heads, and the one entry point
``build_model`` that main.py calls. Put new model features (extra gates, heads, branches) here.

Nothing in this file depends on argparse: every option is an explicit keyword argument.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import global_max_pool, global_mean_pool

from ptv3_custom import PointTransformerV3Custom
from ptv3_ect import make_ect_model

__all__ = ["build_backbone", "Classifier", "Segmenter", "build_model", "resolve_precision",
           "gate_info"]


def build_backbone(task: str, *, patch_size: int = 1024, drop_path: float = 0.1,
                   use_gate: bool = True, gate_mode: str = "lambda", num_scales: int = 1,
                   scale_mode: str = "single", in_channels: int = 3):
    """Randomly initialised PTv3 from the "ptv3" preset, with a few overrides.

    use_gate False -> plain PTv3; otherwise ECT-gated attention (ptv3_ect.py).
    task "cls" -> encoder only; "seg" -> encoder + decoder (U-Net).
    """
    overrides = dict(in_channels=in_channels, enc_patch_sizes=(patch_size,) * 5,
                     drop_path=drop_path)
    if task == "cls":
        overrides.update(dec_depths=(), dec_channels=(), dec_num_heads=(), dec_patch_sizes=())
    else:
        overrides.update(dec_patch_sizes=(patch_size,) * 4)
    if use_gate:
        return make_ect_model(num_scales=num_scales, scale_mode=scale_mode,
                              gate_mode=gate_mode, preset="ptv3", **overrides)
    return PointTransformerV3Custom.from_preset("ptv3", **overrides)


class Classifier(nn.Module):
    """PTv3 encoder -> [mean || max] pooling per sample -> MLP."""

    def __init__(self, backbone, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.backbone = backbone
        c = backbone.out_channels
        self.head = nn.Sequential(
            nn.Linear(2 * c, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, point):
        out = self.backbone(point)
        feat, batch = out["feat"].float(), out["batch"].long()
        b = int(point["offset"].numel())
        pooled = torch.cat(
            [global_mean_pool(feat, batch, size=b), global_max_pool(feat, batch, size=b)], dim=1)
        return self.head(pooled)  # (B, num_classes)


class Segmenter(nn.Module):
    """PTv3 U-Net -> linear head on every kept point."""

    def __init__(self, backbone, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.out_channels, num_classes)

    def forward(self, point):
        out = self.backbone(point)
        return self.head(out["feat"].float())  # (sum kept points, num_classes)


def resolve_precision(requested: str, device: torch.device) -> str:
    """`auto` -> bf16 on Ampere+ GPUs, fp32 otherwise."""
    if requested != "auto":
        return requested
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return "bf16"
    return "fp32"


def build_model(task: str, num_classes: int, device: torch.device, *, precision: str = "auto",
                **backbone_kw) -> nn.Module:
    """Backbone + task head on `device`. `backbone_kw` are the options of ``build_backbone``."""
    backbone = build_backbone(task, **backbone_kw)
    backbone.precision = resolve_precision(precision, device)
    cls = Classifier if task == "cls" else Segmenter
    return cls(backbone, num_classes).to(device)


def gate_info(model: nn.Module) -> dict:
    """Gate diagnostics of an ECT-gated model: mean/min/max lambda over the gated blocks and, for
    scale_mode mix, the scale weights `alpha`. Call only on a gated model."""
    bb = model.backbone
    lam = list(bb.gate_lambdas().values())
    out = {"lambda": float(np.mean(lam)), "lambda_min": min(lam), "lambda_max": max(lam)}
    alphas = bb.gate_alphas()
    if alphas is not None:
        out["alpha"] = alphas
    return out
