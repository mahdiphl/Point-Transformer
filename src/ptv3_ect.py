
"""ECT-gated Point Transformer V3.

Gate on the attention branch of every PTv3 block, before the residual add:

    x = x + cpe(x)
    a = attn(norm1(x))
    a = a * (1 + m(ect))            # <- ECT gate (this file)
    x = x + drop_path(ls1(a))
    x = x + drop_path(ls2(mlp(norm2(x))))

``m`` has two modes (``gate_mode``):

  "lambda"  (same form as the DGCNN gate, f * (1 + lambda * g)):
            m = g @ lambda, g = per-point ECT complexity score(s) in [0, 1], lambda learnable
            (one per ECT scale, init 0.5). One scalar modulation per point, shared by channels.
  "channel" m = lambda * MLP(g), MLP zero-initialised, so the model starts as the plain PTv3
            and the gate can learn channel-wise modulation.

The ECT tensor is read from the input ``Point`` (``point["ect"]``, shape (N0, L), rows aligned
with ``feat``). It is pooled (mean) to every coarser level through the pooling index the model
already builds, once per level, and cached in the level's ``PointGrid.cache``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from point_transformer_v3.modules import Block
from point_transformer_v3.structure import PointGrid

from ptv3_custom import PointTransformerV3Custom, pool_to_level
from scale_reduce import ScaleReducer   # shared with the DGCNN project

ECT_KEY = ("ect",)


def grid_ect(grid: PointGrid) -> Tensor | None:
    """ECT scores (N_level, L) of ``grid``'s rows: level 0 is set in ``on_stem``, coarser
    levels are mean-pooled from it (cached). None if the input had no ECT."""
    if ECT_KEY in grid.cache:
        return grid.cache[ECT_KEY]
    root = grid
    while root.parent is not None:
        root = root.parent
    base = root.cache.get(ECT_KEY)
    if base is None:
        return None
    ect = pool_to_level(base, grid, "mean")
    grid.cache[ECT_KEY] = ect
    return ect


class ZeroLinear(nn.Linear):
    """Linear whose ``reset_parameters`` zeroes it (the model re-runs every module's
    ``reset_parameters`` in ``_init_weights``, so a manual zero-init would be overwritten)."""

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class ECTGate(nn.Module):
    def __init__(self, ect_dim: int, channels: int, mode: str = "lambda",
                 hidden: int = 32, lam_init: float = 0.5) -> None:
        super().__init__()
        if mode not in ("lambda", "channel"):
            raise ValueError(f"gate_mode must be 'lambda' or 'channel', got {mode!r}")
        self.mode = mode
        if mode == "lambda":
            self.lam = nn.Parameter(torch.full((ect_dim,), lam_init))
        else:
            self.lam = nn.Parameter(torch.full((1,), lam_init))
            self.mlp = nn.Sequential(nn.Linear(ect_dim, hidden), nn.GELU(),
                                     ZeroLinear(hidden, channels))

    def forward(self, a: Tensor, grid: PointGrid) -> Tensor:
        g = grid_ect(grid)
        if g is None:
            return a
        g = g.to(torch.float32)
        if self.mode == "lambda":
            m = (g @ self.lam)[:, None]                  # (N, 1)
        else:
            m = self.lam * self.mlp(g).float()           # (N, C)
        return a * (1.0 + m).to(a.dtype)


class GatedBlock(Block):
    """PTv3 block with the ECT gate on the attention output (before drop_path / residual)."""

    def __init__(self, channels, num_heads, patch_size, *, ect_dim, gate_mode="lambda",
                 gate_hidden=32, **kw) -> None:
        super().__init__(channels, num_heads, patch_size, **kw)
        self.gate = ECTGate(ect_dim, channels, gate_mode, gate_hidden)

    def forward(self, x, grid, order, cpe_input=None):
        x = x + self.cpe(x if cpe_input is None else cpe_input, grid)
        a = self.attn(self.norm1(x), grid, order)
        a = self.gate(a, grid)
        x = x + self.drop_path(self.ls1(a))
        branch = self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x + branch, branch


class ECTGatedPTv3(PointTransformerV3Custom):
    """PTv3 whose blocks are ``GatedBlock``. Build with ``make_ect_model``."""

    ect_dim: int = 1                 # gate input width AFTER the scale reducer (always 1)
    num_scales: int = 1
    scale_mode: str = "single"
    gate_mode: str = "lambda"
    gate_hidden: int = 32

    def build_extras(self) -> None:
        self.reducer = ScaleReducer(self.num_scales, self.scale_mode)

    def _block(self, channels, num_heads, patch_size, drop_path):
        cfg = self.cfg
        return GatedBlock(
            channels, num_heads, patch_size,
            ect_dim=self.ect_dim, gate_mode=self.gate_mode, gate_hidden=self.gate_hidden,
            mlp_ratio=cfg.mlp_ratio, qkv_bias=cfg.qkv_bias, drop_path=drop_path,
            layer_scale=cfg.layer_scale, tail=cfg.patch_tail, rope_base=cfg.rope_base,
        )

    def on_stem(self, x, grid):
        ect = self.ctx.get("ect", None)
        if ect is not None:
            ect = ect.to(device=x.device, dtype=torch.float32)
            # ScaleReducer works on (B, N, L) -> (B, N): view the packed rows as one batch
            grid.cache[ECT_KEY] = self.reducer(ect[None])[0][:, None]     # (N0, 1)
        return x

    def gate_alphas(self) -> list[float] | None:
        """Softmax scale weights (scale_mode mix), else None."""
        return self.reducer.alphas

    def gate_lambdas(self) -> dict[str, float]:
        """Mean lambda per gated block, for logging (drift to 0 = the net ignores the ECT)."""
        return {n: float(m.lam.detach().mean()) for n, m in self.named_modules()
                if isinstance(m, ECTGate)}


def make_ect_model(num_scales: int = 1, scale_mode: str = "single", gate_mode: str = "lambda",
                   preset: str = "ptv3", gate_hidden: int = 32, **overrides) -> ECTGatedPTv3:
    cls = type("ECTGatedPTv3", (ECTGatedPTv3,),
               dict(num_scales=num_scales, scale_mode=scale_mode, gate_mode=gate_mode,
                    gate_hidden=gate_hidden))
    return cls.from_preset(preset, **overrides)


if __name__ == "__main__":
    m = make_ect_model(num_scales=2, scale_mode="mix", gate_mode="channel", in_channels=3)
    m.describe()
    print(len(m.gate_lambdas()), "gated blocks")
