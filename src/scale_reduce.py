
import torch
import torch.nn as nn


class ScaleReducer(nn.Module):
    """
    Reduces per-point multi-scale ECS scores (B, N, L) to one score (B, N) in [0, 1].

      single : first scale only                         s = s1
      mix    : learned convex combination (softmax a)   s = sum_l alpha_l s_l
      diff   : cross-scale difference, mapped to [0,1]  s = 0.5 * (1 + s2 - s1)   (L == 2)

    A (B, N) input (single-scale data) is returned unchanged. `alphas` exposes the
    mixing weights of the 'mix' mode for logging.
    """

    def __init__(self, num_scales=1, mode='single'):
        super().__init__()
        if mode not in ('single', 'mix', 'diff'):
            raise ValueError(f"scale_mode must be single|mix|diff, got {mode!r}")
        if mode == 'mix' and num_scales < 2:
            raise ValueError("scale_mode='mix' needs at least two --scales")
        if mode == 'diff' and num_scales != 2:
            raise ValueError("scale_mode='diff' needs exactly two --scales")
        self.num_scales, self.mode = num_scales, mode
        if mode == 'mix':
            self.scale_logits = nn.Parameter(torch.zeros(num_scales))

    @property
    def alphas(self):
        if self.mode != 'mix':
            return None
        return torch.softmax(self.scale_logits.detach(), 0).tolist()

    def forward(self, c):
        if c is None or c.dim() == 2:
            return c
        if c.size(-1) != self.num_scales:
            raise ValueError(f"expected {self.num_scales} scales, got {c.size(-1)}")
        if self.mode == 'single':
            return c[..., 0]
        if self.mode == 'mix':
            return (c * torch.softmax(self.scale_logits, 0)).sum(-1)
        return 0.5 * (1.0 + c[..., 1] - c[..., 0])
