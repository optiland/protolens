"""Multi-condition embedding with independent condition dropout.

Conditions (columns of ``y``): ``[F/#, HFOV deg, n_elements, quality, ttl]``; ``quality`` is the standardized
``log10 efl_dl_mm`` (higher is better), ``ttl`` the total track in EFL units. Each condition has its own Fourier / MLP
embedding and its own learned null vector (used where the condition is dropped or unspecified); the embeddings add up.
"""

from __future__ import annotations

import math

import torch
from torch import nn

Tensor = torch.Tensor
COND_NAMES = ("fnum", "hfov", "n_elements", "quality", "ttl")
P_DROP = (0.15, 0.15, 0.15, 0.3, 0.3)  # independent dropout probability per condition
QUALITY_COL = 3


def fourier1(v: Tensor, n_freq: int = 16, max_log: float = 6.0) -> Tensor:
    """(...,) -> (..., 2 n_freq) sin / cos features at frequencies 2^[0, max_log] pi."""
    f = torch.exp2(torch.linspace(0, max_log, n_freq, device=v.device, dtype=v.dtype)) * math.pi
    a = v.unsqueeze(-1) * f
    return torch.cat([a.sin(), a.cos()], -1)


def cond_feat(y: Tensor) -> Tensor:
    """(B, 5) raw (F/#, HFOV deg, n_elements, quality, ttl) -> network features (B, 5) of order 1.

    Unspecified conditions may be NaN; they are zeroed (the caller marks them dropped)."""
    y = torch.nan_to_num(y, nan=1.0)
    return torch.stack(
        [
            torch.log2(y[:, 0].clamp_min(1e-3)),
            y[:, 1] / 90.0,
            y[:, 2] / 10.0,
            y[:, 3],
            torch.log2(y[:, 4].clamp_min(1e-2)),
        ],
        -1,
    )


class CondEmbed(nn.Module):
    """K scalar features -> (B, d) with a learned null vector per condition."""

    def __init__(self, d: int, n_cond: int = 5, n_freq: int = 16) -> None:
        super().__init__()
        self.n_cond = n_cond
        self.mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * n_freq, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(n_cond)]
        )
        self.null = nn.Parameter(torch.zeros(n_cond, d))

    def forward(self, f: Tensor, drop: Tensor | None) -> Tensor:
        """``f`` (B, K) features; ``drop`` (B, K) bool (True: use the null vector) or None."""
        out = 0.0
        for k, mlp in enumerate(self.mlps):
            e = mlp(fourier1(f[:, k]))
            if drop is not None:
                e = torch.where(drop[:, k : k + 1], self.null[k].to(e.dtype).expand_as(e), e)
            out = out + e
        return out


def sample_drop(B: int, device, gen: torch.Generator | None = None, p: tuple[float, ...] = P_DROP) -> Tensor:
    """(B, K) bool: independent dropout per condition."""
    pr = torch.tensor(p, device=device)
    return torch.rand(B, len(p), device=device, generator=gen) < pr
