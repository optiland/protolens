"""Buchdahl d-line dispersion in torch (port of optiland ``BuchdahlDModel``, `optiland/materials/abbe.py`).

n(lambda) = nd + v1 w + v2 w^2 + v3 w^3 with w = dl / (1 + ALPHA dl), dl = lambda - 0.5875618 um. (v1, v2, v3) are
closed-form fits of (nd, 1/Vd). Wavelengths in um. Differentiable in nd and 1/Vd; fp64 matches optiland to 1e-12.
"""

from __future__ import annotations

import torch

from protolens.core.types import GLASS

Tensor = torch.Tensor
WAVE_REF = 0.5875618  # d line, um
ALPHA = 2.5  # 1/um
V1 = (0.004160, 4.462559, 2.326660, 0.002330, -0.003697, -4.697604)  # 1, 1/V, 1/V^2, n, n^2, n/V
V2 = (0.066434, -7.636396, 12.597434, -0.037014, 5.551013)  # 1, 1/V, 1/V^2, n^2, n/V
V3 = (-0.032218, 2.230357, -103.318994, -0.009654, 1.934983)


def buchdahl_coeffs(nd: Tensor, ginv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(v1, v2, v3) from the d-line index and 1/Vd (same shape as the inputs)."""
    g2, n2, ng = ginv * ginv, nd * nd, nd * ginv
    v1 = V1[0] + V1[1] * ginv + V1[2] * g2 + V1[3] * nd + V1[4] * n2 + V1[5] * ng
    v2 = V2[0] + V2[1] * ginv + V2[2] * g2 + V2[3] * n2 + V2[4] * ng
    v3 = V3[0] + V3[1] * ginv + V3[2] * g2 + V3[3] * n2 + V3[4] * ng
    return v1, v2, v3


def buchdahl_ginv(nd: Tensor, ginv: Tensor, wl_um: Tensor | float) -> Tensor:
    """Index at ``wl_um`` from (nd, 1/Vd). Shapes broadcast: ``nd``/``ginv`` (...,), ``wl_um`` scalar or (...,)."""
    v1, v2, v3 = buchdahl_coeffs(nd, ginv)
    dl = torch.as_tensor(wl_um, dtype=nd.dtype, device=nd.device) - WAVE_REF
    w = dl / (1.0 + ALPHA * dl)
    return nd + w * (v1 + w * (v2 + w * v3))


def buchdahl_d(nd: Tensor, vd: Tensor, wl_um: Tensor | float) -> Tensor:
    """Index at ``wl_um`` from (nd, Vd); ``vd = inf`` gives 1/Vd = 0."""
    return buchdahl_ginv(nd, torch.where(torch.isfinite(vd), 1.0 / vd, torch.zeros_like(vd)), wl_um)


def index_stack(tok: Tensor, nd: Tensor, ginv: Tensor, wls_um: Tensor | list[float]) -> Tensor:
    """Per-slot index at several wavelengths: (B, S) -> (B, W, S).

    AIR and PAD slots are 1. GLASS slots follow Buchdahl, except ideal glass (1/Vd < 1e-6), which is dispersionless.

    Args:
        tok: (B, S) token ids.
        nd: (B, S) d-line index.
        ginv: (B, S) 1/Vd.
        wls_um: W wavelengths in um.
    """
    wl = torch.as_tensor(wls_um, dtype=nd.dtype, device=nd.device).view(1, -1, 1)
    glass = (tok == GLASS).unsqueeze(1)
    n = buchdahl_ginv(nd.unsqueeze(1), ginv.unsqueeze(1), wl)
    n = torch.where(ginv.unsqueeze(1) < 1e-6, nd.unsqueeze(1).expand_as(n), n)
    return torch.where(glass, n, torch.ones_like(n))
