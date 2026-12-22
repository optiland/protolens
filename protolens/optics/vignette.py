"""Field-dependent pupil scale (vignetting allowance), computed without gradient.

A real lens may clip the beam at off-axis fields. We allow the pupil of field ``f`` to shrink to a fraction ``v_f``
of the stop radius (``v_min`` <= ``v_f`` <= 1, 5-value grid): ``v_f`` is the largest grid value at which all rim rays
of the field pass, and the field's rays are then traced on that sub-aperture. A field where no grid value passes gets
``v_f = 0`` (the lens is invalid there). The on-axis field always uses the full pupil.
"""

from __future__ import annotations

import math

import torch

from protolens.optics import native
from protolens.optics.aim import aim
from protolens.optics.trace import trace

Tensor = torch.Tensor
N_RIM = 12
N_GRID = 5
AIM_ITERS = 4


@torch.no_grad()
def vignette_scales(
    c: Tensor,
    t: Tensor,
    n: Tensor,
    pad: Tensor,
    stop: int,
    fnum: Tensor,
    half: Tensor,
    frac: Tensor,
    r_stop: Tensor,
    v_min: float = 0.5,
) -> Tensor:
    """Per-field pupil scale (B, F) in {0} U [v_min, 1].

    Args:
        c, t: (B, N) curvatures and gaps (EFL units); n: (B, N) d-line index; pad: (B, N) bool; stop: stop slot.
        fnum: (B,) F/#; half: (B,) half field of view, rad; frac: (F,) field fractions; r_stop: (B,) stop radius.
        v_min: smallest allowed scale.

    Returns:
        (B, F) scale; 0 where even the smallest scale fails.
    """
    B, F = c.shape[0], len(frac)
    dev, dt = c.device, c.dtype
    grid = torch.linspace(1.0, v_min, N_GRID, device=dev, dtype=dt)  # descending
    if native.enabled(c):
        return native.vignette_scales(c, t, n, pad, stop, half, frac, r_stop, grid, N_RIM, AIM_ITERS)
    ang = 2 * math.pi * torch.arange(N_RIM, device=dev, dtype=dt) / N_RIM
    px = (grid.view(-1, 1, 1) * ang.cos().view(1, 1, -1)).expand(N_GRID, F, N_RIM)
    py = (grid.view(-1, 1, 1) * ang.sin().view(1, 1, -1)).expand(N_GRID, F, N_RIM)
    th = (half.view(B, 1) * frac.view(1, F)).view(B, 1, F, 1).expand(B, N_GRID, F, N_RIM)
    pxs = px.reshape(1, -1).expand(B, -1).contiguous()
    pys = py.reshape(1, -1).expand(B, -1).contiguous()
    theta = th.reshape(B, -1).contiguous()
    x0, y0 = aim(c, t, n, pad, stop, theta, pxs, pys, r_stop, iters=AIM_ITERS)
    tr = trace(c, t, n, pad, x0, y0, theta, heights=False)
    ok = tr.ok.view(B, N_GRID, F, N_RIM).all(-1)  # (B, S, F)
    # largest passing scale = first passing entry of the descending grid
    first = torch.where(
        ok, torch.arange(N_GRID, device=dev).view(1, -1, 1), torch.full_like(ok, N_GRID, dtype=torch.long)
    )
    idx = first.amin(1)  # (B, F), N_GRID if none
    v = torch.where(idx < N_GRID, grid[idx.clamp_max(N_GRID - 1)], torch.zeros_like(idx, dtype=dt))
    v[:, 0] = torch.where(frac[0] == 0, torch.ones_like(v[:, 0]), v[:, 0])
    return v
