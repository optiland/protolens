"""Real-ray aiming to the stop.

The stop is the plane through the stop slot's vertex, for both the stop radius and the aim target. Newton iterations
are fixed in number (no data-dependent control flow); PAD slots are skipped. On the CPU, without gradients, the
compiled kernels run instead; they stop early once every ray is on target.
"""

from __future__ import annotations

import torch

from protolens.optics import native
from protolens.optics.trace import trace

Tensor = torch.Tensor


def _tile(k: int, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Repeat every tensor ``k`` times along the batch dimension."""
    return tuple(v.repeat(k, 1) for v in tensors)


_AIM_BOUND = 1000.0  # clamp on the entrance coordinates (EFL = 1 units: a diverged Newton fails cleanly)


def _at_stop(c, t, n, pad, stop, x0, y0, theta):
    """(x, y, ok) of the rays in the plane of the stop vertex (after the ``stop`` slots in front of it)."""
    tr = trace(c, t, n, pad, x0, y0, theta, n_surf=stop, heights=False)
    return tr.x, tr.y, tr.ok


def stop_radius(c: Tensor, t: Tensor, n: Tensor, pad: Tensor, stop: int, y0: Tensor) -> Tensor:
    """Stop semi-aperture: |y| in the stop plane of the on-axis real marginal ray.

    Args:
        c: (B, S) curvatures.
        t: (B, S) gaps.
        n: (B, S) indices.
        pad: (B, S) bool.
        stop: stop slot index.
        y0: (B,) entrance height (half the EPD), length units of ``t``.

    Returns:
        (B,) radius.
    """
    if native.enabled(y0) and not torch.is_grad_enabled():
        return native.stop_radius(c, t, n, pad, stop, y0)
    zeros = torch.zeros_like(y0).unsqueeze(-1)
    _, y, _ = _at_stop(c, t, n, pad, stop, zeros, y0.unsqueeze(-1), zeros)
    return y[:, 0].abs()


def aim(
    c: Tensor,
    t: Tensor,
    n: Tensor,
    pad: Tensor,
    stop: int,
    theta: Tensor,
    px: Tensor,
    py: Tensor,
    r_stop: Tensor,
    iters: int = 3,
) -> tuple[Tensor, Tensor]:
    """Entrance coordinates of rays at field angle ``theta`` that cross the stop plane at ``(px, py) * r_stop``.

    Diagonal Newton on the entrance coordinates (each ray's two derivatives by one finite difference), ``iters``
    corrections. Intended under ``torch.no_grad()``.

    Args:
        c: (B, S) curvatures.
        t: (B, S) gaps.
        n: (B, S) indices (one wavelength).
        pad: (B, S) bool.
        stop: stop slot index.
        theta: (B, R) field angle, rad.
        px: (B, R) stop x in the unit disk.
        py: (B, R) stop y in the unit disk.
        r_stop: (B,) stop radius.
        iters: Newton corrections.

    Returns:
        ``(x0, y0)`` each (B, R).
    """
    if native.enabled(theta) and not torch.is_grad_enabled():
        return native.aim(c, t, n, pad, stop, theta, px, py, r_stop, iters)
    tx = px * r_stop.unsqueeze(-1)
    ty = py * r_stop.unsqueeze(-1)
    B = c.shape[0]
    h = 1e-2 * r_stop.unsqueeze(-1).clamp_min(1e-3)
    zero = torch.zeros_like(theta)
    c2, t2, n2, p2 = _tile(2, c, t, n, pad)
    _, yab, _ = _at_stop(
        c2, t2, n2, p2, stop, torch.cat([zero, zero]), torch.cat([zero, h.expand_as(theta)]), theta.repeat(2, 1)
    )
    ya, yb = yab[:B], yab[B:]
    jy = (yb - ya) / h
    jy = torch.where(jy.abs() > 1e-6, jy, torch.ones_like(jy))
    x0 = (tx / jy).clamp(-_AIM_BOUND, _AIM_BOUND)
    y0 = ((ty - ya) / jy).clamp(-_AIM_BOUND, _AIM_BOUND)
    c3, t3, n3, p3 = _tile(3, c, t, n, pad)
    th3 = theta.repeat(3, 1)
    for _ in range(iters):
        xp, yp, _ = _at_stop(c3, t3, n3, p3, stop, torch.cat([x0, x0 + h, x0]), torch.cat([y0, y0, y0 + h]), th3)
        xs, ys, xs2, ys2 = xp[:B], yp[:B], xp[B : 2 * B], yp[2 * B :]
        dx, dy = (xs2 - xs) / h, (ys2 - ys) / h
        dx = torch.where(dx.abs() > 1e-6, dx, torch.ones_like(dx))
        dy = torch.where(dy.abs() > 1e-6, dy, torch.ones_like(dy))
        x0 = torch.nan_to_num(x0 - (xs - tx) / dx).clamp(-_AIM_BOUND, _AIM_BOUND)
        y0 = torch.nan_to_num(y0 - (ys - ty) / dy).clamp(-_AIM_BOUND, _AIM_BOUND)
    return x0, y0
