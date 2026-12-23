"""Batched paraxial (y-nu) layer, torch, differentiable.

Conventions: surface k has curvature ``c[:, k]`` and is followed by gap ``t[:, k]`` filled with index ``n[:, k]``
(object space index 1; the last gap is the image distance). A PAD slot (``pad`` True) is skipped with ``torch.where``,
so padding is exactly invariant. Lengths share one unit (EFL = 1 in the corpus). Positions are signed distances along
the axis, positive toward the image.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from protolens.optics import native

Tensor = torch.Tensor


@dataclass
class Paraxial:
    """Paraxial results; (B,) unless noted."""

    phi: Tensor  # power -u'_final for a unit-height axial marginal ray from infinity (1 / EFL)
    bfd: Tensor  # paraxial focus distance behind the last real surface (-y_last / u_final)
    ep_z: Tensor  # entrance pupil position from the first real vertex
    ep_r: Tensor  # entrance pupil semi-diameter per unit stop radius
    xp_z: Tensor  # exit pupil position from the last real vertex
    xp_r: Tensor  # exit pupil semi-diameter per unit stop radius
    y_m: Tensor  # (B, S) marginal ray height at each surface (y0 = 1, parallel to the axis)
    y_c: Tensor  # (B, S) chief ray height at each surface (object-space slope 1, through the stop centre)


def _safe(x: Tensor, eps: float = 1e-12) -> Tensor:
    """x with |x| >= eps (sign kept; 0 -> +eps)."""
    return torch.where(x.abs() < eps, torch.where(x < 0, -eps * torch.ones_like(x), eps * torch.ones_like(x)), x)


def _trace_impl(c: Tensor, t: Tensor, n: Tensor, pad: Tensor, y: Tensor, u: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Trace one ray from the first slot. Returns per-slot heights (B, S), final u and the last real-surface height."""
    n_cur = torch.ones_like(y)
    y_last = y
    ys = []
    for k in range(c.shape[1]):
        p = pad[:, k]
        nk = n[:, k]
        ys.append(y)
        u_new = (n_cur * u - y * c[:, k] * (nk - n_cur)) / nk
        u = torch.where(p, u, u_new)
        y_last = torch.where(p, y_last, y)
        y = torch.where(p, y, y + u * t[:, k])
        n_cur = torch.where(p, n_cur, nk)
    return torch.stack(ys, -1), u, y_last


_TRACE_C = None


def _trace(c: Tensor, t: Tensor, n: Tensor, pad: Tensor, y: Tensor, u: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """`_trace_impl`: the Numba kernel on the CPU, compiled whole on CUDA when Triton is available (the eager loop is
    launch bound)."""
    global _TRACE_C
    if native.enabled(y):
        return native.paraxial_trace(c, t, n, pad, y, u)
    if not y.is_cuda or y.dtype != torch.float32 or os.environ.get("PROTOLENS_COMPILE", "1") == "0":
        return _trace_impl(c, t, n, pad, y, u)
    if _TRACE_C is None:
        try:
            import triton  # noqa: F401

            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
            _TRACE_C = torch.compile(_trace_impl, dynamic=True)
        except ImportError:
            _TRACE_C = _trace_impl
    return _TRACE_C(c, t, n, pad, y, u)


def paraxial(c: Tensor, t: Tensor, n: Tensor, pad: Tensor | None = None, stop: int = 0) -> Paraxial:
    """Paraxial quantities of a batch.

    Args:
        c: (B, S) curvatures, 1/length.
        t: (B, S) gaps after each slot, length.
        n: (B, S) index of the medium after each slot (PAD slots: any value, ignored).
        pad: (B, S) bool, True for PAD slots (default none).
        stop: slot index of the stop (shared by the batch).

    Returns:
        `Paraxial`.
    """
    if pad is None:
        pad = torch.zeros_like(c, dtype=torch.bool)
    n = torch.where(pad, torch.ones_like(n), n)
    one, zero = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    y_m, u_m, yl_m = _trace(c, t, n, pad, one, zero)
    phi = -u_m
    bfd = -yl_m / _safe(u_m)

    # Entrance pupil: the object-space ray that is at height 0 at the stop. A = marginal, B = (y=0, u=1) from vertex 1.
    ya = _safe(y_m[:, stop])
    y_b_stop = _trace(c, t, n, pad, zero, one)[0][:, stop]
    ep_z = y_b_stop / ya
    ep_r = 1.0 / ya  # marginal ray (height 1 at the entrance) is at height y_a at the stop
    # Chief ray: object-space slope 1 crossing the axis at ep_z, i.e. height -ep_z at the first vertex.
    y_c, u_c, yl_c = _trace(c, t, n, pad, -ep_z, one)
    xp_z = -yl_c / _safe(u_c)
    xp_r = (yl_m + u_m * xp_z) / ya
    return Paraxial(phi, bfd, ep_z, ep_r, xp_z, xp_r, y_m, y_c)


def power(c: Tensor, t: Tensor, n: Tensor, pad: Tensor) -> tuple[Tensor, Tensor]:
    """``(phi, bfd)`` of `paraxial`, each (B,), without the pupils (one ray instead of three)."""
    one = torch.ones_like(c[:, 0])
    _, u, y_last = _trace(c, t, n, pad, one, torch.zeros_like(one))
    return -u, -y_last / _safe(u)


def normalize_power(c: Tensor, t: Tensor, phi: Tensor, phi_min: float = 0.05) -> tuple[Tensor, Tensor, Tensor]:
    """Scale to EFL = 1 in power space: ``c <- c / phi``, ``t <- t * phi``.

    Where ``phi <= phi_min`` nothing is scaled (no 1/phi singularity) and the hinge ``relu(phi_min - phi)^2`` is
    returned instead.

    Args:
        c: (B, S) curvatures, 1/length.
        t: (B, S) gaps, length.
        phi: (B,) power from `paraxial`.
        phi_min: threshold.

    Returns:
        ``(c, t, l_power)`` with l_power (B,).
    """
    ok = phi > phi_min
    s = torch.where(ok, phi, torch.ones_like(phi)).unsqueeze(-1)
    return c / s, t * s, torch.relu(phi_min - phi) ** 2
