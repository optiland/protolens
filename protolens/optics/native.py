"""Bridge between torch and the compiled CPU kernels (`protolens.optics._kernels`).

`enabled` decides per call: CPU tensors use the kernels, CUDA tensors keep the torch tracer. Set
``PROTOLENS_NATIVE=0`` to use the torch code everywhere (the reference in the parity tests). The kernels compute in
float64 and return the dtype of their inputs.
"""

from __future__ import annotations

import functools
import logging
import os

import numpy as np
import torch

Tensor = torch.Tensor
log = logging.getLogger("protolens")


@functools.cache
def _kernels():
    """The kernel module, or None when Numba is missing or fails to load."""
    try:
        from protolens.optics import _kernels as k
    except Exception as e:  # noqa: BLE001 - a broken Numba install must not break the package
        log.warning("protolens: compiled kernels unavailable (%s: %s); using the slower torch tracer",
                    type(e).__name__, e)  # fmt: skip
        return None
    return k


def enabled(v: Tensor) -> bool:
    """Whether the kernels handle tensors like ``v``."""
    return v.device.type == "cpu" and os.environ.get("PROTOLENS_NATIVE", "1") != "0" and _kernels() is not None


def warmup() -> bool:
    """Compile the kernels into Numba's on-disk cache (once per installation); False when they are unavailable."""
    if _kernels() is None:
        return False
    c, t = torch.tensor([[1.0, -1.0]], dtype=torch.float64), torch.tensor([[0.1, 0.9]], dtype=torch.float64)
    n, pad = torch.tensor([[1.5, 1.0]], dtype=torch.float64), torch.zeros(1, 2, dtype=torch.bool)
    z, one = torch.zeros(1, 1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    r = stop_radius(c, t, n, pad, 1, 0.1 * one)
    aim(c, t, n, pad, 1, z, z, z, r, 1)
    vignette_scales(c, t, n, pad, 1, 0.1 * one, one, r, one, 12, 1)
    v = [a.clone().requires_grad_(True) for a in (c, t, n)]
    ys, u, y_last = paraxial_trace(*v, pad, one, 0 * one)
    out, ca, _, _ = trace_poly(v[0], v[1], v[2].unsqueeze(1), pad, z, z, z, one.view(1, 1))
    torch.autograd.grad(ys.sum() + u.sum() + y_last.sum() + out.sum() + ca.sum(), v)
    return True


def _f8(v: Tensor) -> np.ndarray:
    """C-contiguous float64 array of ``v``."""
    return np.ascontiguousarray(v.detach().numpy(), dtype=np.float64)


def _b(v: Tensor) -> np.ndarray:
    return np.ascontiguousarray(v.numpy())


def _t(a: np.ndarray, like: Tensor) -> Tensor:
    return torch.from_numpy(a).to(like.dtype)


def stop_radius(c: Tensor, t: Tensor, n: Tensor, pad: Tensor, stop: int, y0: Tensor) -> Tensor:
    """See `aim.stop_radius` (no gradient)."""
    return _t(_kernels().stop_radius_batch(_f8(c), _f8(t), _f8(n), _b(pad), stop, _f8(y0)), y0)


def aim(c, t, n, pad, stop: int, theta, px, py, r_stop, iters: int) -> tuple[Tensor, Tensor]:
    """See `aim.aim` (no gradient)."""
    x0, y0 = _kernels().aim_batch(
        _f8(c), _f8(t), _f8(n), _b(pad), stop, _f8(theta), _f8(px), _f8(py), _f8(r_stop), iters
    )
    return _t(x0, theta), _t(y0, theta)


def vignette_scales(c, t, n, pad, stop: int, half, frac, r_stop, grid, n_rim: int, iters: int) -> Tensor:
    """See `vignette.vignette_scales` (no gradient)."""
    v = _kernels().vignette_batch(
        _f8(c), _f8(t), _f8(n), _b(pad), stop, _f8(half), _f8(frac), _f8(r_stop), _f8(grid), n_rim, iters
    )
    return _t(v, c)


class _TracePoly(torch.autograd.Function):
    """``(c, t, n) -> (out (7, B, W, R), ca (B, S), ok (B, W, R), n_img (B, W))``; see `_kernels.trace_batch`."""

    @staticmethod
    def forward(ctx, c, t, n, pad, x0, y0, theta, ray_w, keep):
        a = (_f8(c), _f8(t), _f8(n), _b(pad))
        w = _f8(ray_w)
        out, ok, n_img, ca, arg, states, okin = _kernels().trace_batch(*a, _f8(x0), _f8(y0), _f8(theta), w, keep)
        ctx.saved = (a, n_img, w, arg, states, okin, out) if keep else None
        ok, n_img = torch.from_numpy(ok), _t(n_img, c)
        ctx.mark_non_differentiable(ok, n_img)
        return _t(out, c), _t(ca, c), ok, n_img

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g_out, g_ca, _ok, _n):
        a, n_img, w, arg, states, okin, out = ctx.saved
        gc, gt, gn = _kernels().trace_adjoint(*a, n_img, w, arg, states, okin, out, _f8(g_out), _f8(g_ca))
        return _t(gc, g_out), _t(gt, g_out), _t(gn, g_out), None, None, None, None, None, None


def trace_poly(c, t, n, pad, x0, y0, theta, ray_w) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Trace the rays through every wavelength, differentiable in ``c``, ``t`` and ``n``; see `_TracePoly`."""
    keep = torch.is_grad_enabled() and (c.requires_grad or t.requires_grad or n.requires_grad)
    return _TracePoly.apply(c, t, n, pad, x0, y0, theta, ray_w, keep)


class _Paraxial(torch.autograd.Function):
    """``(c, t, n, y, u) -> (heights (B, S), final slope (B,), last height (B,))``; see `_kernels.paraxial_trace`."""

    @staticmethod
    def forward(ctx, c, t, n, pad, y, u):
        ctx.saved = (_f8(c), _f8(t), _f8(n), _b(pad), _f8(y), _f8(u))
        return tuple(_t(v, c) for v in _kernels().paraxial_trace(*ctx.saved))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g_ys, g_u, g_last):
        g = _kernels().paraxial_adjoint(*ctx.saved, _f8(g_ys), _f8(g_u), _f8(g_last))
        gc, gt, gn, gy, gu = (_t(v, g_ys) for v in g)
        return gc, gt, gn, None, gy, gu


def paraxial_trace(c, t, n, pad, y, u) -> tuple[Tensor, Tensor, Tensor]:
    """See `paraxial._trace_impl`; differentiable in everything but ``pad``."""
    return _Paraxial.apply(c, t, n, pad, y, u)
