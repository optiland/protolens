"""Batched 3-D real-ray trace through spherical surfaces on the stop-aligned grid (pure torch).

PAD slots are skipped with `torch.where` (exact invariance). `trace_poly` traces a (B*W) batch with a per-wavelength
index (B, W, S); stop radius and aiming live in `aim.py`. On the CPU `trace_poly` runs the compiled kernel
(`native`), which this torch tracer is the reference for.

Geometry: slot ``k`` has curvature ``c[:, k]`` and is followed by a gap ``t[:, k]`` filled with index ``n[:, k]``;
object space has index 1 and slot 0's vertex is at z = 0; the image plane is ``t`` behind the last slot. Rays are
``p + s d`` with unit ``d``. Intersection: Spencer-Murty ``s = F / (G + sqrt(G^2 - c F))``. Refraction: vector Snell.
A miss (``G^2 - cF < 0``) or total internal reflection (``k < 0``) never raises and never gives NaN: the ray is frozen
at its last good state and its margin is summed into ``fail`` (smooth, nonzero gradient).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from protolens.optics import native

Tensor = torch.Tensor


@dataclass
class Trace:
    """Final ray state, (B, R) per ray (``trace_poly``: (B, W, R))."""

    h: Tensor | None  # (..., R, S) radial height at each slot (PAD slots repeat the previous height)
    x: Tensor  # x at the image plane
    y: Tensor  # y at the image plane
    L: Tensor  # final direction cosines
    M: Tensor
    N: Tensor
    ok: Tensor  # bool: no miss, no TIR, forward, finite
    fail: Tensor  # >= 0 smooth failure margin, 0 for a good ray
    opl: Tensor  # optical path from the object-space plane wave through the origin
    n_img: Tensor  # (B, 1) index of the final space
    xs: Tensor | None = None  # (..., R, S) x at each slot (when ``keep_xy``)
    ys: Tensor | None = None  # (..., R, S) y at each slot
    ca: Tensor | None = None  # (B, S) largest weighted height at each slot, 0 at PAD (`trace_poly` with ``ray_w``)


def running_index(n: Tensor, pad: Tensor) -> Tensor:
    """Index of the medium after each slot with PAD slots carrying the previous slot's medium (object space = 1).

    Args:
        n: (B, S) index after each slot (ignored at PAD).
        pad: (B, S) bool.

    Returns:
        (B, S).
    """
    cur = torch.ones_like(n[:, 0])
    out = []
    for k in range(n.shape[1]):
        cur = torch.where(pad[:, k], cur, n[:, k])
        out.append(cur)
    return torch.stack(out, -1)


def _surface(x, y, zl, L, M, N, n_cur, ok, fail, opl, ci, ti, ni, active):
    """One slot: intersect, refract into ``ni``, move ``ti`` on. State (B, R); ``ci, ti, ni, active`` are (B, 1).

    Inactive (PAD) slots return the state unchanged (``torch.where``), so padding is exact. Returns the new state and
    the ray's x, y at this surface.
    """
    F = ci * (x * x + y * y + zl * zl) - 2.0 * zl
    G = N - ci * (x * L + y * M + zl * N)
    disc = G * G - ci * F
    den = G + torch.sqrt(disc.clamp_min(1e-30))
    good = den.abs() > 1e-12
    s = F / torch.where(good, den, torch.ones_like(den))
    x1, y1, z1 = x + s * L, y + s * M, zl + s * N

    nx, ny, nz = -ci * x1, -ci * y1, 1.0 - ci * z1
    cos_i = L * nx + M * ny + N * nz
    mu = n_cur / ni
    k = 1.0 - mu * mu * (1.0 - cos_i * cos_i)
    g = torch.sqrt(k.clamp_min(1e-30)) * torch.sign(cos_i + (cos_i == 0).to(cos_i.dtype)) - mu * cos_i
    L1, M1, N1 = mu * L + g * nx, mu * M + g * ny, mu * N + g * nz

    margin = torch.nan_to_num(torch.relu(-disc) + torch.relu(-k), nan=1.0, posinf=1e6)
    now_ok = ok & (disc >= 0) & good & (k >= 0) & torch.isfinite(x1) & torch.isfinite(y1)
    take = now_ok & active
    # A ray that fails is frozen at its last good state (continuing it overflowed float32), its margin still counts.
    opl = torch.where(take, opl + n_cur * s, opl)
    x, y, zl = torch.where(take, x1, x), torch.where(take, y1, y), torch.where(take, z1, zl)
    L, M, N = torch.where(take, L1, L), torch.where(take, M1, M), torch.where(take, N1, N)
    fail = fail + torch.where(active, margin, torch.zeros_like(margin))
    ok = torch.where(active, now_ok, ok)
    n_cur = torch.where(active, ni, n_cur)
    zl = zl - ti * active.to(ti.dtype)
    return x, y, zl, L, M, N, n_cur, ok, fail, opl


_COMPILED = None


def _impl_fn(x: Tensor):
    """`_trace_impl`, compiled whole (inductor + Triton: the eager tracer is launch bound, thousands of tiny kernels)
    on CUDA in fp32 when Triton is available and ``PROTOLENS_COMPILE`` is not 0; eager otherwise. One compile per
    distinct (grad mode, n_surf, heights, keep_xy); shapes are dynamic."""
    global _COMPILED
    if not x.is_cuda or x.dtype != torch.float32 or os.environ.get("PROTOLENS_COMPILE", "1") == "0":
        return _trace_impl  # fp64: one fused kernel per trace runs seconds on this GPU (1/64 rate) and trips the TDR
    if _COMPILED is None:
        try:
            import triton  # noqa: F401

            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
            _COMPILED = torch.compile(_trace_impl, dynamic=True)
        except ImportError:
            _COMPILED = _trace_impl
    return _COMPILED


def _trace_impl(c, t, n, pad, x0, y0, theta, S: int, heights: bool, keep_xy: bool):
    """Body of `trace`; returns the `Trace` fields as a tuple (so it can be compiled)."""
    n = running_index(n, pad)
    x, y = x0.contiguous().clone(), y0.contiguous().clone()
    zl = torch.zeros_like(y)
    L = torch.zeros_like(y)
    M, N = torch.sin(theta).contiguous(), torch.cos(theta).contiguous()
    ok = torch.ones_like(y0, dtype=torch.bool)
    fail = torch.zeros_like(y0)
    opl = y * M  # plane wave through the origin: a ray launched at (x0, y0, 0) has travelled y0 sin(theta)
    cs, ts, ns, act = (v.t().contiguous().unsqueeze(-1) for v in (c, t, n, ~pad))
    n_cur = torch.ones_like(cs[0])
    hs, xs, ys = [], [], []
    h = torch.sqrt(x * x + y * y + 1e-24)  # eps: finite gradient at the axis (defined with no slot traced)
    h_fin = torch.ones_like(ok)
    for i in range(S):
        x, y, zl, L, M, N, n_cur, ok, fail, opl = _surface(
            x, y, zl, L, M, N, n_cur, ok, fail, opl, cs[i], ts[i], ns[i], act[i]
        )
        h = torch.sqrt(x * x + y * y + 1e-24)  # eps: finite gradient at the axis
        if heights:
            hs.append(h)
        else:
            h_fin = h_fin & torch.isfinite(h)
        if keep_xy:
            xs.append(x)
            ys.append(y)
    fwd = N > 1e-9
    ok = ok & fwd
    fail = fail + torch.relu(1e-3 - N)
    Ns = torch.where(fwd, N, torch.ones_like(N))
    x = x - zl * L / Ns
    y = y - zl * M / Ns
    opl = opl - n_cur * zl / Ns
    if heights:
        hh = torch.stack(hs, -1)
        h_fin = torch.isfinite(hh).all(-1)
    else:
        hh = h.unsqueeze(-1)
    ok = ok & torch.isfinite(x) & torch.isfinite(y) & h_fin
    xs_t = torch.stack(xs, -1) if keep_xy else x.new_zeros(0)
    ys_t = torch.stack(ys, -1) if keep_xy else x.new_zeros(0)
    return hh, x, y, L, M, N, ok, fail, opl, n_cur, xs_t, ys_t


def trace(
    c: Tensor,
    t: Tensor,
    n: Tensor,
    pad: Tensor,
    x0: Tensor,
    y0: Tensor,
    theta: Tensor,
    n_surf: int | None = None,
    heights: bool = True,
    keep_xy: bool = False,
) -> Trace:
    """Trace rays from the z = 0 plane through the first ``n_surf`` slots (object at infinity).

    Rays start at ``(x0, y0)`` travelling at angle ``theta`` to the axis in the y-z plane. The final plane is
    ``t[:, n_surf - 1]`` behind the last traced slot.

    Args:
        c: (B, S) curvatures, 1/length.
        t: (B, S) gaps, length.
        n: (B, S) index after each slot.
        pad: (B, S) bool, True for PAD slots.
        x0: (B, R) entrance x.
        y0: (B, R) entrance y.
        theta: (B, R) field angle, rad.
        n_surf: slots traced (default all).
        heights: keep every slot's radial height; False keeps only the last one, ``h`` (B, R, 1).
        keep_xy: also return x and y at every slot.

    Returns:
        `Trace`.
    """
    S = c.shape[1] if n_surf is None else n_surf
    hh, x, y, L, M, N, ok, fail, opl, n_cur, xs, ys = _impl_fn(x0)(c, t, n, pad, x0, y0, theta, S, heights, keep_xy)
    return Trace(hh, x, y, L, M, N, ok, fail, opl, n_cur, xs if keep_xy else None, ys if keep_xy else None)


def trace_poly(
    c: Tensor,
    t: Tensor,
    n: Tensor,
    pad: Tensor,
    x0: Tensor,
    y0: Tensor,
    theta: Tensor,
    heights: bool = True,
    keep_xy: bool = False,
    ray_w: Tensor | None = None,
) -> Trace:
    """Polychromatic trace: ``n`` is (B, W, S); the same entrance rays (B, R) go through every wavelength.

    Runs as a (B*W) batch. All `Trace` fields come back as (B, W, R, ...) (``n_img``: (B, W, 1)). With ``ray_w``
    (B, R) the clear aperture ``ca`` (the largest ray height times its weight) comes back instead of ``h``. ``x0``,
    ``y0`` and ``theta`` are constants: no gradient flows to them.
    """
    B, W, S = n.shape
    if native.enabled(x0) and not keep_xy and (ray_w is not None or not heights):
        w = torch.ones_like(x0) if ray_w is None else ray_w
        out, ca, ok, n_img = native.trace_poly(c, t, n, pad, x0, y0, theta, w)
        x, y, L, M, N, fail, opl = out.unbind(0)
        return Trace(None, x, y, L, M, N, ok, fail, opl, n_img.unsqueeze(-1), ca=ca)

    def rep(v: torch.Tensor) -> torch.Tensor:
        return v.repeat_interleave(W, dim=0)

    def shape(v: torch.Tensor | None) -> torch.Tensor | None:
        return None if v is None else v.reshape(B, W, *v.shape[1:])

    tr = trace(
        rep(c), rep(t), n.reshape(B * W, S), rep(pad), rep(x0), rep(y0), rep(theta), heights=heights, keep_xy=keep_xy
    )
    out = Trace(
        *(shape(getattr(tr, f)) for f in ("h", "x", "y", "L", "M", "N", "ok", "fail", "opl", "n_img", "xs", "ys"))
    )
    if ray_w is not None:
        out.ca, out.h = (out.h * ray_w.view(B, 1, -1, 1)).amax((1, 2)) * (~pad), None
    return out
