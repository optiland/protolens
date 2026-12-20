"""RMS wavefront error (OPD) and Strehl from the batched tracer: CODE V-style reference sphere.

It operates on `trace_poly` output (B, W, F*R) and gives a polychromatic merit: one image plane and one tilt per
field for all wavelengths, per-wavelength piston, closed-form best focus on the OPD defocus term (finite difference of
the reference-sphere OPD in the plane position), spectral weights, Strehl and `efl_dl_mm`.

The tracer's ``opl`` is the optical path from the object-space plane wave through the origin to the image plane
(z = 0 of the image frame). For each field the reference sphere is centred at the **d-line chief ray's** image point
and has the radius to the field's real exit pupil (where the image-space chief ray crosses the axis; the paraxial exit
pupil on axis). All wavelengths use that same sphere, so lateral colour stays in the error. OPD = chief path - ray path
on the sphere, in waves of each ray's wavelength. Piston is removed per wavelength; tilt once per field (fit to the d
line, applied to all wavelengths). The image plane is shifted by a common ``dz`` (closed form) that minimizes the
weighted sum of squared OPD over fields and wavelengths: the WFE here is the best-focus WFE.

All lengths are EFL units (EFL = 1). Waves scale with the physical EFL, so every number is quoted at ``efl_ref_mm``;
`efl_dl_mm` converts a WFE into the largest EFL at which the design is diffraction-limited (Marechal, WFE <= lambda/14).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from protolens.core.config import Config
from protolens.core.types import PAD
from protolens.materials.dispersion import index_stack
from protolens.optics.aim import aim, stop_radius
from protolens.optics.geometry import field_set, pupil_pattern
from protolens.optics.paraxial import paraxial
from protolens.optics.trace import Trace, trace_poly
from protolens.optics.vignette import vignette_scales

Tensor = torch.Tensor
MARECHAL = 1.0 / 14.0  # diffraction limit, waves RMS
APPROX_SIGMA = 0.15  # Strehl by the Marechal exponential is flagged "approximate" above this many waves
FD_H = 5e-3  # EFL units: step of the finite-difference defocus derivative


@dataclass
class WavefrontOut:
    """Wavefront results per lens (B,), per field (B, F) or per wavelength and field (B, W, F)."""

    wfe: Tensor  # (B, F) polychromatic RMS wavefront error, waves at ``efl_ref_mm``
    strehl: Tensor  # (B, F) polychromatic Strehl ratio (Marechal)
    sigma: Tensor  # (B, W, F) RMS per wavelength, waves
    dz: Tensor  # (B,) image plane shift applied, EFL units
    frac_lost: Tensor  # (B, F) fraction of the pupil rays that did not trace
    approx: Tensor  # (B, F) bool: some sigma > 0.15 waves (Strehl approximate)
    opd: Tensor | None = None  # (B, W, F, R) waves, piston / tilt removed, at the shifted plane
    w: Tensor | None = None  # (B, F, R) normalized ray weights


def _sphere_opd(ray: tuple, n_img: Tensor, chief: tuple, xp: Tensor, dz: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """OPD (EFL units) of every ray against the d-chief reference sphere with the image plane at ``z = dz``.

    Args:
        ray: ``(x, y, L, M, N, opl)`` each (B, W, F, R), state at the image plane z = 0 (opl: path to that plane).
        n_img: (B, W, 1, 1) index of the image space.
        chief: ``(cx, cy, cL, cM, cN, copl)`` each (B, 1, F, 1): the d-line chief ray at z = 0.
        xp: (B, 1, F, 1) exit pupil z relative to z = 0 (negative: in front of the image plane).
        dz: scalar or (B, 1, 1, 1) plane shift.

    Returns:
        ``(opd, sx, sy)``: OPD = path(chief to sphere) - path(ray to sphere); where the rays meet the sphere.
    """
    x, y, L, M, N, opl = ray
    cx, cy, cL, cM, cN, copl = chief
    Ns, cNs = N.clamp_min(1e-9), cN.clamp_min(1e-9)
    xs, ys = x + dz * L / Ns, y + dz * M / Ns
    ops = opl + n_img * dz / Ns
    cxs, cys = cx + dz * cL / cNs, cy + dz * cM / cNs
    cops = copl + n_img * dz / cNs
    zc = xp - dz  # exit pupil z in the shifted plane's frame
    radius = torch.sqrt(cxs * cxs + cys * cys + zc * zc)
    qx, qy = xs - cxs, ys - cys  # q = P - C, z component 0
    qd = qx * L + qy * M
    disc = (qd * qd - (qx * qx + qy * qy) + radius * radius).clamp_min(0.0)
    side = torch.where(zc >= 0, torch.ones_like(zc), -torch.ones_like(zc))
    s = -qd + side * torch.sqrt(disc)
    opd = (cops + n_img * side * radius) - (ops + n_img * s)
    return opd, xs + s * L, ys + s * M


def _plane_operator(sx: Tensor, sy: Tensor, w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Scaled centred coordinates and the weighted-LSQ operator of the plane ``a + b u + c v``.

    Args:
        sx, sy: (B, F, R) ray coordinates on the sphere (d line).
        w: (B, F, R) weights summing to 1 over R (zeros allowed).

    Returns:
        ``(U, V, P)``: coordinates (B, F, R) and ``P`` (B, F, 3, R) with ``coef = P @ opd``.
    """
    mx, my = (w * sx).sum(-1, keepdim=True), (w * sy).sum(-1, keepdim=True)
    u, v = sx - mx, sy - my
    scale = torch.sqrt((w * (u * u + v * v)).sum(-1, keepdim=True)).clamp_min(1e-9)
    u, v = u / scale, v / scale
    X = torch.stack([torch.ones_like(u), u, v], -1)  # (B, F, R, 3)
    Xw = X * w.unsqueeze(-1)
    ridge = 1e-12 if X.dtype == torch.float64 else 1e-6  # fp32 cannot see 1e-12 next to 1: degenerate pupils singular
    A = Xw.transpose(-1, -2) @ X + ridge * torch.eye(3, dtype=X.dtype, device=X.device)
    P = torch.linalg.solve(A, Xw.transpose(-1, -2))  # (B, F, 3, R)
    return u, v, P


def _remove(v: Tensor, U: Tensor, V: Tensor, P: Tensor, w: Tensor, d_idx: int) -> Tensor:
    """Linear operator: tilt fitted to the d-line ``v`` removed from every wavelength, then piston per wavelength.

    Args:
        v: (B, W, F, R); U, V: (B, F, R); P: (B, F, 3, R); w: (B, F, R) normalized weights.
    """
    v = v - (w.unsqueeze(1) * v).sum(-1, keepdim=True)  # piston first: thousands of waves would meet the ridge
    coef = (P @ v[:, d_idx].unsqueeze(-1)).squeeze(-1)  # (B, F, 3)
    tilt = coef[..., 1:2] * U + coef[..., 2:3] * V
    r = v - tilt.unsqueeze(1)
    return r - (w.unsqueeze(1) * r).sum(-1, keepdim=True)


def wavefront(
    tr: Trace,
    n_fields: int,
    xp_par: Tensor,
    wls_um: Sequence[float],
    efl_ref_mm: float = 50.0,
    weights: Sequence[float] = (0.25, 0.5, 0.25),
    d_idx: int = 1,
    exit_pupil: str = "real",
    best_focus: bool = True,
    dz_min: Tensor | None = None,
    exact: bool = True,
    focus_iters: int = 2,
    field_w: Tensor | None = None,
    keep: bool = False,
) -> WavefrontOut:
    """Polychromatic RMS wavefront error and Strehl per field from a `trace_poly` result.

    The rays of field ``f`` are ``tr[..., f * R:(f + 1) * R]`` and ray 0 of each field is its chief ray (the centre of
    `pupil_pattern`, aimed at the stop centre). Rays with ``ok = False`` in any wavelength get weight 0.

    Args:
        tr: trace of shape (B, W, F * R).
        n_fields: F.
        xp_par: (B,) paraxial exit pupil z relative to the image plane (``Paraxial.xp_z - t_last``), EFL units.
        wls_um: W wavelengths, um; ``d_idx`` is the primary one.
        efl_ref_mm: physical EFL the waves are quoted at (EFL = 1 units scaled to this), mm.
        weights: spectral weights (W,), normalized here.
        exit_pupil: ``"real"`` (chief ray axis crossing; paraxial on axis) or ``"paraxial"`` (every field; optiland's
            convention, for parity tests).
        best_focus: shift the image plane to the common closed-form focus (default); False keeps z = 0.
        dz_min: (B,) lower bound of the shift (``-t_last``: the plane may not pass the last surface).
        exact: after the shift re-evaluate the OPD exactly at the new plane (else the linear model).
        field_w: (B, F) weights of the fields in the common focus (0 drops a field); default all 1.
        focus_iters: Newton steps of the focus search (each re-linearizes the OPD in the plane position); 1 is enough
            for training, evaluation uses 2.
        keep: also return ``opd`` and ``w``.

    Returns:
        `WavefrontOut`. The focus shift is differentiated through (the closed form is smooth).
    """
    B, W, FR = tr.x.shape
    F = n_fields
    R = FR // F
    dt = tr.x.dtype

    def g(v: Tensor) -> Tensor:
        return v.reshape(B, W, F, R)

    x, y, L, M, N, opl = (g(v) for v in (tr.x, tr.y, tr.L, tr.M, tr.N, tr.opl))
    ok = g(tr.ok).all(1)  # (B, F, R)
    n_img = tr.n_img.reshape(B, W, 1, 1)
    ch = tuple(v[:, d_idx : d_idx + 1, :, 0:1] for v in (x, y, L, M, N, opl))  # (B, 1, F, 1)
    cy, cM, cN = ch[1], ch[3], ch[4]
    xp_p = xp_par.to(dt).view(B, 1, 1, 1).expand(B, 1, F, 1)
    if exit_pupil == "real":
        use = cM.abs() > 1e-9
        xp = torch.where(use, -cy * cN / torch.where(use, cM, torch.ones_like(cM)), xp_p)
    else:
        xp = xp_p

    wt = ok.to(dt)
    wt = wt / wt.sum(-1, keepdim=True).clamp_min(1.0)  # (B, F, R); 0 when every ray of the field failed
    wl = torch.as_tensor(list(wls_um), dtype=dt, device=x.device)
    lam = (wl * 1e-3 / efl_ref_mm).view(1, W, 1, 1)  # wavelength in EFL units
    sw = torch.as_tensor(list(weights), dtype=dt, device=x.device)
    sw = (sw / sw.sum()).view(1, W, 1)

    ray = (x, y, L, M, N, opl)
    zero = torch.zeros(B, 1, 1, 1, dtype=dt, device=x.device)
    opd0, sx, sy = _sphere_opd(ray, n_img, ch, xp, zero)
    U, V, P = _plane_operator(sx[:, d_idx], sy[:, d_idx], wt)
    A = _remove(opd0 / lam, U, V, P, wt, d_idx)
    dz = torch.zeros(B, dtype=dt, device=x.device)
    if best_focus:
        fwt = wt if field_w is None else wt * field_w.to(dt).unsqueeze(-1)
        wA = (sw.unsqueeze(-1) * fwt.unsqueeze(1)).expand(B, W, F, R)
        h = zero + FD_H
        for k in range(focus_iters):
            dzv = dz.view(B, 1, 1, 1)
            if k > 0:  # re-linearize at the current plane
                A = _remove(_sphere_opd(ray, n_img, ch, xp, dzv)[0] / lam, U, V, P, wt, d_idx)
            gp = (_sphere_opd(ray, n_img, ch, xp, dzv + h)[0] - _sphere_opd(ray, n_img, ch, xp, dzv - h)[0]) / (
                2 * FD_H
            )
            G = _remove(gp / lam, U, V, P, wt, d_idx)
            ddz = -(wA * A * G).sum((1, 2, 3)) / (wA * G * G).sum((1, 2, 3)).clamp_min(1e-12)
            dz_new = dz + ddz
            if dz_min is not None:
                dz_new = torch.maximum(dz_new, dz_min.to(dt))
            A = A + (dz_new - dz).view(B, 1, 1, 1) * G  # linear model at the new plane
            dz = dz_new
        if exact:
            A = _remove(_sphere_opd(ray, n_img, ch, xp, dz.view(B, 1, 1, 1))[0] / lam, U, V, P, wt, d_idx)
    var = (wt.unsqueeze(1) * A * A).sum(-1)  # (B, W, F)
    sigma = torch.sqrt(var + 1e-14)
    wfe = torch.sqrt((sw * var).sum(1) + 1e-14)
    strehl = (sw * torch.exp(-(((2 * math.pi) * sigma) ** 2))).sum(1)
    n_ok = ok.to(dt).sum(-1)
    return WavefrontOut(
        wfe,
        strehl,
        sigma,
        dz,
        1.0 - n_ok / R,
        (sigma > APPROX_SIGMA).any(1),
        A if keep else None,
        wt if keep else None,
    )


def efl_dl_mm(wfe_waves: Tensor, efl_ref_mm: float = 50.0) -> Tensor:
    """Largest EFL (mm) at which a design is diffraction-limited: ``efl_ref * (1 / 14) / wfe`` (waves RMS at the ref).

    Waves scale linearly with EFL (lengths scale, the wavelength does not), so a lens with WFE ``w`` waves at
    ``efl_ref_mm`` has WFE <= 1/14 wave up to ``efl_ref_mm / (14 w)``.
    """
    return efl_ref_mm * MARECHAL / wfe_waves.clamp_min(1e-9)


@torch.no_grad()
def evaluate_wfe(
    c: Tensor,
    t: Tensor,
    tok: Tensor,
    nd: Tensor,
    ginv: Tensor,
    fnum: Tensor,
    hfov: Tensor,
    stop: int,
    cfg: Config,
    rings: int | None = None,
    dtype: torch.dtype = torch.float64,
    keep: bool = False,
) -> WavefrontOut:
    """Evaluation wavefront of canonical lenses (EFL = 1): own aim and trace, fp64, ``wfe_rings_eval`` pupil rings.

    Args:
        c, t: (B, N) curvatures, gaps (EFL units; the last real gap is the image distance).
        tok: (B, N) token ids; nd, ginv: (B, N) d-line index and 1/Vd.
        fnum, hfov: (B,) F/#, half field of view in degrees.
        rings: pupil rings (default ``cfg.losses.wfe_rings_eval``).
        dtype: working precision (fp64 for checks).

    Returns:
        `WavefrontOut` at ``cfg.losses.efl_ref_mm`` over the config fields (best focus, two Newton steps).
    """
    lc = cfg.losses
    c, t, nd, ginv, fnum, hfov = (v.to(dtype) for v in (c, t, nd, ginv, fnum, hfov))
    pad = tok == PAD
    w_um = (cfg.wavelengths_um["F"], cfg.wavelengths_um["d"], cfg.wavelengths_um["C"])
    n3 = index_stack(tok, nd, ginv, list(w_um))
    px = paraxial(c, t, n3[:, 1], pad, stop)
    B, dev = c.shape[0], c.device
    qx, qy = pupil_pattern(rings or lc.wfe_rings_eval, dev, dtype)
    R = qx.numel()
    frac, fw = field_set(lc.field_fracs, lc.mid_field, hfov)
    nF = len(frac)
    half = torch.deg2rad(hfov).clamp_max(math.radians(89.0)).unsqueeze(-1)
    theta = (half * frac).repeat_interleave(R, dim=1)
    pxs, pys = qx.repeat(nF).expand(B, -1).contiguous(), qy.repeat(nF).expand(B, -1).contiguous()
    rs = stop_radius(c, t, n3[:, 1], pad, stop, 0.5 / fnum)
    if lc.vignette:
        vig = vignette_scales(c, t, n3[:, 1], pad, stop, fnum, half.squeeze(-1), frac, rs, lc.vig_min)
        sc = torch.where(vig > 0, vig, torch.ones_like(vig)).repeat_interleave(R, dim=1)
        pxs, pys = pxs * sc, pys * sc
    x0, y0 = aim(c, t, n3[:, 1], pad, stop, theta, pxs, pys, rs, iters=8 if float(hfov.max()) > 45.0 else 4)
    tr = trace_poly(c, t, n3, pad, x0, y0, theta, heights=False)
    t_last = (t * (~pad)).gather(1, ((~pad).int().cumsum(1).argmax(1)).unsqueeze(1)).squeeze(1)
    out = wavefront(
        tr, nF, px.xp_z - t_last, w_um, lc.efl_ref_mm, lc.wfe_weights, dz_min=-t_last, field_w=fw, keep=keep
    )
    # unused fields (the 0.5 field of narrow lenses): no error, perfect Strehl, so worst-field reductions ignore them
    out.wfe = out.wfe * fw
    out.strehl = torch.where(fw > 0, out.strehl, torch.ones_like(out.strehl))
    out.frac_lost = out.frac_lost * fw
    out.approx = out.approx & (fw > 0)
    return out
