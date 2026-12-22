"""Physics losses and quality metrics on the stop-aligned grid at EFL = 1.

One call, `evaluate`, runs paraxial, aiming (no grad) and the polychromatic trace and returns every loss term per lens
plus the metrics the baseline and filters use. Lengths are in EFL units; physical scale enters only through ``efl_mm``
(the quality score in Airy radii).

Best focus is closed form : moving the image plane by dz
moves a ray's image point by dz * (L / N, M / N), so the dz minimizing the summed squared spot about each field's
centroid is one least-squares coefficient, shared by all fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from protolens.core.config import Config
from protolens.core.types import GLASS, PAD
from protolens.materials.dispersion import index_stack
from protolens.materials.glassmap import GlassMap
from protolens.optics.aim import aim, stop_radius
from protolens.optics.geometry import field_set, pupil_pattern, sag
from protolens.optics.paraxial import normalize_power, paraxial, power
from protolens.optics.trace import trace_poly
from protolens.optics.vignette import vignette_scales
from protolens.optics.wavefront import efl_dl_mm, wavefront

Tensor = torch.Tensor
EPS_WFE = 1e-4  # waves; floor of the log wavefront term
EPS_LOG = 1e-7  # EFL units; below any useful spot (Airy radius at F/22, EFL 1000 mm is 1.5e-5)
WL_D_MM = 0.5875618e-3


@dataclass
class LossOut:
    """Per-lens results (B,) unless noted."""

    terms: dict[str, Tensor]  # spot, dist, clear, fail, glass, power
    total: Tensor
    metrics: dict[str, Tensor] = field(default_factory=dict)
    parts: dict[str, Tensor] = field(default_factory=dict)  # signed residual blocks for least squares (want_parts)


def _best_focus(
    x: Tensor, y: Tensor, vx: Tensor, vy: Tensor, w: Tensor, t_last: Tensor
) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
    """Per-field RMS (B, F) after the shared closed-form focus shift; also returns the shift (B,) and the weighted
    residuals ``(sqrt(w) ex, sqrt(w) ey)`` (B, F, K) whose sum of squares is the RMS squared.

    Args:
        x, y: (B, F, K) image-plane ray coordinates.
        vx, vy: (B, F, K) slopes L/N, M/N.
        w: (B, F, K) weights (0 for failed rays), normalized per field.
        t_last: (B,) last gap; the plane may not move in front of the last surface.
    """
    ax, ay = x - (w * x).sum(-1, keepdim=True), y - (w * y).sum(-1, keepdim=True)
    bx, by = vx - (w * vx).sum(-1, keepdim=True), vy - (w * vy).sum(-1, keepdim=True)
    num = (w * (ax * bx + ay * by)).sum((-1, -2))
    den = (w * (bx * bx + by * by)).sum((-1, -2)).clamp_min(1e-12)
    dz = torch.maximum(-num / den, -t_last)
    ex, ey = ax + dz.view(-1, 1, 1) * bx, ay + dz.view(-1, 1, 1) * by
    return torch.sqrt((w * (ex * ex + ey * ey)).sum(-1) + 1e-14), dz, (w.sqrt() * ex, w.sqrt() * ey)


def evaluate(
    c: Tensor,
    t: Tensor,
    tok: Tensor,
    nd: Tensor,
    ginv: Tensor,
    fnum: Tensor,
    hfov: Tensor,
    stop: int,
    cfg: Config,
    gmap: GlassMap | None = None,
    efl_mm: Tensor | None = None,
    normalize: bool = False,
    wls_um: tuple[float, float, float] | None = None,
    with_wfe: bool | None = None,
    want_parts: bool = False,
    vig_in: Tensor | None = None,
    all_fields: bool = False,
) -> LossOut:
    """Losses and metrics for a batch.

    Args:
        c: (B, N) curvatures, 1/EFL.
        t: (B, N) gaps after each slot, EFL units (the last real slot's gap is the image distance).
        tok: (B, N) token ids (PAD / AIR / GLASS).
        nd: (B, N) d-line index (PAD, AIR: 1).
        ginv: (B, N) 1/Vd (0 for AIR, PAD, ideal glass).
        fnum: (B,) F/# (EPD = 1 / fnum at EFL = 1).
        hfov: (B,) half field of view, degrees.
        stop: stop slot index.
        cfg: config (``losses`` and wavelengths).
        gmap: glass map for L_glass (None: L_glass = 0).
        efl_mm: (B,) physical EFL in mm for the Airy-radius quality score (default 1.0, i.e. units of EFL).
        normalize: rescale to EFL = 1 in power space first (generator output); otherwise c, t are used as given.
        wls_um: (F, d, C) wavelengths in um.
        with_wfe: also compute the wavefront terms and metrics (default: when ``cfg.losses.merit`` is not "spot").
        vig_in: (B, F) precomputed pupil scales, reused instead of recomputed (finite differences hold them fixed).
        all_fields: keep the 0.5 field even if no lens of the batch uses it, so that pieces of one mixed batch have the
            same shape (see `field_set`).
        want_parts: also return the residual blocks (`LossOut.parts`) for least-squares solvers: ``spot`` (B, F, 3R, 2)
            in Airy radii, ``wfe`` (B, W, F, R) in waves, hinge residuals ``dist``, ``clear``, ``glass``, ``fail`` and
            ``power`` in EFL units (each squares to its loss term, up to the per-term mean).

    Returns:
        `LossOut`; ``terms`` are the unweighted per-lens terms, ``total`` the config-weighted sum.
    """
    lc = cfg.losses
    pad = tok == PAD
    w_um = wls_um or (cfg.wavelengths_um["F"], cfg.wavelengths_um["d"], cfg.wavelengths_um["C"])
    n3 = index_stack(tok, nd, ginv, list(w_um))  # (B, 3, N)
    n_d = n3[:, 1]
    phi, bfd = power(c, t, n_d, pad)
    l_power = torch.relu(lc.phi_min - phi) ** 2
    if normalize:
        c, t, l_power = normalize_power(c, t, phi, lc.phi_min)
        phi, bfd = power(c, t, n_d, pad)
    B, N = c.shape
    dev, dt = c.device, c.dtype

    # ---- rays: hexapolar pupil at each field, aimed at the stop on the d line (no grad)
    qx, qy = pupil_pattern(lc.pupil_rings, dev, dt)
    R = qx.numel()
    # (F,) fractions, (B, F) weights (0: field not used)
    frac, fw = field_set(lc.field_fracs, lc.mid_field, hfov.to(dt), all_fields)
    nF = len(frac)
    half = torch.deg2rad(hfov.to(dt)).clamp_max(math.radians(89.0)).unsqueeze(-1)
    theta = (half * frac).repeat_interleave(R, dim=1)  # (B, F*R), field-major
    pxs, pys = qx.repeat(nF).expand(B, -1).contiguous(), qy.repeat(nF).expand(B, -1).contiguous()
    with torch.no_grad():
        rs = stop_radius(c, t, n_d, pad, stop, 0.5 / fnum.to(dt))
        vig = None
        if lc.vignette:
            vig = vig_in
            if vig is None:
                vig = vignette_scales(c, t, n_d, pad, stop, fnum.to(dt), half.squeeze(-1), frac, rs, lc.vig_min)
            sc = torch.where(vig > 0, vig, torch.ones_like(vig)).repeat_interleave(R, dim=1)
            pxs, pys = pxs * sc, pys * sc
        x0, y0 = aim(c, t, n_d, pad, stop, theta, pxs, pys, rs, iters=8 if float(hfov.max()) > 45.0 else 4)
    ray_w = fw.repeat_interleave(R, dim=1)  # rays of unused fields do not size the clear aperture
    tr = trace_poly(c, t, n3, pad, x0, y0, theta, ray_w=ray_w)  # (B, 3, F*R)

    ok = tr.ok.view(B, 3, nF, R)
    okf = ok.to(dt)
    t_last = (t * (~pad)).gather(1, ((~pad).int().cumsum(1).argmax(1)).unsqueeze(1)).squeeze(1)

    # ---- polychromatic spot about the polychromatic centroid, shared best focus
    def per_field(v: Tensor) -> Tensor:  # (B, 3, F*R) -> (B, F, 3*R)
        return v.view(B, 3, nF, R).permute(0, 2, 1, 3).reshape(B, nF, 3 * R)

    w = per_field(okf)
    w = w / w.sum(-1, keepdim=True).clamp_min(1.0) * fw.unsqueeze(-1)  # unused fields drop out of the shared focus
    rms_poly, dz, res_poly = _best_focus(
        per_field(tr.x), per_field(tr.y), per_field(tr.L / tr.N), per_field(tr.M / tr.N), w, t_last
    )
    fsum = fw.sum(-1).clamp_min(1.0)
    l_spot = (torch.log(rms_poly + EPS_LOG) * fw).sum(-1) / fsum

    # ---- d-line only (quality score), its own best focus
    def d_field(v: Tensor) -> Tensor:  # (B, 3, F*R) -> (B, F, R) at d
        return v[:, 1].view(B, nF, R)

    wd = ok[:, 1].to(dt)
    wd = wd / wd.sum(-1, keepdim=True).clamp_min(1.0)
    rms_d, _, _ = _best_focus(d_field(tr.x), d_field(tr.y), d_field(tr.L / tr.N), d_field(tr.M / tr.N), wd, t_last)
    em = efl_mm.to(dt) if efl_mm is not None else torch.ones(B, device=dev, dtype=dt)
    airy_mm = 1.22 * WL_D_MM * fnum.to(dt)
    rms_airy = rms_d * em.unsqueeze(-1) / airy_mm.unsqueeze(-1) * fw  # (B, F), 0 for unused fields

    # ---- distortion: chief ray (ray 0 of each field) at d against EFL * tan(theta)
    # chief ray moved to the paraxial image plane (the image plane of a candidate need not be at focus)
    yc = (tr.y[:, 1] + (bfd - t_last).unsqueeze(-1) * tr.M[:, 1] / tr.N[:, 1]).view(B, nF, R)[:, :, 0]
    ang = half * frac
    ref_f = torch.tan(ang)
    if lc.dist_map == "auto":  # f theta above the switch (fisheye mapping); yc is the image height at EFL = 1
        ref_f = torch.where(half > math.radians(lc.dist_hfov_switch), ang, ref_f)
    off = frac > 0
    dist = (yc[:, off] - ref_f[:, off]) / ref_f[:, off].clamp_min(1e-9)
    dist = torch.where(torch.isfinite(dist), dist, torch.zeros_like(dist))
    fwo = fw[:, off]
    d_max = torch.where(
        half > math.radians(lc.dist_hfov_switch), torch.full_like(half, lc.d_max_wide), torch.full_like(half, lc.d_max)
    )
    if lc.dist_map != "auto":
        d_max = torch.full_like(half, lc.d_max)
    d_viol = torch.relu(dist.abs() - d_max)
    l_dist = ((d_viol**2) * fwo).sum(-1) / fwo.sum(-1).clamp_min(1.0)

    # ---- clearance: CT, air gaps, edge thickness at the traced clear aperture
    ca = tr.ca  # (B, N)
    real = ~pad
    nxt_real = torch.cat([real[:, 1:], torch.zeros_like(real[:, :1])], 1)
    pair = real & nxt_real
    c_nx, ca_nx = (
        torch.cat([c[:, 1:], torch.zeros_like(c[:, :1])], 1),
        torch.cat([ca[:, 1:], torch.zeros_like(ca[:, :1])], 1),
    )
    H = torch.maximum(ca, ca_nx)
    edge = t + sag(c_nx, H) - sag(c, H)
    glass = tok == GLASS
    z = torch.zeros_like(t)
    last = real & ~nxt_real
    img_clr = t - sag(c, ca)

    def clear_res(k: float) -> Tensor:
        """Clearance hinge violations (B, 3N) with all minima scaled by k: edge, centre / gap, image side."""
        req_edge = torch.where(glass, torch.full_like(t, lc.min_edge * k), torch.full_like(t, lc.min_air * k))
        req_ct = torch.where(glass, torch.full_like(t, lc.min_ct_glass * k), torch.full_like(t, lc.min_air * k))
        blocks = [
            torch.where(pair, torch.relu(req_edge - edge), z),
            torch.where(pair, torch.relu(req_ct - t), z),
            torch.where(last, torch.relu(lc.min_air * k - img_clr), z),
        ]
        if lc.max_ct_ratio is not None:  # glass elements: centre thickness at most ``max_ct_ratio`` x diameter
            blocks.append(torch.where(pair & glass, torch.relu(t - lc.max_ct_ratio / k * 2 * H), z))
        return torch.cat(blocks, -1)

    def clearance(k: float) -> Tensor:
        """Squared clearance violations with all minima scaled by k."""
        return (clear_res(k) ** 2).sum(-1)

    l_clear = clearance(lc.clear_scale)

    fail_r = tr.fail.view(B, 3, nF, R) * fw.view(B, 1, nF, 1)
    l_fail = fail_r.flatten(1).sum(-1) / (fw.sum(-1) * 3 * R)
    if gmap is not None:
        pen = gmap.penalty(nd, ginv)
        l_glass = torch.where(glass, pen, z).sum(-1) / glass.sum(-1).clamp_min(1)
    else:
        l_glass = torch.zeros(B, device=dev, dtype=dt)

    wmet: dict[str, Tensor] = {}
    wf_opd = None
    l_wfe = torch.zeros(B, device=dev, dtype=dt)
    if lc.merit != "spot" if with_wfe is None else with_wfe:
        wf = wavefront(
            tr,
            nF,
            paraxial(c, t, n_d, pad, stop).xp_z - t_last,
            w_um,
            lc.efl_ref_mm,
            lc.wfe_weights,
            dz_min=-t_last,
            exact=False,
            focus_iters=1,
            field_w=fw,
            keep=want_parts,
        )
        if want_parts:
            wf_opd = (
                wf.opd
                * fw.view(B, 1, nF, 1)
                * (
                    wf.w.unsqueeze(1)
                    * torch.as_tensor(lc.wfe_weights, dtype=dt, device=dev).view(1, -1, 1, 1)
                    / sum(lc.wfe_weights)
                ).sqrt()
            )
        l_wfe = (torch.log(wf.wfe + EPS_WFE) * fw).sum(-1) / fsum
        wmet = {
            "wfe": wf.wfe,
            "wfe_worst": (wf.wfe * fw).amax(-1),
            "strehl_worst": torch.where(fw > 0, wf.strehl, torch.ones_like(wf.strehl)).amin(-1),
            "efl_dl_mm": efl_dl_mm((wf.wfe * fw).amax(-1), lc.efl_ref_mm),
            "wfe_dz": wf.dz,
        }

    parts: dict[str, Tensor] = {}
    if want_parts:
        airy_efl = (1.22 * WL_D_MM * fnum.to(dt) / em).view(B, 1, 1)
        parts = {
            "spot": torch.stack(res_poly, -1) / airy_efl.unsqueeze(-1) * fw.view(B, nF, 1, 1),
            "dist": d_viol * fwo,
            "clear": clear_res(lc.clear_scale),
            "fail": fail_r.flatten(1),
            "glass": torch.sqrt(torch.where(glass, pen, z) + 1e-12) - 1e-6 if gmap is not None else z,
            "power": torch.relu(lc.phi_min - phi).unsqueeze(-1),
        }
        if wf_opd is not None:
            parts["wfe"] = wf_opd

    terms = {
        "spot": l_spot,
        "dist": l_dist,
        "clear": l_clear,
        "fail": l_fail,
        "glass": l_glass,
        "power": l_power,
        "wfe": l_wfe,
    }
    wts = dict(lc.weights)
    if lc.merit == "wfe":
        wts["spot"] = 0.0
    elif lc.merit == "spot":
        wts["wfe"] = 0.0
    total = sum(wts.get(k, 1.0) * v for k, v in terms.items())
    act = (fw > 0).view(B, 1, nF, 1)
    n_fail = ((~ok) & act).flatten(1).sum(-1)
    metrics = {
        "rms_airy": rms_airy,
        "rms_airy_worst": rms_airy.amax(-1),
        "rms_poly": rms_poly,
        "dist": dist,
        "n_fail_rays": n_fail,
        "ok_axis": ok[:, :, 0].flatten(1).all(-1),
        "ok_edge": ok[:, :, -1].flatten(1).all(-1),
        "ok_all": ~((~ok) & act).flatten(1).any(-1),
        "vig": vig if vig is not None else torch.ones(B, nF, device=dev, dtype=dt),
        "focus_shift": dz,
        "phi": phi,
        "clear_aperture": ca,
        "clear_raw": clearance(1.0) if lc.clear_scale != 1.0 else l_clear,
        **wmet,
    }
    return LossOut(terms, total, metrics, parts)
