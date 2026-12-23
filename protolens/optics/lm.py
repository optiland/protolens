"""Batched Levenberg-Marquardt (damped least squares) in encoded space.

Residual blocks come from `losses.evaluate(want_parts=True)` so validity rules stay in one place; the Jacobian is a
batched forward finite difference on the eager tracer; parameters are the encoded x of the stop-aligned grid, packed
per lens.

Lens merit is a least-squares problem: the polychromatic spot (Airy radii), the polychromatic OPD (waves) and every
constraint (clearance, distortion, glass region, ray failure, power) are residual blocks. One iteration per lens:
residuals and Jacobian at the canonical state, three damped steps ``(J'J + m lam D) d = -J'r`` (D = diag(J'J)),
trial residuals, take the best trial, accept it if the cost fell, then project (EFL = 1, image plane at best focus).
The best *valid* state seen is returned, like `polish`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from protolens.core.config import Config
from protolens.core.encoding import Stats, decode, encode, vd_from_ginv
from protolens.core.types import GLASS, PAD
from protolens.materials.dispersion import index_stack
from protolens.materials.glassmap import GlassMap
from protolens.optics.losses import LossOut, evaluate
from protolens.optics.paraxial import normalize_power, power
from protolens.optics.polish import canonicalize, get_ctx, margin_cfg, notify

Tensor = torch.Tensor
# residual scale of each constraint block: a violation of 1 / scale costs 1 (spot: Airy radii, wfe: waves)
CON_SCALE = {"dist": 200.0, "clear": 1e3, "fail": 30.0, "glass": 20.0, "power": 1e3}
STEP_MAX = 0.5  # largest change of one encoded parameter per iteration
DAMP = (0.1, 1.0, 10.0)


@dataclass
class LMOut:
    """LM results. x (B, N, 4) canonical encoding of the best state; q (B,) worst-field spot score at ``efl_mm``."""

    x: Tensor
    valid: Tensor
    q: Tensor
    wfe: Tensor  # (B,) worst-field polychromatic WFE, waves at cfg.losses.efl_ref_mm
    cost: Tensor  # (B,) final least-squares cost
    cost0: Tensor  # (B,) initial cost


def free_mask(tok: Tensor, free_glass: bool = True) -> Tensor:
    """(B, N, 4) bool: c, t of real slots (not the last real t: the image plane is projected to focus) and, when
    ``free_glass``, nd and 1/Vd of GLASS slots."""
    real, gl = (tok != PAD).unsqueeze(-1), (tok == GLASS).unsqueeze(-1)
    dev = tok.device
    ct = torch.tensor([True, True, False, False], device=dev)
    gd = torch.tensor([False, False, True, True], device=dev)
    m = (real & ct) | (gl & gd) if free_glass else (real & ct)
    last = ((tok != PAD).int().cumsum(1)).argmax(1)
    m[torch.arange(len(tok), device=dev), last, 1] = False
    return m


def residuals(
    x: Tensor,
    tok: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config,
    st: Stats,
    gm: GlassMap | None,
    efl_mm: float,
    merit: str,
    hyb: float = 1.0,
    vig: Tensor | None = None,
    all_fields: bool = False,
) -> tuple[Tensor, LossOut]:
    """Residual vector (B, M) of encoded ``x`` (EFL normalized inside) and the `LossOut` (metrics, validity).

    ``vig`` fixes the pupil scales (B, F) instead of recomputing them; ``all_fields``: see `losses.evaluate`."""
    c, t, nd, ginv = decode(st, tok, x)
    em = torch.full((x.shape[0],), float(efl_mm), device=x.device, dtype=x.dtype)
    o = evaluate(
        c,
        t,
        tok,
        nd,
        ginv,
        y[:, 0],
        y[:, 1],
        stop,
        cfg,
        gm,
        em,
        normalize=True,
        with_wfe=merit != "spot",
        want_parts=True,
        vig_in=vig,
        all_fields=all_fields,
    )
    B = x.shape[0]
    blocks = []
    if merit in ("spot", "hybrid"):
        blocks.append(o.parts["spot"].reshape(B, -1))
    if merit in ("wfe", "hybrid"):
        blocks.append(hyb * o.parts["wfe"].reshape(B, -1))
    for k, s in CON_SCALE.items():
        blocks.append(s * o.parts[k].reshape(B, -1))
    r = torch.cat(blocks, 1)
    return torch.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3), o


def lm_valid(o: LossOut) -> Tensor:
    """Valid before glass snapping: every ray traces, clearance and power hold (glass is snapped in `finalize`)."""
    return (o.metrics["n_fail_rays"] == 0) & (o.metrics["clear_raw"] <= 1e-8) & (o.terms["power"] <= 1e-12)


@torch.no_grad()
def normalize_x(tok: Tensor, x: Tensor, stop: int, cfg: Config, st: Stats) -> Tensor:
    """Power-normalize to EFL = 1 (the gaps stay; focus is handled analytically by the merit)."""
    c, t, nd, ginv = decode(st, tok, x)
    n_d = index_stack(tok, nd, ginv, [cfg.wavelengths_um["d"]])[:, 0]
    c, t, _ = normalize_power(c, t, power(c, t, n_d, tok == PAD)[0], cfg.losses.phi_min)
    return torch.nan_to_num(encode(st, tok, c, t, nd, vd_from_ginv(ginv)), nan=0.0)


def _eval_chunks(fn, x: Tensor, tok: Tensor, y: Tensor, chunk: int, vig: Tensor | None = None) -> Tensor:
    """Residuals of a large batch in memory-sized pieces; ``vig`` (rows, F) fixes the pupil scales when given."""

    def piece(v: Tensor | None, i: int) -> Tensor | None:
        return None if v is None else v[i : i + chunk]

    return torch.cat([fn(piece(x, i), piece(tok, i), piece(y, i), piece(vig, i))[0] for i in range(0, len(x), chunk)])


@torch.no_grad()
def _lm_chunk(
    tok: Tensor,
    x0: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config,
    st: Stats,
    gm: GlassMap,
    merit: str,
    iters: int,
    free_glass: bool,
    efl_mm: float,
    select: str,
    fd: float,
    lam0: float,
    hyb: float,
    sub: int,
) -> LMOut:
    B, N, _ = x0.shape
    dev, dt = x0.device, x0.dtype
    cfgm = margin_cfg(cfg, 1.05, 1000.0)
    wide = bool((y[:, 1] > 40.0).any())  # pieces of the batch must agree on the set of fields

    def fn(xx: Tensor, tk: Tensor, yy: Tensor, vv: Tensor | None = None):
        return residuals(xx, tk, yy, stop, cfgm, st, gm, efl_mm, merit, hyb, vv, wide)

    mask = free_mask(tok, free_glass).reshape(B, -1)  # (B, 4N)
    cnt = mask.sum(1)
    P = int(cnt.max())
    order = torch.argsort((~mask).int(), dim=1, stable=True)[:, :P]  # packed indices of the free dims (B, P)
    pvalid = torch.arange(P, device=dev).unsqueeze(0) < cnt.unsqueeze(1)
    x = normalize_x(tok, x0, stop, cfg, st)
    lam = torch.full((B,), lam0, device=dev, dtype=torch.float64)
    inf = torch.full((B,), float("inf"), device=dev, dtype=dt)
    best_x, best_key, best_valid = x.clone(), inf.clone(), torch.zeros(B, dtype=torch.bool, device=dev)
    best_q, best_w = inf.clone(), inf.clone()
    cost0 = cost = None

    def record(o: LossOut, xx: Tensor, r: Tensor) -> None:
        nonlocal best_x, best_key, best_valid, best_q, best_w
        v = lm_valid(o) & torch.isfinite(r).all(1)
        q = torch.nan_to_num(o.metrics["rms_airy_worst"], nan=float("inf"))
        w = torch.nan_to_num(o.metrics.get("wfe_worst", q), nan=float("inf"))
        key = q if select == "q" else w
        cost_now = (r.double() ** 2).sum(1).to(dt)
        # a never-valid lens keeps its lowest-cost state; key then holds that cost
        kk = torch.where(v, key, cost_now)
        better = torch.where(v, ~best_valid | (key < best_key), ~best_valid & (kk < best_key)) & torch.isfinite(kk)
        best_x[better] = xx[better]
        best_key = torch.where(better, kk, best_key)
        best_q = torch.where(better, q, best_q)
        best_w = torch.where(better, w, best_w)
        best_valid = best_valid | (better & v)

    for it in range(iters + 1):
        # ---- residuals + forward finite-difference Jacobian in one batch (element 0 of each lens is the base)
        flat = x.reshape(B, -1)
        base = flat.unsqueeze(1).repeat(1, P + 1, 1)
        j = torch.arange(P, device=dev)
        bidx = torch.arange(B, device=dev).unsqueeze(1).expand(B, P)
        base[bidx[pvalid], j.unsqueeze(0).expand(B, P)[pvalid] + 1, order[pvalid]] += fd
        xb = base.reshape(B * (P + 1), N, 4)
        tb = tok.repeat_interleave(P + 1, 0)
        yb = y.repeat_interleave(P + 1, 0)
        # base lenses first: validity / best state and the pupil scales that the finite differences hold fixed
        r_base, o_base = fn(x, tok, y)
        record(o_base, x, r_base)
        vb = o_base.metrics["vig"].repeat_interleave(P + 1, 0)
        R = _eval_chunks(fn, xb, tb, yb, sub, vb).view(B, P + 1, -1)
        r0 = R[:, 0]
        cst = (r0.double() ** 2).sum(1)
        if cost0 is None:
            cost0 = cst.to(dt)
        cost = cst.to(dt)
        if it == iters:
            break
        Jm = ((R[:, 1:] - r0.unsqueeze(1)) / fd).transpose(1, 2).double()  # (B, M, P)
        Jm = Jm * pvalid.unsqueeze(1)
        A = Jm.transpose(1, 2) @ Jm
        g = (Jm.transpose(1, 2) @ r0.double().unsqueeze(-1)).squeeze(-1)
        D = torch.diagonal(A, dim1=1, dim2=2).clamp_min(1e-6)
        trials = []
        for m in DAMP:
            Ad = A + torch.diag_embed((m * lam).unsqueeze(1) * D)
            d = (-torch.linalg.solve(Ad, g.unsqueeze(-1)).squeeze(-1)).clamp(-STEP_MAX, STEP_MAX) * pvalid
            xt = flat.clone()
            xt.scatter_add_(1, order, d.to(dt) * pvalid)
            trials.append(xt.view(B, N, 4))
        xt_all = torch.cat(trials)
        tt, yt = tok.repeat(len(DAMP), 1), y.repeat(len(DAMP), 1)
        rt = _eval_chunks(fn, xt_all, tt, yt, sub).view(len(DAMP), B, -1)
        ct = (rt.double() ** 2).sum(-1)  # (3, B)
        k = ct.argmin(0)
        cbest = ct.gather(0, k.unsqueeze(0)).squeeze(0)
        acc = cbest < cst
        xnew = torch.stack(trials)[k, torch.arange(B, device=dev)]
        xnew = torch.where(acc.view(B, 1, 1), xnew, x)
        x = normalize_x(tok, xnew, stop, cfg, st)
        notify("lm", it, x)
        mk = torch.tensor(DAMP, device=dev, dtype=torch.float64)[k]
        lam = torch.where(acc, (lam * mk / 3.0).clamp_min(1e-9), (lam * 30.0).clamp_max(1e9))
    # project the best states to the canonical form (focus shift only where every ray traces)
    xc = canonicalize(tok, best_x, y, stop, cfg, st, gm, efl_mm)
    best_x = torch.where(best_valid.view(B, 1, 1), xc, best_x)
    notify("lm_best", iters, best_x)
    return LMOut(best_x, best_valid, best_q, best_w, cost, cost0)


def lm(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config | None = None,
    merit: str = "spot",
    iters: int = 30,
    free_glass: bool = True,
    efl_mm: float = 50.0,
    chunk: int = 64,
    fd: float | None = None,
    lam0: float = 1e-2,
    hyb: float = 1.0,
    sub: int = 4096,
    dtype: torch.dtype = torch.float32,
) -> LMOut:
    """Levenberg-Marquardt on a batch of lenses.

    Args:
        tok: (B, N) token ids.
        x: (B, N, 4) encoded start (any EFL; normalized in power space).
        y: (B, 2) (F/#, HFOV deg).
        stop: stop slot index.
        merit: ``"spot"`` (polychromatic spot in Airy radii), ``"wfe"`` (OPD in waves) or ``"hybrid"`` (both, WFE
            block scaled by ``hyb``).
        iters: LM iterations.
        free_glass: nd and 1/Vd of GLASS slots are free (else c, t only).
        efl_mm: physical EFL for the Airy-radius score.
        chunk: lenses per LM batch; ``sub``: traces per forward pass (memory).
        fd: finite-difference step in encoded units (default 2e-3 fp32, 1e-5 fp64).
        dtype: working precision (``torch.float64`` for the WFE stage near the diffraction limit).

    Returns:
        `LMOut` with the best valid state per lens (best q for ``spot``, best WFE otherwise), else the lowest-cost one.
    """
    cfg0, st, gm = get_ctx(cfg)
    fd = fd or (2e-3 if dtype == torch.float32 else 1e-5)
    sel = "q" if merit == "spot" else "wfe"
    xs, ys = x.to(dtype), y.to(dtype)
    outs = []
    i = 0
    while i < len(tok):
        sl = slice(i, i + chunk)
        try:
            outs.append(
                _lm_chunk(
                    tok[sl],
                    xs[sl],
                    ys[sl],
                    stop,
                    cfg0,
                    st,
                    gm,
                    merit,
                    iters,
                    free_glass,
                    efl_mm,
                    sel,
                    fd,
                    lam0,
                    hyb,
                    sub,
                )
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk <= 1:
                raise
            chunk = max(1, chunk // 2)
            sub = max(64, sub // 2)
            print(f"OOM: lm chunk -> {chunk}", flush=True)
            continue
        i += outs[-1].x.shape[0]

    def cat(name: str) -> Tensor:
        return torch.cat([getattr(o, name) for o in outs])

    return LMOut(cat("x").to(x.dtype), cat("valid"), cat("q"), cat("wfe"), cat("cost"), cat("cost0"))


def polish_lm(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config | None = None,
    stages: tuple[str, ...] = ("spot", "wfe"),
    iters: tuple[int, ...] = (30, 30),
    ct_iters: int = 10,
    free_glass: bool = True,
    efl_mm: float = 50.0,
    chunk: int = 64,
    warm: int = 0,
    wfe_dtype: torch.dtype = torch.float32,
) -> LMOut:
    """Staged LM, optionally after ``warm`` Adam steps that rescue broken starts (LM does not heal lenses whose rays
    do not trace; the robust log-spot Adam objective does).

    Each stage starts from the previous stage's best state; then glasses are snapped to the catalog and a final
    c, t-only stage runs with the last stage's merit. The WFE stages run in ``wfe_dtype`` (fp32: 20x faster than eager
    fp64 here, the same optimum to 15 %; fp64 helps only near the diffraction limit where the OPD is a small
    difference of large paths).

    Returns:
        `LMOut` of the final state; ``valid`` and ``q`` are the full `check` (glass included) at ``efl_mm``.
    """
    from protolens.optics.polish import check, polish, snap_glass

    cfg0, st, gm = get_ctx(cfg)
    out = None
    if warm:
        x = polish(tok, x, y, stop, cfg0, steps=warm, efl_mm=efl_mm).x
    for m, n in zip(stages, iters, strict=True):
        out = lm(
            tok,
            x if out is None else out.x,
            y,
            stop,
            cfg0,
            m,
            n,
            free_glass,
            efl_mm,
            chunk,
            dtype=wfe_dtype if m != "spot" else torch.float32,
        )
    xs, _, _ = snap_glass(tok, out.x, st, gm)
    last = stages[-1]
    fin = lm(
        tok,
        xs,
        y,
        stop,
        cfg0,
        last,
        ct_iters,
        False,
        efl_mm,
        chunk,
        dtype=wfe_dtype if last != "spot" else torch.float32,
    )
    # the c, t stage returns its best valid state; if none was valid keep the snapped start
    xf = torch.where(fin.valid.view(-1, 1, 1), fin.x, xs)
    ck = check(tok, xf, y, stop, cfg0, efl_mm)
    return LMOut(xf, ck.valid, ck.q, ck.wfe, fin.cost, out.cost0)


def refine_lm(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config | None = None,
    stages: tuple[str, ...] = ("spot", "wfe"),
    iters: tuple[int, ...] = (15, 15),
    ct_iters: int = 10,
    efl_mm: float = 50.0,
    chunk: int = 64,
    key: str = "q",
) -> LMOut:
    """LM refinement of already valid lenses (polished, glasses snapped): returns per lens the better of the input and
    the LM result by ``key`` (``"q"`` worst-field spot score or ``"wfe"``), the LM result only if it is valid.

    This is where LM wins (it converges tighter than Adam from a good start); it does not rescue broken starts.
    """
    from protolens.optics.polish import check

    cfg0 = get_ctx(cfg)[0]
    base = check(tok, x, y, stop, cfg0, efl_mm)
    out = polish_lm(tok, x, y, stop, cfg0, stages, iters, ct_iters, True, efl_mm, chunk)
    k_new, k_old = (out.q, base.q) if key == "q" else (out.wfe, base.wfe)
    take = out.valid & (k_new < k_old) | ~base.valid & out.valid
    xr = torch.where(take.view(-1, 1, 1), out.x, x)

    def pick(new: Tensor, old: Tensor) -> Tensor:
        return torch.where(take, new, old)

    return LMOut(xr, pick(out.valid, base.valid), pick(out.q, base.q), pick(out.wfe, base.wfe), out.cost, out.cost0)


__all__ = ["LMOut", "free_mask", "lm", "polish_lm", "refine_lm", "residuals"]
