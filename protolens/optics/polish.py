"""Batched polish optimizer in encoded space.

``x`` is the corpus encoding (B, N, 4) = (c_hat, t_hat, nd_hat, ginv_hat); ``y`` is (B, 2) = (F/#, HFOV in degrees).
Adam runs on ``x`` masked to the real slots (c, t) and the glass dims of GLASS slots; the objective is the
config-weighted `evaluate` total with power normalization. The best valid state per lens is kept.
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from protolens.core.config import Config
from protolens.core.encoding import Stats, decode, encode, vd_from_ginv
from protolens.core.types import GLASS, PAD
from protolens.materials.dispersion import index_stack
from protolens.materials.glassmap import GlassMap
from protolens.optics.losses import LossOut, evaluate
from protolens.optics.paraxial import normalize_power, power
from protolens.optics.wavefront import efl_dl_mm, evaluate_wfe

Tensor = torch.Tensor
TOL_CLEAR = 1e-8
TOL_GLASS = 1e-8
TOL_POWER = 1e-12


@dataclass
class PolishOut:
    """Polish results. x (B, N, 4) encoded; valid (B,) bool; q (B,) worst-field score in Airy radii at ``efl_mm``."""

    x: Tensor
    valid: Tensor
    q: Tensor
    n_fail: Tensor
    total: Tensor
    wfe: Tensor | None = None  # (B,) worst-field polychromatic RMS wavefront error, waves at cfg.losses.efl_ref_mm
    strehl: Tensor | None = None  # (B,) worst-field polychromatic Strehl
    efl_dl_mm: Tensor | None = None  # (B,) largest EFL at which the design is diffraction-limited, mm


_CTX: tuple[Config, Stats, GlassMap] | None = None
_OBSERVER: Callable[[str, int, Tensor], None] | None = None


@contextlib.contextmanager
def observe(callback: Callable[[str, int, Tensor], None]):
    """Call ``callback(stage, iteration, x)`` after every optimizer iteration inside the block.

    ``stage`` is ``"flow"`` (ODE step, one-step data estimate), ``"polish"`` (Adam), ``"lm"`` (Levenberg-Marquardt),
    ``"snap"`` (glasses just snapped to the catalog) or ``"polish_best"`` / ``"lm_best"`` (the best state an
    optimizer run returns); ``x`` is the current encoded batch (B, N, 4),
    not necessarily valid or canonical. Used for animations; has no effect on the optimization.
    """
    global _OBSERVER
    previous, _OBSERVER = _OBSERVER, callback
    try:
        yield
    finally:
        _OBSERVER = previous


def notify(stage: str, iteration: int, x: Tensor) -> None:
    """Report an optimizer state to the active `observe` callback, if any."""
    if _OBSERVER is not None:
        _OBSERVER(stage, iteration, x.detach())


DEV_CTX: Callable[[], tuple[Config, Stats, GlassMap]] | None = None  # set by the training package


def set_ctx(cfg: Config, st: Stats, gm: GlassMap) -> None:
    """Install the process-wide (config, encoding stats, glass map), e.g. from an inference bundle."""
    global _CTX
    _CTX = (cfg, st, gm)


def _ctx() -> tuple[Config, Stats, GlassMap]:
    """Installed context; else the one built by `DEV_CTX` (training checkout); else an error."""
    global _CTX
    if _CTX is None:
        if DEV_CTX is None:
            raise RuntimeError("no polish context installed: call Bundle.install() (see protolens.hub.load_bundle)")
        _CTX = DEV_CTX()
    return _CTX


def get_ctx(cfg: Config | None = None) -> tuple[Config, Stats, GlassMap]:
    """(cfg, Stats, GlassMap) of the installed context (see `set_ctx`); ``cfg`` overrides the config."""
    c0, st, gm = _ctx()
    return (cfg or c0), st, gm


def margin_cfg(cfg: Config, k: float, w_clear: float | None = None) -> Config:
    """Copy of ``cfg`` whose clearance loss uses minima scaled by ``k`` (validity still uses the unscaled minima).

    ``w_clear`` replaces the clearance loss weight (squared EFL-unit violations are tiny next to the log spot).
    """
    c2 = copy.deepcopy(cfg)
    if w_clear is not None:
        c2.losses.weights = {**cfg.losses.weights, "clear": w_clear}
    c2.losses.clear_scale = k
    return c2


def param_mask(tok: Tensor, free_glass: bool = True) -> Tensor:
    """(B, N, 4) bool: dims that carry information (c, t of real slots; nd, 1/Vd of GLASS slots)."""
    real, gl = (tok != PAD).unsqueeze(-1), (tok == GLASS).unsqueeze(-1)
    dev = tok.device
    ct, gd = torch.tensor([True, True, False, False], device=dev), torch.tensor([False, False, True, True], device=dev)
    return (real & ct) | (gl & gd) if free_glass else (real & ct)


def loss_mask(tok: Tensor) -> Tensor:
    """(B, N, 4) float mask: real slots, glass dims of GLASS slots; not the last real slot's t (BFD re-solved)."""
    m = param_mask(tok)
    m[torch.arange(len(tok), device=tok.device), last_real(tok), 1] = False
    return m.float()


def jitter(tok: Tensor, x: Tensor, sigma: float, gen: torch.Generator | None = None) -> Tensor:
    """x + N(0, sigma^2) on the informative dims only."""
    n = (
        torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=gen)
        if gen is None
        else torch.randn(x.shape, dtype=x.dtype, generator=gen, device=gen.device).to(x.device)
    )
    return x + sigma * n * param_mask(tok).to(x.dtype)


def last_real(tok: Tensor) -> Tensor:
    """(B,) index of the last non-PAD slot."""
    return ((tok != PAD).int().cumsum(1)).argmax(1)


def evaluate_x(
    x: Tensor,
    tok: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config,
    st: Stats,
    gmap: GlassMap | None,
    efl_mm: float,
    normalize: bool = True,
) -> LossOut:
    """`evaluate` on encoded ``x`` (B, N, 4); ``y`` (B, 2) = (F/#, HFOV deg); EFL target ``efl_mm``."""
    c, t, nd, ginv = decode(st, tok, x)
    em = torch.full((x.shape[0],), float(efl_mm), device=x.device, dtype=x.dtype)
    return evaluate(c, t, tok, nd, ginv, y[:, 0], y[:, 1], stop, cfg, gmap, em, normalize=normalize)


def valid_mask(o: LossOut) -> Tensor:
    """Valid = no failed ray, no clearance / power / glass violation."""
    T = o.terms
    return (
        (o.metrics["n_fail_rays"] == 0)
        & (o.metrics["clear_raw"] <= TOL_CLEAR)
        & (T["power"] <= TOL_POWER)
        & (T["glass"] <= TOL_GLASS)
    )


class Adam:
    """`torch.optim.Adam` with default betas for one tensor, updated in place.

    Importing ``torch.optim`` optimizers pulls in the TorchDynamo stack, seconds of the first call in a process.
    """

    def __init__(self, x: Tensor, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        self.x, self.betas, self.eps, self.k = x, betas, eps, 0
        self.m, self.v = torch.zeros_like(x), torch.zeros_like(x)

    @torch.no_grad()
    def step(self, g: Tensor, lr: float) -> None:
        """One update with gradient ``g`` and learning rate ``lr``."""
        (b1, b2), self.k = self.betas, self.k + 1
        self.m.lerp_(g, 1 - b1)
        self.v.mul_(b2).addcmul_(g, g, value=1 - b2)
        den = (self.v.sqrt() / math.sqrt(1 - b2**self.k)).add_(self.eps)
        self.x.addcdiv_(self.m, den, value=-lr / (1 - b1**self.k))


def _polish_chunk(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config,
    st: Stats,
    gmap: GlassMap,
    steps: int,
    free_glass: bool,
    lr: float,
    efl_mm: float,
    w_worst: float,
) -> PolishOut:
    mask = param_mask(tok, free_glass).to(x.dtype)
    x = x.detach().clone().requires_grad_(True)
    opt = Adam(x)
    B = x.shape[0]
    inf = torch.full((B,), float("inf"), device=x.device)
    best_x, best_t, best_q = x.detach().clone(), inf.clone(), inf.clone()
    best_valid = torch.zeros(B, dtype=torch.bool, device=x.device)
    best_nf = torch.zeros(B, device=x.device)
    for s in range(steps + 1):  # the last evaluation only records
        o = evaluate_x(x, tok, y, stop, cfg, st, gmap, efl_mm)
        tot = torch.nan_to_num(o.total.detach(), nan=float("inf"))
        q = torch.nan_to_num(o.metrics["rms_airy_worst"].detach(), nan=float("inf"))
        v = valid_mask(o).detach() & torch.isfinite(tot)
        # best valid by q; a lens that never was valid keeps its lowest-total state
        better = torch.where(v, ~best_valid | (q < best_q), ~best_valid & (tot < best_t)) & torch.isfinite(tot)
        best_x[better] = x.detach()[better]
        best_t = torch.where(better, tot, best_t)
        best_q = torch.where(better, q, best_q)
        best_nf = torch.where(better, o.metrics["n_fail_rays"].detach().float(), best_nf)
        best_valid = best_valid | (better & v)
        if s == steps:
            break
        obj = o.total + w_worst * torch.log(o.metrics["rms_airy_worst"] + 1e-3)
        (g,) = torch.autograd.grad(torch.nan_to_num(obj, nan=0.0, posinf=0.0, neginf=0.0).sum(), x)
        opt.step(
            torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0) * mask,
            lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * s / steps))),
        )
        with torch.no_grad():
            x.nan_to_num_(0.0)
        notify("polish", s, x)
    notify("polish_best", steps, best_x)
    return PolishOut(best_x, best_valid, best_q, best_nf, best_t)


def _chunked(
    fn: Callable[[Tensor, Tensor, Tensor], PolishOut], tok: Tensor, x: Tensor, y: Tensor, chunk: int
) -> PolishOut:
    outs, i = [], 0
    while i < len(tok):
        sl = slice(i, i + chunk)
        try:
            outs.append(fn(tok[sl], x[sl], y[sl]))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk <= 4:
                raise
            chunk //= 2
            print(f"OOM: polish chunk -> {chunk}", flush=True)
            continue
        i += outs[-1].x.shape[0]
    return PolishOut(*(torch.cat([getattr(o, k) for o in outs]) for k in ("x", "valid", "q", "n_fail", "total")))


def polish(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config | None = None,
    steps: int = 200,
    free_glass: bool = True,
    lr: float = 1e-2,
    efl_mm: float = 100.0,
    chunk: int = 128,
    margin: float = 1.05,
    st: Stats | None = None,
    gmap: GlassMap | None = None,
    w_clear: float | None = 1000.0,
    w_worst: float = 0.0,
) -> PolishOut:
    """Batched Adam polish in encoded space.

    Args:
        tok: (B, N) token ids.
        x: (B, N, 4) encoded start (any EFL; normalized in power space inside the loss).
        y: (B, 2) (F/#, HFOV deg).
        stop: stop slot index.
        steps: Adam steps; ``lr`` peak learning rate (cosine to 1 %); ``free_glass``: whether nd / 1/Vd move.
        efl_mm: physical EFL for the Airy-radius score.
        chunk: lenses per forward/backward (halved on OOM).
        w_clear, w_worst: clearance loss weight; weight of log(worst-field score), the reported quality q.
        margin: clearance minima scaled by this inside the loop, so valid-with-margin => valid.
        st, gmap: encoding stats / glass map (defaults from the processed corpus).

    Returns:
        `PolishOut`: best valid state per lens (lowest q), else the lowest-total state. ``x`` is the raw polished
        encoding (not canonical: call `finalize`).
    """
    cfg0, st0, gm0 = get_ctx(cfg)
    st, gmap, cfg = st or st0, gmap or gm0, margin_cfg(cfg0, margin, w_clear)
    return _chunked(
        lambda tk, xx, yy: _polish_chunk(tk, xx, yy, stop, cfg, st, gmap, steps, free_glass, lr, efl_mm, w_worst),
        tok,
        x,
        y,
        chunk,
    )


@torch.no_grad()
def set_bfd(tok: Tensor, x: Tensor, stop: int, cfg: Config, st: Stats) -> Tensor:
    """Power-normalize to EFL = 1 and put the last gap at the paraxial focus (generator output has no usable BFD)."""
    c, t, nd, ginv = decode(st, tok, x)
    n_d = index_stack(tok, nd, ginv, [cfg.wavelengths_um["d"]])[:, 0]
    c, t, _ = normalize_power(c, t, power(c, t, n_d, tok == PAD)[0], cfg.losses.phi_min)
    _, bfd = power(c, t, n_d, tok == PAD)
    li, ar = last_real(tok), torch.arange(len(tok), device=tok.device)
    t = t.clone()
    t[ar, li] = bfd.clamp_min(cfg.losses.min_air)
    return encode(st, tok, c, t, nd, vd_from_ginv(ginv))


@torch.no_grad()
def canonicalize(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config,
    st: Stats,
    gmap: GlassMap,
    efl_mm: float = 100.0,
    chunk: int = 256,
) -> Tensor:
    """EFL = 1 (power normalization) and the last gap at the closed-form best focus; returns encoded x (B, N, 4)."""
    out = []
    for i in range(0, len(tok), chunk):
        tk, xx, yy = tok[i : i + chunk], x[i : i + chunk], y[i : i + chunk]
        c, t, nd, ginv = decode(st, tk, xx)
        o = evaluate_x(xx, tk, yy, stop, cfg, st, None, efl_mm, normalize=True)
        n_d = index_stack(tk, nd, ginv, [cfg.wavelengths_um["d"]])[:, 0]
        c, t, _ = normalize_power(c, t, power(c, t, n_d, tk == PAD)[0], cfg.losses.phi_min)
        li, ar = last_real(tk), torch.arange(len(tk), device=tk.device)
        t = t.clone()
        t[ar, li] = (t[ar, li] + o.metrics["focus_shift"]).clamp_min(0.0)
        out.append(encode(st, tk, c, t, nd, vd_from_ginv(ginv)))
    return torch.cat(out)


@torch.no_grad()
def check(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config | None = None,
    efl_mm: float = 100.0,
    chunk: int = 256,
    st: Stats | None = None,
    gmap: GlassMap | None = None,
) -> PolishOut:
    """Validity and q of ``x`` under the unscaled config (no margin, no polish)."""
    cfg0, st0, gm0 = get_ctx(cfg)
    st, gmap = st or st0, gmap or gm0
    vs, qs, nf, tt = [], [], [], []
    for i in range(0, len(tok), chunk):
        o = evaluate_x(x[i : i + chunk], tok[i : i + chunk], y[i : i + chunk], stop, cfg0, st, gmap, efl_mm)
        vs.append(valid_mask(o))
        qs.append(o.metrics["rms_airy_worst"])
        nf.append(o.metrics["n_fail_rays"].float())
        tt.append(o.total)
    wf, sr = [], []
    for i in range(0, len(tok), chunk):
        sl = slice(i, i + chunk)
        c, t, nd, ginv = decode(st, tok[sl], x[sl])
        w = evaluate_wfe(c, t, tok[sl], nd, ginv, y[sl, 0], y[sl, 1], stop, cfg0)
        wf.append(w.wfe.amax(-1).to(x.dtype))
        sr.append(w.strehl.amin(-1).to(x.dtype))
    wfe = torch.nan_to_num(torch.cat(wf), nan=float("inf"))
    return PolishOut(
        x,
        torch.cat(vs),
        torch.cat(qs),
        torch.cat(nf),
        torch.cat(tt),
        wfe,
        torch.cat(sr),
        efl_dl_mm(wfe, cfg0.losses.efl_ref_mm),
    )


def snap_glass(tok: Tensor, x: Tensor, st: Stats, gmap: GlassMap) -> tuple[Tensor, np.ndarray, np.ndarray]:
    """Snap glass slots to the nearest catalog glass. Returns (x, names (B, N) object, catalogs (B, N) object)."""
    gl = tok == GLASS
    x = x.clone()
    if not bool(gl.any()):
        z = np.full(tok.shape, "", dtype=object)
        return x, z, z.copy()
    _, _, nd, ginv = decode(st, tok, x)
    name, cat, nds, vds = gmap.snap(nd[gl].double().cpu().numpy(), vd_from_ginv(ginv[gl].double()).cpu().numpy())
    xg = x[gl]
    xg[:, 2] = (torch.tensor(nds, dtype=x.dtype, device=x.device) - st.g_mu[0]) / st.g_sd[0]
    xg[:, 3] = (torch.tensor(1.0 / vds, dtype=x.dtype, device=x.device) - st.g_mu[1]) / st.g_sd[1]
    x[gl] = xg
    notify("snap", 0, x)
    names = np.full(tok.shape, "", dtype=object)
    cats = np.full(tok.shape, "", dtype=object)
    g = gl.cpu().numpy()
    names[g], cats[g] = name, cat
    return x, names, cats


def finalize(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    stop: int,
    cfg: Config | None = None,
    steps: int = 60,
    lr: float = 5e-3,
    efl_mm: float = 100.0,
    chunk: int = 128,
    margin: float = 1.05,
    st: Stats | None = None,
    gmap: GlassMap | None = None,
) -> PolishOut:
    """Snap glasses, polish c and t only, canonicalize (EFL = 1, best-focus image distance), re-check validity."""
    cfg0, st0, gm0 = get_ctx(cfg)
    st, gmap = st or st0, gmap or gm0
    xs, _, _ = snap_glass(tok, x, st, gmap)
    p = polish(tok, xs, y, stop, cfg0, steps, False, lr, efl_mm, chunk, margin, st, gmap)
    xc = canonicalize(tok, p.x, y, stop, cfg0, st, gmap, efl_mm)
    return check(tok, xc, y, stop, cfg0, efl_mm, st=st, gmap=gmap)


def physics_total(x: Tensor, tok: Tensor, y: Tensor, stop: int, cfg, st, gmap, efl_mm: float = 100.0) -> Tensor:
    """Differentiable `evaluate` total of generator output x (B, N, 4): power-normalized, image distance at the
    paraxial focus (the generator has no usable BFD)."""
    x = torch.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0).clamp(-8.0, 8.0)
    c, t, nd, ginv = decode(st, tok, x)
    n_d = index_stack(tok, nd, ginv, [cfg.wavelengths_um["d"]])[:, 0]
    pad = tok == 0
    c, t, l_pow = normalize_power(c, t, power(c, t, n_d, pad)[0], cfg.losses.phi_min)
    _, bfd = power(c, t, n_d, pad)
    li = last_real(tok)
    ar = torch.arange(len(tok), device=tok.device)
    t = t.clone()
    t[ar, li] = bfd.clamp_min(cfg.losses.min_air)
    em = torch.full((len(tok),), efl_mm, device=x.device, dtype=x.dtype)
    o = evaluate(c, t, tok, nd, ginv, y[:, 0], y[:, 1], stop, cfg, gmap, em, normalize=False)
    return torch.nan_to_num(o.total + cfg.losses.weights.get("power", 1.0) * l_pow, nan=50.0, posinf=50.0).clamp_max(
        50.0
    )
