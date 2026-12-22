"""Inference: ranked, polished, valid lens designs for one operating point (F/#, HFOV), from a bundle.

`run` is the engine behind the public `protolens.design` (see `protolens.api`). Pipeline per round: AR topology prior ->
quality-conditioned flow ODE with physics guidance -> Adam polish -> glass snap with c, t
refinement (`finalize`) -> constraint rescue (``min_bfd``, ``max_ttl``) -> near-duplicate guard; then over all
rounds: ranking (`rank_score`: spot score plus a soft TTL term when ``max_ttl`` is not given) -> farthest-point
selection -> Levenberg-Marquardt on the best `lm_top` of the selected set, once per query (``standard``: 2).
Matches `pipeline.evaluate.run_method` (polish every sample, LM on the best valid candidates of the query).
Rounds repeat with new seeds until ``n`` designs pass or the
round budget is spent. Needs a bundle (`protolens.hub`), not the training corpus.

Runs on the CPU by default, single-threaded inside the call (`threads`): eager GPU is launch-bound and no faster than
one CPU thread, and more CPU threads are slower. The ray tracer and the paraxial layer are compiled CPU kernels
(`protolens.optics.native`). ``device="cuda"`` samples on the GPU; ``PROTOLENS_COMPILE=1`` keeps
polish / finalize / LM there too (compiled tracer path).

`infer` / `generate` / `Design` are the older entry points (scripts, CLI, viz).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from protolens.core.encoding import decode, vd_from_ginv
from protolens.core.select import fps
from protolens.core.types import GLASS, PAD
from protolens.hub import DEFAULT_SAMPLING, Bundle, default_bundle, load_bundle
from protolens.io.export import save_json, to_optic
from protolens.optics.lm import refine_lm
from protolens.optics.polish import (
    Adam,
    canonicalize,
    check,
    evaluate_x,
    finalize,
    get_ctx,
    last_real,
    param_mask,
    polish,
    set_ctx,
    valid_mask,
)

log = logging.getLogger("protolens")
Tensor = torch.Tensor

# effort tiers (measured latency, docs/benchmarks.md): sampling overrides on top of the bundle's
# sampling.json (8 ODE steps, guidance 0.5, AR temp 0.8) and polish budget. Both tiers keep guidance: guidance 0
# lowers validity and doubles polish time. Both polish every sample, as evaluate does. LM per query on the final
# ranked set: `lm_top` (override: Request.lm_top or PROTOLENS_LM_TOP).
TIERS: dict[str, dict] = {
    "fast": {"sampling": {}, "polish_steps": 50, "finalize_steps": 20, "lm_top": 0, "rescue_steps": 20,
             "polish_invalid_only": False},
    "standard": {"sampling": {}, "polish_steps": 200, "finalize_steps": 60, "lm_top": 2, "rescue_steps": 80,
                 "polish_invalid_only": False},
}  # fmt: skip
CHUNK = 8  # topologies per pipeline pass (2 flow samples each: 16 candidates per pass)
THREADS = 1  # torch intra-op threads inside a call (restored after)
ROUNDS = 3  # sampling rounds before giving up on filling n
TOL = 1e-3  # relative tolerance on min_bfd / max_ttl after the rescue
# soft TTL ranking term (ranking only, not the polish loss; off when max_ttl is given): weight in log(q) units.
TTL_RANK_WEIGHT = 0.1


def ttl_ref(hfov: float) -> float:
    """Reference TTL / EFL below which a design is not penalized in ranking: 1.5 up to 20 deg HFOV, rising linearly
    to 5.0 at 70 deg and above (retrofocus and fisheye designs are legitimately long)."""
    return 1.5 + 3.5 * min(max((hfov - 20.0) / 50.0, 0.0), 1.0)


def rank_score(q: Tensor, ttl: Tensor, hfov: float, weight: float = TTL_RANK_WEIGHT) -> Tensor:
    """Ranking score (lower is better): ``log q + weight * ((ttl / ttl_ref(hfov) - 1)_+)^2``.

    ``q`` (B,) worst-field spot score; ``ttl`` (B,) total track in EFL units. The TTL term is 0 up to the reference
    and grows smoothly (C1) above it."""
    over = torch.relu(ttl.to(q.dtype) / ttl_ref(hfov) - 1.0)
    return torch.log(q.clamp_min(1e-12)) + weight * over**2


def select(x: Tensor, score: Tensor, n: int) -> Tensor:
    """Indices of ``n`` designs: farthest-point selection from the best ``score``, then sorted by ``score``."""
    sel = fps(x.flatten(1), score, n)
    return sel[torch.argsort(score[sel])]


def polish_device(device: str) -> str:
    """Device of polish / finalize / LM: the CPU (eager), unless ``PROTOLENS_COMPILE=1`` keeps them on ``device``
    (compiled tracer path). Sampling (flow ODE, AR prior) always runs on ``device``."""
    return str(device) if os.environ.get("PROTOLENS_COMPILE") == "1" else "cpu"


def lm_top(req_lm: int | None, tier: dict) -> int:
    """LM-refined designs per pass: ``req_lm`` if given, else ``PROTOLENS_LM_TOP``, else the tier's (0)."""
    if req_lm is not None:
        return int(req_lm)
    env = os.environ.get("PROTOLENS_LM_TOP")
    return int(env) if env else int(tier["lm_top"])


@contextlib.contextmanager
def threads(n: int | None = None):
    """Set torch intra-op threads to ``n`` (default `THREADS`, read at call time) for the block; restore the caller's
    count after."""
    old = torch.get_num_threads()
    torch.set_num_threads(THREADS if n is None else n)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@dataclass
class Request:
    """A design request in protolens units. Lengths in mm; ``n_elements`` an inclusive (lo, hi) range or None."""

    fno: float
    hfov: float
    efl: float
    n: int = 8
    n_elements: tuple[int, int] | None = None
    max_ttl: float | None = None
    min_bfd: float | None = None
    effort: str = "fast"
    seed: int = 0
    device: str = "cpu"
    ttl_weight: float | None = None  # soft TTL ranking weight; None = TTL_RANK_WEIGHT (ignored when max_ttl is set)
    lm_top: int | None = None  # LM-refine the best k per pass (opt-in); None = PROTOLENS_LM_TOP or the tier's (0)


@dataclass
class Result:
    """Selected designs, best first by `rank_score`. ``tok`` (k, N), ``x`` (k, N, 4) canonical (EFL = 1, snapped
    glasses); ``q`` (k,) worst-field spot in Airy radii at the requested EFL; ``wfe`` (k,) worst-field RMS wavefront
    error, waves at the requested EFL; ``strehl`` (k,) Marechal estimate from ``wfe``; ``ttl``, ``bfd`` (k,) in EFL
    units.

    ``stats``: counts per round and filter (sampled, valid, constraint fails, near-duplicate hits).
    """

    tok: Tensor
    x: Tensor
    q: Tensor
    wfe: Tensor
    strehl: Tensor
    ttl: Tensor
    bfd: Tensor
    stop: int
    stats: dict = field(default_factory=dict)


_MODELS: dict = {}


def _models(b: Bundle, dev: str):
    """Flow and AR networks of bundle ``b`` on ``dev`` (cached per process)."""
    key = (str(b.path), dev)
    if key not in _MODELS:
        _MODELS.clear()
        _MODELS[key] = (b.load_model(dev), b.ar_model(dev))
    return _MODELS[key]


def _bundle(bundle: Bundle | str | Path | None, install: bool = True) -> Bundle:
    b = default_bundle() if bundle is None else bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
    if install:
        b.install()
    return b


@contextlib.contextmanager
def installed(b: Bundle, catalogs: list[str] | None = None):
    """Install bundle ``b`` as the polish context for the block, with glass snapping (and the glass penalty)
    restricted to ``catalogs`` when given; yields the glass map in use. Restores the previous context."""
    from protolens.optics import polish as _p

    prev = _p._CTX
    gm = b.glassmap if catalogs is None else b.glassmap.restrict(catalogs)
    set_ctx(b.cfg, b.stats, gm)
    try:
        yield gm
    finally:
        _p._CTX = prev


def propose(
    b: Bundle,
    y: tuple[float, float],
    k: int,
    dev: str,
    gen: torch.Generator,
    sp: dict,
    n_elements: tuple[int, int] | None = None,
    ttl: float | None = None,
) -> tuple[Tensor, Tensor]:
    """``k`` topologies from the AR prior, two flow samples each -> (tok (2k', N), x (2k', N, 4)) canonical, on ``dev``.

    Rejected AR strings are dropped (k' <= k). ``n_elements`` cycles the element-count condition over the range;
    ``ttl`` (EFL units) is the total-track condition. ``sp``: sampling settings (guide, w_q, steps, ar_temp).
    """
    from protolens.pipeline.sample import finish, sample_x

    model, ar = _models(b, dev)
    if ar is None:
        raise ValueError("this bundle has no AR topology prior; protolens.design needs one")
    cfg = b.cfg
    y2 = torch.tensor([[y[0], y[1]]], dtype=torch.float32)
    yq = b.quality_target(y2).to(dev).expand(k)
    if n_elements is None:
        nel = torch.full((k,), float("nan"), device=dev)
    else:
        lo, hi = n_elements
        nel = torch.tensor([lo + i % (hi - lo + 1) for i in range(k)], dtype=torch.float32, device=dev)
    track = torch.full((k,), float("nan") if ttl is None else float(ttl), device=dev)
    y5 = torch.stack([torch.full((k,), y[0], device=dev), torch.full((k,), y[1], device=dev), nel, yq, track], -1)
    tok, ok = ar.sample(y5, b.stop, sp.get("ar_temp", 1.0), gen)
    tok, y5 = tok[ok], y5[ok]
    if len(tok) == 0:
        return tok, torch.zeros(0, tok.shape[1], 4, device=dev)
    tk, yy = tok.repeat_interleave(2, 0), y5.repeat_interleave(2, 0)
    x = sample_x(model, tk, yy, sp["steps"], sp["w_q"], gen, guide=sp["guide"], stop=b.stop, chunk=256)
    return tk, finish(tk, x, yy[:, :2], b.stop, cfg)


def track(tok: Tensor, x: Tensor, st) -> tuple[Tensor, Tensor]:
    """(ttl, bfd) (B,) of canonical lenses (EFL = 1): first surface to image, last surface to image."""
    _, t, _, _ = decode(st, tok, x)
    t = torch.where(tok != PAD, t, torch.zeros_like(t))
    li = last_real(tok)
    return t.sum(1), t[torch.arange(len(tok)), li]


def rescue(
    tok: Tensor,
    x: Tensor,
    y: Tensor,
    b: Bundle,
    efl_mm: float,
    steps: int,
    min_bfd: float | None,
    max_ttl: float | None,
    w: float = 100.0,
) -> Tensor:
    """Adam on c, t (glasses fixed) with hinge penalties ``w (min_bfd - bfd)_+^2 + w (ttl - max_ttl)_+^2`` (EFL units)
    added to the polish objective; keeps per lens the best state that is valid and satisfies both, else the input.
    Returns canonical x (B, N, 4)."""
    import torch.nn.functional as F_

    from protolens.materials.dispersion import index_stack
    from protolens.optics.paraxial import power

    cfg, st, gm = get_ctx()
    mask = param_mask(tok, free_glass=False).to(x.dtype)
    xv = x.clone().requires_grad_(True)
    opt = Adam(xv)
    best = x.clone()
    best_q = torch.full((len(tok),), float("inf"), dtype=x.dtype, device=x.device)
    ar, li, pad = torch.arange(len(tok), device=tok.device), last_real(tok), tok == PAD
    for s in range(steps + 1):
        o = evaluate_x(xv, tok, y, b.stop, cfg, st, gm, efl_mm)
        c, t, nd, ginv = decode(st, tok, xv)
        n_d = index_stack(tok, nd, ginv, [cfg.wavelengths_um["d"]])[:, 0]
        phi = power(c, t, n_d, pad)[0]
        tn = t * phi.unsqueeze(-1)  # EFL = 1 units
        fs = o.metrics["focus_shift"]
        bfd = tn[ar, li] + fs
        ttl = torch.where(pad, torch.zeros_like(tn), tn).sum(1) + fs
        pen = torch.zeros_like(bfd)
        ok = torch.ones_like(bfd, dtype=torch.bool)
        if min_bfd is not None:
            pen = pen + F_.relu(min_bfd - bfd) ** 2
            ok &= bfd >= min_bfd
        if max_ttl is not None:
            pen = pen + F_.relu(ttl - max_ttl) ** 2
            ok &= ttl <= max_ttl
        with torch.no_grad():
            q = torch.nan_to_num(o.metrics["rms_airy_worst"], nan=float("inf"))
            take = valid_mask(o) & ok & (q < best_q)
            best[take], best_q[take] = xv.detach()[take], q[take]
        if s == steps:
            break
        (g,) = torch.autograd.grad(torch.nan_to_num(o.total + w * pen, nan=0.0, posinf=0.0).sum(), xv)
        opt.step(torch.nan_to_num(g) * mask, 5e-3)
    return canonicalize(tok, best, y, b.stop, cfg, st, gm, efl_mm)


def _limits(req: Request) -> tuple[float | None, float | None]:
    """(ttl_e, bfd_e): ``max_ttl`` and ``min_bfd`` in EFL units (None when not given)."""
    return (
        None if req.max_ttl is None else req.max_ttl / req.efl,
        None if req.min_bfd is None else req.min_bfd / req.efl,
    )


def _sat(ttl: Tensor, bfd: Tensor, ttl_e: float | None, bfd_e: float | None) -> Tensor:
    """(B,) bool: ``ttl`` <= ttl_e and ``bfd`` >= bfd_e within `TOL` (EFL units)."""
    s = torch.ones(ttl.shape, dtype=torch.bool, device=ttl.device)
    if bfd_e is not None:
        s &= bfd >= bfd_e * (1 - TOL)
    if ttl_e is not None:
        s &= ttl <= ttl_e * (1 + TOL)
    return s


def _round(req: Request, b: Bundle, sp: dict, tier: dict, k: int, gen: torch.Generator, gm, guard) -> dict:
    """One pass over ``k`` topologies; returns surviving rows (tok, x, q) and filter counts."""
    cfg, st = b.cfg, b.stats
    ttl_e, bfd_e = _limits(req)
    tok, x = propose(
        b, (req.fno, req.hfov), k, req.device, gen, sp, req.n_elements, None if ttl_e is None else 0.95 * ttl_e
    )
    tok, x = tok.to(polish_device(req.device)), x.to(polish_device(req.device))  # one move after sampling
    cnt = {"sampled": len(tok)}
    if len(tok) == 0:
        return {"tok": tok.cpu(), "x": x.cpu(), "q": torch.zeros(0), "wfe": torch.zeros(0), "cnt": cnt}
    y = torch.tensor([[req.fno, req.hfov]], dtype=x.dtype, device=x.device).expand(len(tok), 2)
    todo = torch.ones(len(tok), dtype=torch.bool, device=x.device)
    if tier["polish_invalid_only"]:  # Adam rescue: polish only the samples that are not valid as drawn
        with torch.no_grad():
            todo = ~valid_mask(evaluate_x(x, tok, y, b.stop, cfg, st, gm, req.efl))
    cnt["valid_raw"] = int((~todo).sum())
    if todo.any():
        idx = torch.nonzero(todo).flatten()
        x = x.clone()
        x[idx] = polish(tok[idx], x[idx], y[idx], b.stop, cfg, steps=tier["polish_steps"], efl_mm=req.efl, gmap=gm).x
    f = finalize(tok, x, y, b.stop, cfg, steps=tier["finalize_steps"], efl_mm=req.efl, gmap=gm)
    xs, ok, q, wfe = f.x, f.valid.clone(), f.q.clone(), f.wfe.clone()
    cnt["valid"] = int(ok.sum())
    ttl, bfd = track(tok, xs, st)

    def sat(ttl: Tensor, bfd: Tensor) -> Tensor:
        return _sat(ttl, bfd, ttl_e, bfd_e)

    bad = ok & ~sat(ttl, bfd)
    if bad.any() and tier["rescue_steps"]:
        idx = torch.nonzero(bad).flatten()
        xr = rescue(tok[idx], xs[idx], y[idx], b, req.efl, tier["rescue_steps"], bfd_e, ttl_e)
        c = check(tok[idx], xr, y[idx], b.stop, cfg, req.efl, gmap=gm)
        xs[idx], q[idx], ok[idx], wfe[idx] = xr, c.q, c.valid, c.wfe
    ttl, bfd = track(tok, xs, st)
    s = sat(ttl, bfd)
    cnt["fail_bfd"] = int((ok & ~(bfd >= bfd_e * (1 - TOL))).sum()) if bfd_e is not None else 0
    cnt["fail_ttl"] = int((ok & ~(ttl <= ttl_e * (1 + TOL))).sum()) if ttl_e is not None else 0
    ok &= s
    if req.n_elements is not None:
        ne = (tok == GLASS).sum(1)
        inr = (ne >= req.n_elements[0]) & (ne <= req.n_elements[1])
        cnt["fail_n_elements"] = int((ok & ~inr).sum())
        ok &= inr
    if guard is not None and ok.any():
        idx = torch.nonzero(ok).flatten()
        hit = guard.contains(tok[idx], xs[idx]).cpu().bool()
        cnt["near_duplicate"] = int(hit.sum())
        ok[idx[hit]] = False
    cnt["kept"] = int(ok.sum())
    return {"tok": tok[ok].cpu(), "x": xs[ok].cpu(), "q": q[ok].cpu(), "wfe": wfe[ok].cpu(), "cnt": cnt}


def run(req: Request, b: Bundle) -> Result:
    """Designs for ``req`` (see the module docstring). Call inside `installed` (bundle context, glass catalogs).

    Returns up to ``req.n`` designs (fewer if not enough pass after `ROUNDS` rounds; possibly none).
    """
    tier = TIERS[req.effort]
    sp = {**DEFAULT_SAMPLING, **b.sampling, **tier["sampling"]}
    gm = get_ctx()[2]
    guard = b.neardup() if hasattr(b, "neardup") else None
    if guard is None:
        log.info("protolens: bundle has no near-duplicate filter; guard off")
    want = max(2 * req.n, 16)  # candidates per round; selection keeps the most diverse n
    tok, x, q, w, stats = [], [], [], [], {"rounds": []}
    for r in range(ROUNDS):
        gen = torch.Generator(device=req.device).manual_seed(req.seed * 1000 + r)
        for i in range(0, want, 2 * CHUNK):
            k = min(CHUNK, (want - i) // 2)
            out = _round(req, b, sp, tier, k, gen, gm, guard)
            tok.append(out["tok"])
            x.append(out["x"])
            q.append(out["q"])
            w.append(out["wfe"].to(out["q"].dtype))
            stats["rounds"].append(out["cnt"])
        if sum(len(t) for t in tok) >= req.n:
            break
    tok_a, x_a, q_a, w_a = torch.cat(tok), torch.cat(x), torch.cat(q), torch.cat(w)
    N = b.model_cfg["n_slots"]
    if len(tok_a) == 0:
        z = torch.zeros(0)
        return Result(torch.zeros(0, N, dtype=torch.long), torch.zeros(0, N, 4), z, z, z, z, z, b.stop, stats)
    w_ttl = 0.0 if req.max_ttl is not None else TTL_RANK_WEIGHT if req.ttl_weight is None else req.ttl_weight
    sel = select(x_a, rank_score(q_a, track(tok_a, x_a, b.stats)[0], req.hfov, w_ttl), req.n)
    tk, xs, qs, ws = tok_a[sel], x_a[sel].clone(), q_a[sel].clone(), w_a[sel].clone()
    k_lm = min(lm_top(req.lm_top, tier), len(tk))
    if k_lm:  # once per query, on the best of the ranked set (as evaluate's --lm-top)
        stats["lm"] = _lm_best(req, b, tk[:k_lm], xs, qs, ws, guard)
        order = torch.argsort(rank_score(qs, track(tk, xs, b.stats)[0], req.hfov, w_ttl))
        tk, xs, qs, ws = tk[order], xs[order], qs[order], ws[order]
    wfe = ws * (req.efl / b.cfg.losses.efl_ref_mm)  # waves scale with EFL
    strehl = torch.exp(-((2 * math.pi * wfe) ** 2))
    ttl, bfd = track(tk, xs, b.stats)
    return Result(tk, xs, qs, wfe, strehl, ttl, bfd, b.stop, stats)


def _lm_best(req: Request, b: Bundle, tok: Tensor, xs: Tensor, qs: Tensor, ws: Tensor, guard) -> dict:
    """LM-refine the first ``len(tok)`` rows of the ranked set in place (``xs``, ``qs``, ``ws``); a refinement is
    kept only if it is valid, better in ``q``, meets the constraints and is not a near duplicate. Returns counts."""
    k, dev = len(tok), polish_device(req.device)
    y = torch.tensor([[req.fno, req.hfov]], dtype=xs.dtype, device=dev).expand(k, 2)
    r = refine_lm(tok.to(dev), xs[:k].to(dev), y, b.stop, b.cfg, efl_mm=req.efl)
    rx, rq, rw = r.x.cpu(), r.q.cpu().to(qs.dtype), r.wfe.cpu().to(ws.dtype)
    ttl, bfd = track(tok, rx, b.stats)
    keep = r.valid.cpu() & (rq < qs[:k]) & _sat(ttl, bfd, *_limits(req))
    if guard is not None and keep.any():
        keep &= ~guard.contains(tok, rx).cpu().bool()
    xs[:k][keep], qs[:k][keep], ws[:k][keep] = rx[keep], rq[keep], rw[keep]
    return {"refined": k, "kept": int(keep.sum())}


def glass_names(tok: Tensor, x: Tensor, gm=None) -> list[str]:
    """Catalog glass names of the GLASS slots of one lens (``tok`` (N,), ``x`` (N, 4)), front to back."""
    _, st, gm0 = get_ctx()
    gm = gm or gm0
    gl = tok == GLASS
    if not bool(gl.any()):
        return []
    _, _, nd, ginv = decode(st, tok[None], x[None])
    return [str(s) for s in gm.snap(nd[0][gl].double().numpy(), vd_from_ginv(ginv[0][gl].double()).numpy())[0]]


# ---------------------------------------------------------------- older entry points (scripts, CLI, viz)


@dataclass
class Design:
    """One generated lens. ``x`` is the canonical encoding (EFL = 1); lengths scale with ``efl_mm`` on export."""

    fnum: float
    hfov: float
    tok: torch.Tensor  # (N,) token ids (0 PAD, 1 AIR, 2 GLASS)
    x: torch.Tensor  # (N, 4)
    q: float  # worst-field RMS spot radius at d, Airy radii (EFL 100 mm); lower is better
    valid: bool
    n_surfaces: int
    glasses: list[str] = field(default_factory=list)
    stop: int = 19  # stop slot index

    def to_optic(self, efl_mm: float = 50.0, snap: bool = True):
        """optiland `Optic` scaled to ``efl_mm`` (catalog glasses when ``snap``)."""
        cfg, st, gm = get_ctx()
        return to_optic(self.tok, self.x, (self.fnum, self.hfov), self.stop, st, cfg, gm, efl_mm, snap)

    def save(self, path: str | Path, efl_mm: float = 50.0) -> None:
        """Write the design as optiland JSON at ``efl_mm`` mm EFL."""
        save_json(self.to_optic(efl_mm), path)


@dataclass
class Candidates:
    """Polished candidates of one operating point. ``tok`` (n, N), ``x`` (n, N, 4) canonical, ``q`` and ``valid`` (n,).

    ``refined`` lists the candidates that were refined with Levenberg-Marquardt, in the order of that batch.
    """

    tok: torch.Tensor
    x: torch.Tensor
    q: torch.Tensor
    valid: torch.Tensor
    refined: torch.Tensor
    stop: int


def generate(
    fnum: float,
    hfov: float,
    n: int = 16,
    polish_steps: int = 200,
    finalize_steps: int = 60,
    efl_mm: float = 100.0,
    refine: int = 4,
    seed: int = 0,
    bundle: Bundle | str | Path | None = None,
    **overrides,
) -> Candidates:
    """Sample ``n`` candidates for (F/#, HFOV deg), polish them, and refine the ``refine`` best valid ones.

    ``overrides`` replace the bundle's sampling entries (guide, w_q, steps, ar_temp, n_elements, ttl in EFL units).
    """
    b = _bundle(bundle)
    sp = {**DEFAULT_SAMPLING, **b.sampling, **overrides}
    cfg = b.cfg
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev).manual_seed(seed)
    nel = sp.get("n_elements")
    tk, xx = propose(b, (fnum, hfov), n // 2, dev, gen, sp, None if nel is None else (nel, nel), sp.get("ttl"))
    tk, xx = tk.to(dev), xx.to(dev)
    if len(tk) == 0:  # every AR string rejected
        z = torch.zeros(0, dtype=torch.bool)
        return Candidates(tk.cpu(), xx.cpu(), torch.zeros(0), z, torch.zeros(0, dtype=torch.long), b.stop)
    yc = torch.tensor([[fnum, hfov]], dtype=xx.dtype, device=dev).expand(len(tk), 2)
    p = polish(tk, xx, yc, b.stop, cfg, steps=polish_steps, efl_mm=efl_mm)
    f = finalize(tk, p.x, yc, b.stop, cfg, steps=finalize_steps, efl_mm=efl_mm)
    ok = f.valid.cpu()
    refined = torch.zeros(0, dtype=torch.long)
    if refine and ok.any():
        refined = torch.nonzero(ok).flatten()
        refined = refined[torch.argsort(f.q[refined].cpu())[:refine]]
        r = refine_lm(tk[refined], f.x[refined], yc[refined], b.stop, cfg, efl_mm=efl_mm)
        f.x[refined], f.q[refined] = r.x, r.q
    return Candidates(tk.cpu(), f.x.cpu(), f.q.cpu(), ok, refined, b.stop)


def infer(
    fnum: float,
    hfov: float,
    n: int = 16,
    select: int = 8,
    polish_steps: int = 200,
    finalize_steps: int = 60,
    efl_mm: float = 100.0,
    refine: int = 4,
    seed: int = 0,
    bundle: Bundle | str | Path | None = None,
    **overrides,
) -> list[Design]:
    """Generate ``n`` candidates with `generate` and return up to ``select`` valid designs (farthest-point selection
    from the best, sorted by q). Prefer `protolens.design`."""
    c = generate(fnum, hfov, n, polish_steps, finalize_steps, efl_mm, refine, seed, bundle, **overrides)
    idx = torch.nonzero(c.valid).flatten()
    if len(idx) == 0:
        return []
    sel = idx[fps(c.x[idx].flatten(1), c.q[idx], select)]
    sel = sel[torch.argsort(c.q[sel])]
    return [make_design(fnum, hfov, c.tok[i], c.x[i], float(c.q[i]), c.stop) for i in sel.tolist()]


def make_design(fnum: float, hfov: float, tok: torch.Tensor, x: torch.Tensor, q: float, stop: int) -> Design:
    """`Design` of one valid lens: the snapped catalog glass names are read from its encoding ``x`` (N, 4)."""
    return Design(
        fnum, hfov, tok.cpu(), x.cpu(), q, True, int((tok != PAD).sum()), glass_names(tok.cpu(), x.cpu()), stop
    )


def summarize(designs: list[Design]) -> str:
    """One line per design: q, surface count and glass names."""
    rows = [
        f"F/{d.fnum:g} HFOV {d.hfov:g}: q={d.q:.2f} Airy radii, {d.n_surfaces} surfaces, "
        f"glasses {sorted(set(d.glasses))}"
        for d in designs
    ]
    return "\n".join(rows) or "no valid design"
