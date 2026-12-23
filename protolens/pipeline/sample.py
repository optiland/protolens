"""Sampling: quality-conditioned flow ODE with physics guidance, and the canonical form of its output.

`sample_x` integrates the flow from noise to a lens (classifier-free guidance weight ``w`` on quality only);
`finish` turns the result into a canonical lens (EFL = 1, image at best focus).
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from protolens.core.config import Config
from protolens.hub import Bundle
from protolens.models.flow import FlowDiT
from protolens.optics.polish import canonicalize, get_ctx, loss_mask, notify, physics_total, set_bfd

Tensor = torch.Tensor


def load_flow(bundle: Bundle, dev: str = "cpu") -> FlowDiT:
    """Eval-mode flow network of a bundle on ``dev``."""
    return bundle.load_model(dev)


@torch.no_grad()
def sample_x(
    model: FlowDiT,
    tok: Tensor,
    y: Tensor,
    steps: int = 32,
    w: float = 2.0,
    gen: torch.Generator | None = None,
    chunk: int = 512,
    guide: float = 0.0,
    stop: int = 19,
    on_step: Callable[[int, Tensor], None] | None = None,
    cfg_cols: tuple[int, ...] = (3,),
    noise: Tensor | None = None,
) -> Tensor:
    """Heun ODE from noise (t = 0) to data (t = 1) with CFG ``v = v_u + w (v_c - v_u)``; returns x (B, N, 4).

    ``y`` is (B, 5) with NaN for unspecified conditions (those use the null vector); the unconditional branch
    additionally drops the columns ``cfg_cols`` (default: quality only).

    ``noise`` (N, 4) replaces the random start of every lens (the same noise for the whole batch).

    ``on_step(k, x1_hat)`` is called every step with the one-step estimate of the data (for animations).

    Masked dims (PAD slots, glass dims of AIR slots, the last real gap) are exactly 0.

    ``guide`` > 0 adds training-free physics guidance for t >= 0.5: the gradient of the physics total (power
    normalized, BFD at the paraxial focus) at the one-step estimate x1_hat = x + (1 - t) v is normalized per sample
    (norm >= 1) and subtracted from v with weight ``guide``.
    """
    cfg, st, gm = get_ctx() if guide > 0 else (None, None, None)  # only guidance needs the polish context
    out = []
    for i in range(0, len(tok), chunk):
        tk, yy = tok[i : i + chunk], y[i : i + chunk]
        m = loss_mask(tk)
        x = (torch.randn(m.shape, device=tk.device, generator=gen) if noise is None else noise.to(tk.device)) * m
        B = len(tk)
        ts = torch.linspace(0, 1, steps + 1, device=tk.device)

        drop_c = torch.isnan(yy)
        drop_u = drop_c.clone()
        drop_u[:, list(cfg_cols)] = True

        def vel(x: Tensor, t: Tensor, tk=tk, yy=yy, m=m, B=B, drop_c=drop_c, drop_u=drop_u) -> Tensor:
            tt = t.expand(B)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                if w == 1.0:
                    return model(x, tk, tt, yy, drop_c).float() * m
                # both guidance branches in one batch
                x2, tk2, y2 = x.repeat(2, 1, 1), tk.repeat(2, 1), yy.repeat(2, 1)
                vc, vu = model(x2, tk2, tt.repeat(2), y2, torch.cat([drop_c, drop_u])).float().chunk(2)
            return (vu + w * (vc - vu)) * m

        def guided(v: Tensor, x: Tensor, t: Tensor, tk=tk, yy=yy, m=m) -> Tensor:
            if guide <= 0 or float(t) < 0.5:
                return v
            with torch.enable_grad():
                xh = (x + (1 - t) * v).detach().requires_grad_(True)
                ph = physics_total(xh * m, tk, yy[:, :2], stop, cfg, st, gm)
                (g,) = torch.autograd.grad(ph.sum(), xh)
            g = torch.nan_to_num(g) * m
            g = g / g.flatten(1).norm(dim=1).clamp_min(1.0).view(-1, 1, 1)
            return v - guide * g

        for k in range(steps):
            t0, t1 = ts[k], ts[k + 1]
            v0 = guided(vel(x, t0), x, t0)
            notify("flow", k, (x + (1 - t0) * v0) * m)
            if on_step is not None:
                on_step(k, (x + (1 - t0) * v0) * m)
            xe = x + (t1 - t0) * v0
            x = x + (t1 - t0) * 0.5 * (v0 + guided(vel(xe, t1), xe, t1)) if k < steps - 1 else xe
        out.append(x * m)
    return torch.cat(out)


def finish(tok: Tensor, x: Tensor, y: Tensor, stop: int, cfg: Config, efl_mm: float = 100.0) -> Tensor:
    """Generator output -> canonical: EFL = 1, image distance at best focus (no polishing)."""
    _, st, gm = get_ctx(cfg)
    return canonicalize(tok, set_bfd(tok, x, stop, cfg, st), y, stop, cfg, st, gm, efl_mm)
