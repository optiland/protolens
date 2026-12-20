"""Lens encoding: `Stats` and the exact `encode` / `decode` pair between physical fields and x (B, N, 4)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from protolens.core.types import AIR, GLASS, PAD


@dataclass
class Stats:
    """Encoding statistics, fit on the train split only (`stats.json` in a bundle)."""

    c0: float
    s_c: float
    t_eps: float
    t_air: tuple[float, float]  # (mean, std) of log(t + t_eps) over AIR gaps
    t_glass: tuple[float, float]
    g_mu: tuple[float, float]  # standardization of (nd, 1/Vd) over GLASS slots
    g_sd: tuple[float, float]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Stats:
        d = json.loads(Path(path).read_text())
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def ginv_from_vd(vd: torch.Tensor) -> torch.Tensor:
    """1/Vd with inf -> 0."""
    return torch.where(torch.isfinite(vd), 1.0 / vd, torch.zeros_like(vd))


def vd_from_ginv(ginv: torch.Tensor) -> torch.Tensor:
    """Vd from 1/Vd; values below 1e-9 are ideal glass (inf)."""
    return torch.where(ginv > 1e-9, 1.0 / ginv.clamp_min(1e-9), torch.full_like(ginv, float("inf")))


def encode(
    st: Stats, tok: torch.Tensor, c: torch.Tensor, t: torch.Tensor, nd: torch.Tensor, vd: torch.Tensor
) -> torch.Tensor:
    """(B, N) fields -> x (B, N, 4) = (c_hat, t_hat, nd_hat, ginv_hat); PAD slots and AIR glass dims are 0."""
    air, gl, real = tok == AIR, tok == GLASS, tok != PAD
    ch = torch.asinh(c / st.c0) / st.s_c
    lt = torch.log(t + st.t_eps)
    th = torch.where(gl, (lt - st.t_glass[0]) / st.t_glass[1], (lt - st.t_air[0]) / st.t_air[1])
    g0 = (nd - st.g_mu[0]) / st.g_sd[0]
    g1 = (ginv_from_vd(vd) - st.g_mu[1]) / st.g_sd[1]
    x = torch.stack([ch, th, g0, g1], -1)
    mask = torch.stack([real, real, gl, gl], -1)
    del air
    return torch.where(mask, x, torch.zeros_like(x))


def decode(st: Stats, tok: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Exact inverse of `encode`: returns (c, t, nd, ginv), PAD slots c = t = 0, nd = 1; AIR slots nd = 1, ginv = 0."""
    gl, real = tok == GLASS, tok != PAD
    c = torch.sinh(x[..., 0] * st.s_c) * st.c0
    lt = torch.where(gl, x[..., 1] * st.t_glass[1] + st.t_glass[0], x[..., 1] * st.t_air[1] + st.t_air[0])
    t = torch.exp(lt) - st.t_eps
    nd = x[..., 2] * st.g_sd[0] + st.g_mu[0]
    ginv = x[..., 3] * st.g_sd[1] + st.g_mu[1]
    z = torch.zeros_like(c)
    return (
        torch.where(real, c, z),
        torch.where(real, t, z),
        torch.where(gl, nd, torch.ones_like(c)),
        torch.where(gl, ginv, z),
    )
