"""Conditional flow-matching DiT over the N stop-aligned slots of a lens."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from protolens.models.cond import CondEmbed, cond_feat

Tensor = torch.Tensor


def fourier(v: Tensor, n_freq: int = 16, max_log: float = 6.0) -> Tensor:
    """(...,) or (..., D) -> (..., D * 2 * n_freq) sin / cos features, frequencies 2^[0, max_log] * pi."""
    f = torch.exp2(torch.linspace(0, max_log, n_freq, device=v.device, dtype=v.dtype)) * math.pi
    a = v.unsqueeze(-1) * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2) if v.dim() > 1 else torch.cat([a.sin(), a.cos()], -1)


class Block(nn.Module):
    """Pre-norm transformer block with adaLN-Zero modulation."""

    def __init__(self, d: int, heads: int, mlp: int = 4, drop: float = 0.0) -> None:
        super().__init__()
        self.h = heads
        self.drop = nn.Dropout(drop)
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: Tensor, c: Tensor, attn_mask: Tensor | None) -> Tensor:
        s1, b1, g1, s2, b2, g2 = self.ada(F.silu(c)).unsqueeze(1).chunk(6, -1)
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x) * (1 + s1) + b1).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(1, 2).reshape(B, N, D)
        x = x + g1 * self.drop(self.proj(a))
        return x + g2 * self.drop(self.mlp(self.n2(x) * (1 + s2) + b2))


class FlowDiT(nn.Module):
    """Velocity network v(x_t, t | tok, y) for conditional flow matching.

    Shapes: ``x`` (B, N, 4) encoded slots, ``tok`` (B, N) token ids, ``t`` (B,) in [0, 1], ``y`` (B, n_cond) raw
    conditions (F/#, HFOV deg, n_elements, quality, ttl; NaN = unspecified). ``drop`` (B, n_cond) bool replaces
    each flagged condition by its learned null vector (classifier-free guidance); a 1-D ``drop`` drops all.
    """

    def __init__(
        self,
        n_slots: int = 40,
        d: int = 256,
        depth: int = 6,
        heads: int = 8,
        n_tok: int = 3,
        drop: float = 0.0,
        n_cond: int = 5,
    ) -> None:
        super().__init__()
        self.inp = nn.Linear(4, d)
        self.tok = nn.Embedding(n_tok, d)
        self.pos = nn.Parameter(torch.zeros(n_slots, d))
        nn.init.normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(32, d), nn.SiLU(), nn.Linear(d, d))
        self.n_cond = n_cond
        self.cond_emb = CondEmbed(d, n_cond)
        self.c_mlp = nn.Sequential(nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(depth)])
        self.nf = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_f = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, 4)
        for m in (self.ada_f, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def cond(self, t: Tensor, y: Tensor, drop: Tensor | None) -> Tensor:
        """Conditioning vector (B, d) from time and conditions."""
        if y.shape[-1] != self.n_cond:  # a wrong width would be an opaque device-side index assert on CUDA
            raise ValueError(f"model takes {self.n_cond} conditions, y has {y.shape[-1]} columns")
        if drop is not None and drop.dim() == 1:
            drop = drop.unsqueeze(-1).expand(-1, self.n_cond)
        return self.c_mlp(self.t_mlp(fourier(t)) + self.cond_emb(cond_feat(y), drop))

    def forward(self, x: Tensor, tok: Tensor, t: Tensor, y: Tensor, drop: Tensor | None = None) -> Tensor:
        """Predicted velocity (B, N, 4); 0 at PAD slots.

        PAD slots are never attended to, so the blocks run on each lens's real slots only, packed to the length of the
        longest lens."""
        c = self.cond(t, y, drop)
        h = self.inp(x) + self.tok(tok) + self.pos
        real = tok != 0
        m = max(int(real.sum(1).max()), 1)
        idx = torch.argsort(real.int(), dim=1, descending=True, stable=True)[:, :m]  # real slots first, in order
        used = real.gather(1, idx)
        h = h.gather(1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        am = None if bool(used.all()) else used[:, None, None, :]
        for b in self.blocks:
            h = b(h, c, am)
        s, b_ = self.ada_f(F.silu(c)).unsqueeze(1).chunk(2, -1)
        v = self.out(self.nf(h) * (1 + s) + b_) * used.unsqueeze(-1)
        return v.new_zeros(*tok.shape, 4).scatter(1, idx.unsqueeze(-1).expand(-1, -1, 4), v)
