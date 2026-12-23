"""Autoregressive topology prior: token string over the stop-aligned grid given the operating conditions.

The string has ``N = F + 1 + K`` slots with tokens PAD / AIR / GLASS (the medium after each surface). A small causal
transformer predicts slot ``i`` from slots ``< i`` and the conditions ``(F/#, HFOV, n_elements, quality, ttl)``
(`protolens.models.cond`; conditions may be unspecified). Sampling is slot by slot with a temperature; strings that do
not form a lens (`valid_topology`) are rejected.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F_
from torch import nn

from protolens.core.types import AIR, GLASS, PAD
from protolens.models.cond import CondEmbed, cond_feat

Tensor = torch.Tensor
BOS = 3


def valid_topology(tok: Tensor, stop: int) -> Tensor:
    """(B, N) token ids -> (B,) bool: a PAD run, real slots up to and through the stop slot, more real slots, PAD run;
    real tokens are AIR or GLASS, the last real slot is AIR (image in air), at least one GLASS slot."""
    B, N = tok.shape
    real = tok != PAD
    first = real.int().argmax(1)
    last = N - 1 - real.flip(1).int().argmax(1)
    idx = torch.arange(N, device=tok.device).unsqueeze(0)
    contiguous = (real == ((idx >= first.unsqueeze(1)) & (idx <= last.unsqueeze(1)))).all(1)
    has_stop = real[:, stop]
    last_air = tok.gather(1, last.unsqueeze(1)).squeeze(1) == AIR
    return contiguous & has_stop & last_air & real.any(1) & (tok == GLASS).any(1)


class TopologyAR(nn.Module):
    """Causal transformer over the N slots; ``forward(tok, y, drop) -> logits (B, N, 3)``."""

    def __init__(self, n_slots: int = 40, d: int = 128, depth: int = 4, heads: int = 4) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.emb = nn.Embedding(4, d)  # PAD, AIR, GLASS, BOS
        self.pos = nn.Parameter(torch.zeros(n_slots, d))
        nn.init.normal_(self.pos, std=0.02)
        self.cond = CondEmbed(d, 5)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3)

    def forward(self, tok: Tensor, y: Tensor, drop: Tensor | None = None) -> Tensor:
        """``tok`` (B, N) ids, ``y`` (B, 5) raw conditions (NaN = unspecified), ``drop`` (B, 5) bool or None."""
        B, N = tok.shape
        if drop is None:
            drop = torch.zeros(B, 5, dtype=torch.bool, device=tok.device)
        drop = drop | torch.isnan(y)
        prev = torch.cat([torch.full((B, 1), BOS, device=tok.device, dtype=tok.dtype), tok[:, :-1]], 1)
        h = self.emb(prev) + self.pos[:N] + self.cond(cond_feat(y), drop).unsqueeze(1)
        mask = torch.triu(torch.ones(N, N, dtype=torch.bool, device=tok.device), 1)
        return self.out(self.norm(self.enc(h, mask=mask)))

    def _next_logits(self, prev: Tensor, i: int, c: Tensor, past: list) -> Tensor:
        """Logits (B, 3) of slot ``i`` from token ``prev`` (B,) of slot ``i - 1``: one step of `forward` with cached
        keys and values. ``c`` (B, d) is the condition embedding; ``past`` holds ``[k, v]`` per layer and grows."""
        x = self.emb(prev) + self.pos[i] + c
        B, d = x.shape
        for layer, kv in zip(self.enc.layers, past, strict=True):
            att = layer.self_attn
            q, k, v = (
                F_.linear(layer.norm1(x), att.in_proj_weight, att.in_proj_bias)
                .view(B, 3, att.num_heads, d // att.num_heads)
                .unsqueeze(3)
                .unbind(1)
            )  # each (B, heads, 1, d / heads)
            kv[:] = [k, v] if not kv else [torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)]
            x = x + att.out_proj(F_.scaled_dot_product_attention(q, kv[0], kv[1]).reshape(B, d))
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return self.out(self.norm(x))

    @torch.no_grad()
    def sample(
        self, y: Tensor, stop: int, temperature: float = 1.0, gen: torch.Generator | None = None, tries: int = 4
    ) -> tuple[Tensor, Tensor]:
        """Sample one string per row of ``y`` (B, 5); rejected strings are resampled up to ``tries`` times.

        Returns:
            ``(tok (B, N) long, ok (B,) bool)``; rows still invalid after ``tries`` have ``ok = False``.
        """
        B, dev = len(y), y.device
        out = torch.zeros(B, self.n_slots, dtype=torch.long, device=dev)
        ok = torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(tries):
            todo = (~ok).nonzero().flatten()
            if len(todo) == 0:
                break
            tok = torch.zeros(len(todo), self.n_slots, dtype=torch.long, device=dev)
            c = self.cond(cond_feat(y[todo]), torch.isnan(y[todo]))
            prev, past = torch.full((len(todo),), BOS, dtype=torch.long, device=dev), [[] for _ in self.enc.layers]
            for i in range(self.n_slots):
                lg = self._next_logits(prev, i, c, past) / max(temperature, 1e-3)
                prev = torch.multinomial(F_.softmax(lg, -1), 1, generator=gen).squeeze(-1)
                tok[:, i] = prev
            good = valid_topology(tok, stop)
            out[todo[good]] = tok[good]
            ok[todo[good]] = True
        return out, ok


def topo_loss(
    model: TopologyAR, tok: Tensor, y: Tensor, w: Tensor | None = None, gen=None, train: bool = True
) -> Tensor:
    """Mean cross-entropy over the slots, with independent condition dropout when ``train``."""
    from protolens.models.cond import sample_drop

    drop = sample_drop(len(tok), tok.device, gen) if train else None
    lg = model(tok, y, drop)
    ce = F_.cross_entropy(lg.reshape(-1, 3), tok.reshape(-1), reduction="none").view(len(tok), -1).mean(1)
    return (ce * w).sum() / w.sum() if w is not None else ce.mean()
