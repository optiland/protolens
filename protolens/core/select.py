"""Diverse selection of designs."""

from __future__ import annotations

import torch

Tensor = torch.Tensor


def fps(x: Tensor, q: Tensor, k: int) -> Tensor:
    """Farthest-point selection of k of n designs: start at the lowest q, then maximize the minimum distance.

    Args:
        x: (n, D) flattened designs; q: (n,) quality (lower is better). Returns indices (<= k,).
    """
    n = len(x)
    if n <= k:
        return torch.arange(n)
    chosen = [int(q.argmin())]
    d = (x - x[chosen[0]]).norm(dim=1)
    while len(chosen) < k:
        j = int(d.argmax())
        chosen.append(j)
        d = torch.minimum(d, (x - x[j]).norm(dim=1))
    return torch.tensor(chosen)
