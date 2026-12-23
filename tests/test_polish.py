"""The in-house Adam step against `torch.optim.Adam`."""

from __future__ import annotations

import torch

from protolens.optics.polish import Adam


def test_adam_matches_torch():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(3, 5, generator=g)
    b = a.clone().requires_grad_(True)
    mine, ref = Adam(a), torch.optim.Adam([b], lr=1.0)
    for k in range(25):
        grad, lr = torch.randn(3, 5, generator=g) * 10.0 ** (k % 5 - 3), 0.1 / (k + 1)
        mine.step(grad, lr)
        b.grad, ref.param_groups[0]["lr"] = grad, lr
        ref.step()
    torch.testing.assert_close(a, b.detach())
