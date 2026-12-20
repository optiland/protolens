"""Flow sampler: output shape and exactly-zero masked dims (tiny random model)."""

from __future__ import annotations

import torch

from protolens.models.flow import FlowDiT
from protolens.optics.polish import loss_mask
from protolens.pipeline.sample import sample_x

N, STOP = 40, 19


def test_shape_and_masked_dims():
    tok = torch.zeros(6, N, dtype=torch.long)
    tok[:, STOP - 3 : STOP + 4] = torch.tensor([2, 1, 2, 1, 2, 2, 1])  # a short lens around the stop slot
    y = torch.tensor([[2.8, 20.0, float("nan"), float("nan"), float("nan")]]).repeat(6, 1)
    m = FlowDiT(N, d=32, depth=1, heads=2).eval()
    x = sample_x(m, tok, y, steps=3, w=2.0, stop=STOP)
    assert x.shape == (6, N, 4)
    assert (x[loss_mask(tok) == 0] == 0).all()
