import torch

from protolens.pipeline.neardup import Bloom


def test_bloom_membership_and_miss():
    g = torch.Generator().manual_seed(0)
    tok = torch.randint(1, 3, (200, 12), generator=g)
    x = torch.randn(200, 12, 4, generator=g)
    b = Bloom(m_bits=1 << 20, k=7)
    b.add(tok[:100], x[:100])
    assert b.contains(tok[:100], x[:100]).all()
    assert b.contains(tok[100:], x[100:]).mean() < 0.02
    assert b.contains(tok[:5], x[:5] + 1.0).sum() == 0
