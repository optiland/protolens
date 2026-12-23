"""Model pieces (CPU, tiny): condition embedding / dropout, FlowDiT, AR topology prior."""

from __future__ import annotations

import torch

from protolens.core.types import AIR, GLASS, PAD
from protolens.models.cond import CondEmbed, cond_feat, sample_drop
from protolens.models.flow import FlowDiT
from protolens.models.topology_ar import TopologyAR, topo_loss, valid_topology

N, STOP = 40, 19


def _y(B=4):
    return torch.tensor([[2.8, 20.0, 4.0, 0.5, 2.0]] * B)


def test_cond_dropout_changes_embedding_and_nan_is_null():
    emb = CondEmbed(16, 5)
    with torch.no_grad():
        emb.null.normal_()
    y = _y(2)
    f = cond_feat(y)
    a = emb(f, torch.zeros(2, 5, dtype=torch.bool))
    d = torch.zeros(2, 5, dtype=torch.bool)
    d[:, 3] = True
    b = emb(f, d)
    assert not torch.allclose(a, b)
    y2 = y.clone()
    y2[:, 3] = float("nan")
    assert torch.allclose(emb(cond_feat(y2), d), b)  # NaN features are zeroed and the column marked dropped
    drop = sample_drop(20000, torch.device("cpu"))
    assert abs(drop[:, 3].float().mean() - 0.3) < 0.02 and abs(drop[:, 0].float().mean() - 0.15) < 0.02


def test_flow_forward():
    m = FlowDiT(N, d=32, depth=1, heads=2, n_cond=5)
    x, tok = torch.randn(3, N, 4), torch.randint(0, 3, (3, N))
    t = torch.rand(3)
    out = m(x, tok, t, _y(3), torch.zeros(3, 5, dtype=torch.bool))
    assert out.shape == x.shape
    assert m(x, tok, t, _y(3), torch.ones(3, dtype=torch.bool)).shape == x.shape  # 1-D drop = drop all


def test_valid_topology_rules():
    def mk(front, back):
        t = [PAD] * (STOP - len(front)) + front + [AIR] + back + [PAD] * (N - STOP - 1 - len(back))
        return torch.tensor(t)

    good = mk([GLASS, AIR, GLASS, AIR], [GLASS, AIR])
    bad_gap = good.clone()
    bad_gap[STOP - 2] = PAD  # hole inside the real block
    bad_end = mk([GLASS, AIR], [GLASS])  # last real slot not air
    no_glass = mk([AIR, AIR], [AIR])
    v = valid_topology(torch.stack([good, bad_gap, bad_end, no_glass]), STOP)
    assert v.tolist() == [True, False, False, False]


def test_ar_prior_trains_and_samples():
    torch.manual_seed(0)
    front, back = [GLASS, AIR, GLASS, AIR], [GLASS, AIR]
    s = torch.tensor([PAD] * (STOP - 4) + front + [AIR] + back + [PAD] * (N - STOP - 1 - 2))
    tok = s.unsqueeze(0).repeat(64, 1)
    y = _y(64)
    m = TopologyAR(N, d=32, depth=1, heads=2)
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    l0 = float(topo_loss(m, tok, y).detach())
    for _ in range(150):
        loss = topo_loss(m, tok, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.1 * l0
    m.eval()
    out, ok = m.sample(_y(8), STOP, temperature=0.5, gen=torch.Generator().manual_seed(0))
    assert ok.float().mean() > 0.9 and (out[ok] == s).all(1).float().mean() > 0.9


def test_wrong_condition_width_is_a_python_error():
    import pytest

    m = FlowDiT(N, d=32, depth=1, heads=2, n_cond=5)
    with pytest.raises(ValueError, match="5 conditions"):
        m(torch.randn(2, N, 4), torch.randint(0, 3, (2, N)), torch.rand(2), torch.tensor([[2.8, 20.0]] * 2))


def test_flow_skips_pad_slots():
    """PAD slots have no influence: one lens alone, or packed in a batch with longer ones, gets the same velocity."""
    torch.manual_seed(0)
    m = FlowDiT(N, d=32, depth=2, heads=2)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(std=0.1)
    tok = torch.zeros(2, N, dtype=torch.long)
    tok[0, STOP - 2 : STOP + 3] = torch.tensor([2, 1, 1, 2, 1])
    tok[1, STOP - 6 : STOP + 5] = torch.tensor([2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1])
    x, t = torch.randn(2, N, 4), torch.tensor([0.3, 0.8])
    v = m(x, tok, t, _y(2))
    assert (v[tok == PAD] == 0).all() and (v[tok != PAD] != 0).all()
    torch.testing.assert_close(m(x[:1], tok[:1], t[:1], _y(1)), v[:1])
    x2 = torch.where((tok == PAD).unsqueeze(-1), torch.randn_like(x), x)
    torch.testing.assert_close(m(x2, tok, t, _y(2)), v)
    # reference: every slot through the blocks, PAD masked in the attention
    c = m.cond(t, _y(2), None)
    h = m.inp(x) + m.tok(tok) + m.pos
    for b in m.blocks:
        h = b(h, c, (tok != PAD)[:, None, None, :])
    s, b_ = m.ada_f(torch.nn.functional.silu(c)).unsqueeze(1).chunk(2, -1)
    ref = m.out(m.nf(h) * (1 + s) + b_)
    torch.testing.assert_close(v[tok != PAD], ref[tok != PAD])


def test_ar_cached_step_matches_forward():
    torch.manual_seed(0)
    m = TopologyAR(N, d=32, depth=2, heads=2).eval()
    with torch.no_grad():
        m.cond.null.normal_()
    tok, y = torch.randint(0, 3, (3, N)), _y(3)
    y[0, 2] = float("nan")
    c, past = m.cond(cond_feat(y), torch.isnan(y)), [[] for _ in m.enc.layers]
    prev = torch.cat([torch.full((3, 1), 3), tok[:, :-1]], 1)
    lg = torch.stack([m._next_logits(prev[:, i], i, c, past) for i in range(N)], 1)
    torch.testing.assert_close(lg, m(tok, y), rtol=1e-5, atol=1e-5)
