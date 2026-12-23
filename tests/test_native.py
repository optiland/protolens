"""The compiled CPU kernels against the torch tracer they replace (values, gradients, failures)."""

from __future__ import annotations

import pytest
import torch

from protolens.core.config import load_config
from protolens.core.types import AIR, GLASS, PAD
from protolens.optics import native
from protolens.optics.aim import aim, stop_radius
from protolens.optics.losses import evaluate
from protolens.optics.paraxial import paraxial
from protolens.optics.trace import trace_poly
from protolens.optics.vignette import vignette_scales

N, STOP = 40, 19
pytestmark = pytest.mark.skipif(native._kernels() is None, reason="Numba kernels unavailable")


def batch(B=24, seed=0, strong=1.0):
    """Random lenses around the stop slot, from well behaved to broken (missed surfaces, TIR), in float64."""
    g = torch.Generator().manual_seed(seed)

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(B, N, generator=g, dtype=torch.float64)

    tok = torch.full((B, N), PAD)
    for b in range(B):
        front, back = [GLASS, AIR] * (b % 4), [GLASS, AIR] * (1 + b % 3)
        s = [*front, AIR, *back]
        tok[b, STOP - len(front) : STOP - len(front) + len(s)] = torch.tensor(s)
    real, glass = tok != PAD, tok == GLASS
    c = torch.where(real, u(-1.0, 1.0) * strong, 0.0)
    c[:, STOP] = 0.0
    c[:, STOP + 1] = c[:, STOP + 1].abs() + 1.5  # mostly positive power
    t = torch.where(real, u(0.02, 0.2), 0.0)
    nd = torch.where(glass, u(1.45, 1.95), 1.0)
    ginv = torch.where(glass, u(0.012, 0.045), 0.0)
    return tok, c, t, nd, ginv


@pytest.fixture
def both(monkeypatch):
    """Run a function with the kernels and with the torch code."""

    def run(f):
        monkeypatch.setenv("PROTOLENS_NATIVE", "1")
        a = f()
        monkeypatch.setenv("PROTOLENS_NATIVE", "0")
        return a, f()

    return run


def close(a, b, rtol=1e-7, atol=1e-9):
    torch.testing.assert_close(a, b, rtol=rtol, atol=atol, equal_nan=True)


@pytest.mark.parametrize("strong", [1.0, 6.0])
def test_trace_values_and_gradients(both, strong):
    tok, c, t, nd, _ = batch(strong=strong)
    g = torch.Generator().manual_seed(1)
    n = torch.stack([nd, nd + 0.01 * (tok == GLASS), nd - 0.01 * (tok == GLASS)], 1)
    x0, y0 = (0.5 * (torch.rand(len(c), 30, generator=g, dtype=torch.float64) - 0.5) for _ in range(2))
    theta = 0.6 * torch.rand(len(c), 30, generator=g, dtype=torch.float64)
    cot = torch.randn(7, len(c), 3, 30, generator=g, dtype=torch.float64)

    def f():
        v = [a.clone().requires_grad_(True) for a in (c, t, n)]
        r = trace_poly(*v, tok == PAD, x0, y0, theta, ray_w=torch.ones_like(x0))
        out = torch.stack([r.x, r.y, r.L, r.M, r.N, r.fail, r.opl])
        sane = out.detach().abs().amax(0) < 1e3  # the same rays in both runs
        gc, gt, gn = torch.autograd.grad(((cot * out).sum(0) * sane).sum() + r.ca.square().sum(), v)
        # Air has one index at every wavelength, so its ray heights tie in the maximum of ``ca`` and the two codes
        # split that gradient differently between the wavelengths; only glass indices are ever variables.
        return out, r.ok, r.ca, r.n_img, gc, gt, gn * (tok == GLASS).unsqueeze(1)

    a, b = both(f)
    assert torch.equal(a[1], b[1])
    if strong > 1:
        assert (~a[1]).any() and a[1].any()  # failed and good rays both covered
    for u, v in zip(a, b, strict=True):
        close(u, v)


def test_gradient_against_finite_differences():
    tok, c, t, nd, _ = batch(B=3)
    x0 = torch.tensor([[0.0, 0.1, -0.05]], dtype=torch.float64).expand(3, -1)
    y0 = torch.tensor([[0.02, 0.0, 0.1]], dtype=torch.float64).expand(3, -1)
    v = [a.clone().requires_grad_(True) for a in (c, t, nd.unsqueeze(1))]

    def f(c, t, n):
        r = trace_poly(c, t, n, tok == PAD, x0, y0, torch.full_like(x0, 0.1), ray_w=torch.ones_like(x0))
        return r.x, r.y, r.L, r.M, r.N, r.opl, r.ca

    # PAD slots are ignored by definition: differences and gradients are 0 there
    assert torch.autograd.gradcheck(f, v, eps=1e-6, atol=1e-6)


def test_paraxial(both):
    tok, c, t, nd, _ = batch()

    def f():
        v = [a.clone().requires_grad_(True) for a in (c, t, nd)]
        p = paraxial(*v, tok == PAD, STOP)
        out = (p.phi, p.bfd, p.ep_z, p.ep_r, p.xp_z, p.xp_r, p.y_m.sum(1), p.y_c.sum(1))
        return *out, *torch.autograd.grad(sum(o.sum() for o in out), v)

    a, b = both(f)
    for u, v in zip(a, b, strict=True):
        close(u, v)


def test_paraxial_empty_lens(both):
    z = torch.zeros(1, N, dtype=torch.float64)

    def f():
        p = paraxial(z, z, torch.ones_like(z), torch.ones_like(z, dtype=torch.bool), STOP)
        return p.phi, p.xp_z, p.y_m

    a, b = both(f)
    for u, v in zip(a, b, strict=True):
        close(u, v)


@torch.no_grad()
def test_aim_and_vignette(both):
    tok, c, t, nd, _ = batch(strong=1.5)
    pad, B = tok == PAD, len(tok)
    fnum = torch.full((B,), 2.8, dtype=torch.float64)
    half = torch.full((B,), 0.5, dtype=torch.float64)
    frac = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float64)
    px = torch.tensor([[0.0, 0.7, -0.5, 0.0]], dtype=torch.float64).expand(B, -1)
    py = torch.tensor([[0.0, 0.7, 0.5, 1.0]], dtype=torch.float64).expand(B, -1)

    theta = torch.full_like(px, 0.35)

    def f():
        rs = stop_radius(c, t, nd, pad, STOP, 0.5 / fnum)
        x0, y0 = aim(c, t, nd, pad, STOP, theta, px, py, rs, iters=8)
        return rs, x0, y0, vignette_scales(c, t, nd, pad, STOP, fnum, half, frac, rs)

    for u, v in zip(*both(f), strict=True):
        close(u, v)


@pytest.mark.parametrize("hfov", [10.0, 55.0])
def test_evaluate(both, hfov):
    tok, c, t, nd, ginv = batch()
    cfg = load_config()
    B = len(tok)
    fn, hf = torch.full((B,), 4.0, dtype=torch.float64), torch.full((B,), hfov, dtype=torch.float64)

    def f():
        v = [a.clone().requires_grad_(True) for a in (c, t, nd, ginv)]
        o = evaluate(v[0], v[1], tok, v[2], v[3], fn, hf, STOP, cfg, normalize=True, with_wfe=True)
        m = o.metrics
        ok = m["n_fail_rays"] == 0
        g = torch.autograd.grad((o.total + 0.1 * o.terms["wfe"])[ok].sum(), v)
        kept = [v[ok] for v in (o.total, m["rms_airy_worst"], m["wfe_worst"], m["clear_aperture"], *g)]
        return ok, *kept

    a, b = both(f)
    assert torch.equal(a[0], b[0]) and a[0].any()
    for u, v in zip(a[1:], b[1:], strict=True):
        close(u, v, rtol=1e-5, atol=1e-6)


def test_result_does_not_depend_on_the_batch():
    tok, c, t, nd, ginv = batch(B=12)
    cfg = load_config()

    def total(i):
        n = len(tok[i])
        y = torch.full((n,), 4.0, dtype=torch.float64), torch.full((n,), 10.0, dtype=torch.float64)
        return evaluate(c[i], t[i], tok[i], nd[i], ginv[i], *y, STOP, cfg, normalize=True).total

    close(total(slice(None))[3:5], total(slice(3, 5)), rtol=1e-12, atol=1e-12)


def test_warmup():
    assert native.warmup()


def test_kernels_can_be_turned_off(monkeypatch):
    x = torch.zeros(1)
    monkeypatch.setenv("PROTOLENS_NATIVE", "0")
    assert not native.enabled(x)
    monkeypatch.delenv("PROTOLENS_NATIVE")
    assert native.enabled(x)
