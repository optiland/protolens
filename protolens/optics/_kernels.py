"""Compiled CPU kernels (Numba) of the ray tracer, ray aiming, vignetting and the paraxial trace.

These mirror the torch code in `trace`, `aim`, `vignette` and `paraxial`, which stays the reference and the CUDA path
(`protolens.optics.native` picks one). The torch tracer spends its time launching thousands of tiny operations; here
one lens is a plain loop over its real surfaces with a vectorized inner loop over rays, PAD slots cost nothing, and
the reverse pass is written out by hand.

Everything runs in float64. ``S`` is the number of slots, ``R`` of rays, ``W`` of wavelengths. Every kernel treats
the lenses of a batch independently, so a result does not depend on the batch it was computed in.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# Sums may be reordered so that they vectorize; NaN and inf keep their meaning (the kernels test for them).
_FAST = {"reassoc", "contract", "nsz", "arcp"}
_JIT = {"cache": True, "nogil": True, "error_model": "numpy", "fastmath": _FAST}

INF = math.inf
TINY = 1e-30
AIM_BOUND = 1000.0
AIM_TOL = 1e-9  # aiming stops once every ray is this close to its target, in stop radii (float32 resolves 1e-7)


@njit(**_JIT)
def _refract(c, t, n0, n1, st, ok, fail, opl):
    """One real surface for every ray: intersect, refract, move ``t`` on (see `trace._surface`).

    ``st`` (6, R) holds x, y, z, L, M, N and is updated in place, like ``ok``, ``fail`` and ``opl`` (R,).
    """
    x, y, z, L, M, N = st[0], st[1], st[2], st[3], st[4], st[5]
    mu = n0 / n1
    for r in range(x.shape[0]):
        xr, yr, zr, Lr, Mr, Nr = x[r], y[r], z[r], L[r], M[r], N[r]
        F = c * (xr * xr + yr * yr + zr * zr) - 2.0 * zr
        G = Nr - c * (xr * Lr + yr * Mr + zr * Nr)
        disc = G * G - c * F
        den = G + math.sqrt(disc if disc > TINY else TINY)
        good = abs(den) > 1e-12
        s = F / (den if good else 1.0)
        x1, y1, z1 = xr + s * Lr, yr + s * Mr, zr + s * Nr
        nx, ny, nz = -c * x1, -c * y1, 1.0 - c * z1
        ci = Lr * nx + Mr * ny + Nr * nz
        k = 1.0 - mu * mu * (1.0 - ci * ci)
        g = math.sqrt(k if k > TINY else TINY) * (1.0 if ci >= 0.0 else -1.0) - mu * ci
        margin = (-disc if disc < 0.0 else 0.0) + (-k if k < 0.0 else 0.0)
        take = bool(ok[r]) & (disc >= 0.0) & good & (k >= 0.0) & (abs(x1) < INF) & (abs(y1) < INF)
        x[r] = x1 if take else xr
        y[r] = y1 if take else yr
        z[r] = (z1 if take else zr) - t
        L[r] = mu * Lr + g * nx if take else Lr
        M[r] = mu * Mr + g * ny if take else Mr
        N[r] = mu * Nr + g * nz if take else Nr
        opl[r] += n0 * s if take else 0.0
        fail[r] += (margin if margin < 1e6 else 1e6) if margin == margin else 1.0
        ok[r] = take


@njit(**_JIT)
def _launch(x0, y0, sin, cos, st, ok, fail, opl):
    """Initial state of the rays on the z = 0 plane."""
    for r in range(x0.shape[0]):
        st[0, r], st[1, r], st[2, r] = x0[r], y0[r], 0.0
        st[3, r], st[4, r], st[5, r] = 0.0, sin[r], cos[r]
        ok[r], fail[r], opl[r] = True, 0.0, y0[r] * sin[r]


@njit(**_JIT)
def _to_plane(st, xe, ye):
    """Ray coordinates in the current z = 0 plane."""
    for r in range(xe.shape[0]):
        Ns = st[5, r] if st[5, r] > 1e-9 else 1.0
        xe[r] = st[0, r] - st[2, r] * st[3, r] / Ns
        ye[r] = st[1, r] - st[2, r] * st[4, r] / Ns


@njit(**_JIT)
def _at_stop(c, t, n, pad, stop, x0, y0, sin, cos, st, ok, fail, opl, xe, ye):
    """Trace rays of one lens to the plane of the stop vertex."""
    _launch(x0, y0, sin, cos, st, ok, fail, opl)
    n0 = 1.0
    for k in range(stop):
        if not pad[k]:
            _refract(c[k], t[k], n0, n[k], st, ok, fail, opl)
            n0 = n[k]
    _to_plane(st, xe, ye)


@njit(**_JIT)
def _bounded(v):
    """``v`` clamped to the aiming bound; NaN becomes 0."""
    if v != v:
        return 0.0
    return min(max(v, -AIM_BOUND), AIM_BOUND)


@njit(**_JIT)
def _aim(c, t, n, pad, stop, sin, cos, px, py, r_stop, iters, x0, y0):
    """`aim.aim` for one lens: diagonal Newton with one-sided differences, at most ``iters`` steps; fills ``x0``
    and ``y0`` (R,)."""
    R = px.shape[0]
    st, ok, fail, opl = np.empty((6, R)), np.empty(R, np.bool_), np.empty(R), np.empty(R)
    xs, ys, xa, ya, xb, yb, xp, yp = (np.empty(R), np.empty(R), np.empty(R), np.empty(R),
                                      np.empty(R), np.empty(R), np.empty(R), np.empty(R))  # fmt: skip
    h = 1e-2 * max(r_stop, 1e-3)
    xp[:] = 0.0
    yp[:] = 0.0
    _at_stop(c, t, n, pad, stop, xp, yp, sin, cos, st, ok, fail, opl, xa, ya)
    yp[:] = h
    _at_stop(c, t, n, pad, stop, xp, yp, sin, cos, st, ok, fail, opl, xb, yb)
    for r in range(R):
        j = (yb[r] - ya[r]) / h
        if not abs(j) > 1e-6:
            j = 1.0
        x0[r], y0[r] = _bounded(px[r] * r_stop / j), _bounded((py[r] * r_stop - ya[r]) / j)
    tol = AIM_TOL * r_stop
    for _ in range(iters):
        _at_stop(c, t, n, pad, stop, x0, y0, sin, cos, st, ok, fail, opl, xs, ys)
        worst = 0.0
        for r in range(R):
            e = max(abs(xs[r] - px[r] * r_stop), abs(ys[r] - py[r] * r_stop))
            worst = max(worst, e if e == e else INF)
        if worst <= tol:
            break
        for r in range(R):
            xp[r], yp[r] = x0[r] + h, y0[r] + h
        _at_stop(c, t, n, pad, stop, xp, y0, sin, cos, st, ok, fail, opl, xa, ya)
        _at_stop(c, t, n, pad, stop, x0, yp, sin, cos, st, ok, fail, opl, xb, yb)
        for r in range(R):
            dx, dy = (xa[r] - xs[r]) / h, (yb[r] - ys[r]) / h
            if not abs(dx) > 1e-6:
                dx = 1.0
            if not abs(dy) > 1e-6:
                dy = 1.0
            x0[r] = _bounded(x0[r] - (xs[r] - px[r] * r_stop) / dx)
            y0[r] = _bounded(y0[r] - (ys[r] - py[r] * r_stop) / dy)


@njit(**_JIT)
def aim_batch(c, t, n, pad, stop, theta, px, py, r_stop, iters):
    """Entrance coordinates ``(x0, y0)`` (B, R); arguments as `aim.aim`."""
    x0, y0 = np.empty(theta.shape), np.empty(theta.shape)
    for b in range(theta.shape[0]):
        _aim(c[b], t[b], n[b], pad[b], stop, np.sin(theta[b]), np.cos(theta[b]), px[b], py[b], r_stop[b], iters,
             x0[b], y0[b])  # fmt: skip
    return x0, y0


@njit(**_JIT)
def stop_radius_batch(c, t, n, pad, stop, y0):
    """|y| (B,) in the stop plane of the on-axis marginal rays at heights ``y0`` (B,)."""
    out = np.empty(y0.shape[0])
    st, ok, fail, opl = np.empty((6, 1)), np.empty(1, np.bool_), np.empty(1), np.empty(1)
    zero, one, x, y = np.zeros(1), np.ones(1), np.empty(1), np.empty(1)
    for b in range(y0.shape[0]):
        _at_stop(c[b], t[b], n[b], pad[b], stop, zero, y0[b : b + 1], zero, one, st, ok, fail, opl, x, y)
        out[b] = abs(y[0])
    return out


@njit(**_JIT)
def _passes(c, t, n, pad, x0, y0, sin, cos):
    """Whether every ray of one lens reaches the image."""
    R = x0.shape[0]
    st, ok, fail, opl = np.empty((6, R)), np.empty(R, np.bool_), np.empty(R), np.empty(R)
    xe, ye = np.empty(R), np.empty(R)
    _launch(x0, y0, sin, cos, st, ok, fail, opl)
    n0 = 1.0
    for k in range(c.shape[0]):
        if not pad[k]:
            _refract(c[k], t[k], n0, n[k], st, ok, fail, opl)
            n0 = n[k]
    _to_plane(st, xe, ye)
    for r in range(R):
        if not (ok[r] and st[5, r] > 1e-9 and abs(xe[r]) < INF and abs(ye[r]) < INF):
            return False
    return True


@njit(**_JIT)
def vignette_batch(c, t, n, pad, stop, half, frac, r_stop, grid, n_rim, iters):
    """Per-field pupil scale (B, F): the first entry of the descending ``grid`` at which the whole rim passes, else 0.

    The torch version traces every scale; here a field stops at its first passing one.
    """
    B, F = c.shape[0], frac.shape[0]
    out = np.zeros((B, F))
    ux, uy = np.empty(n_rim), np.empty(n_rim)
    for j in range(n_rim):
        a = 2.0 * math.pi * j / n_rim
        ux[j], uy[j] = math.cos(a), math.sin(a)
    x0, y0, sin, cos = np.empty(n_rim), np.empty(n_rim), np.empty(n_rim), np.empty(n_rim)
    for b in range(B):
        for f in range(F):
            if f == 0 and frac[0] == 0.0:  # the axis always uses the full pupil
                out[b, f] = 1.0
                continue
            sin[:] = math.sin(half[b] * frac[f])
            cos[:] = math.cos(half[b] * frac[f])
            for v in grid:
                _aim(c[b], t[b], n[b], pad[b], stop, sin, cos, v * ux, v * uy, r_stop[b], iters, x0, y0)
                if _passes(c[b], t[b], n[b], pad[b], x0, y0, sin, cos):
                    out[b, f] = v
                    break
    return out


@njit(**_JIT)
def trace_batch(c, t, n, pad, x0, y0, theta, ray_w, keep):
    """Polychromatic trace of the same entrance rays through every wavelength.

    Args:
        c, t: (B, S) curvatures, gaps; n: (B, W, S) indices; pad: (B, S) bool.
        x0, y0, theta: (B, R) entrance rays.
        ray_w: (B, R) weight of each ray's height in the clear aperture.
        keep: also return the state in front of every surface, for `trace_adjoint`.

    Returns:
        ``(out, ok, n_img, ca, arg, states)``: ``out`` (7, B, W, R) = x, y, L, M, N, fail, opl; ``ok`` (B, W, R);
        ``n_img`` (B, W); clear aperture ``ca`` (B, S), 0 at PAD, and the flat (wavelength, ray) index ``arg`` that
        sets it; ``states`` (B, W, S, 6, R) and the ``ok`` flags in front of each surface (empty unless ``keep``).
    """
    B, W, S = n.shape
    R = x0.shape[1]
    out, oks, n_img = np.empty((7, B, W, R)), np.empty((B, W, R), np.bool_), np.ones((B, W))
    ca, arg = np.zeros((B, S)), np.full((B, S), -1, np.int64)
    m = int((~pad).sum(1).max()) if keep and B > 0 else 0
    states = np.empty((B if keep else 0, W, m, 6, R))
    okin = np.empty((B if keep else 0, W, m, R), np.bool_)
    st, xe, ye = np.empty((6, R)), np.empty(R), np.empty(R)
    for b in range(B):
        sin, cos = np.sin(theta[b]), np.cos(theta[b])
        for w in range(W):
            ok, fail, opl = oks[b, w], out[5, b, w], out[6, b, w]
            _launch(x0[b], y0[b], sin, cos, st, ok, fail, opl)
            n0, i = 1.0, 0
            for k in range(S):
                if pad[b, k]:
                    continue
                if keep:
                    states[b, w, i], okin[b, w, i] = st, ok
                    i += 1
                _refract(c[b, k], t[b, k], n0, n[b, w, k], st, ok, fail, opl)
                n0 = n[b, w, k]
                top, at = ca[b, k], arg[b, k]
                for r in range(R):
                    v = math.sqrt(st[0, r] * st[0, r] + st[1, r] * st[1, r] + 1e-24) * ray_w[b, r]
                    if v > top:
                        top, at = v, w * R + r
                ca[b, k], arg[b, k] = top, at
            _to_plane(st, xe, ye)
            for r in range(R):
                N = st[5, r]
                fwd = N > 1e-9
                fail[r] += 1e-3 - N if N < 1e-3 else 0.0
                opl[r] -= n0 * st[2, r] / (N if fwd else 1.0)
                ok[r] = ok[r] and fwd and abs(xe[r]) < INF and abs(ye[r]) < INF
                out[0, b, w, r], out[1, b, w, r] = xe[r], ye[r]
                out[2, b, w, r], out[3, b, w, r], out[4, b, w, r] = st[3, r], st[4, r], N
            n_img[b, w] = n0
    return out, oks, n_img, ca, arg, states, okin


@njit(**_JIT)
def _refract_adjoint(c, t, n0, n1, st, okin, a, a_opl, a_fail):
    """Reverse of `_refract`. ``st`` (6, R) is the state in front of the surface, ``a`` (6, R) the adjoint of the state
    behind it, replaced by the adjoint of ``st``; returns the adjoints of ``(c, t, n0, n1)``."""
    x, y, z, L, M, N = st[0], st[1], st[2], st[3], st[4], st[5]
    ax, ay, az, aL, aM, aN = a[0], a[1], a[2], a[3], a[4], a[5]
    mu = n0 / n1
    gc = gt = g0 = gmu = 0.0
    for r in range(x.shape[0]):
        # forward values
        xr, yr, zr, Lr, Mr, Nr = x[r], y[r], z[r], L[r], M[r], N[r]
        rr, p = xr * xr + yr * yr + zr * zr, xr * Lr + yr * Mr + zr * Nr
        F, G = c * rr - 2.0 * zr, Nr - c * p
        disc = G * G - c * F
        q = math.sqrt(disc if disc > TINY else TINY)
        den = G + q
        good = abs(den) > 1e-12
        den = den if good else 1.0
        s = F / den
        x1, y1, z1 = xr + s * Lr, yr + s * Mr, zr + s * Nr
        nx, ny, nz = -c * x1, -c * y1, 1.0 - c * z1
        ci = Lr * nx + Mr * ny + Nr * nz
        k = 1.0 - mu * mu * (1.0 - ci * ci)
        sk = math.sqrt(k if k > TINY else TINY)
        sg = 1.0 if ci >= 0.0 else -1.0
        g = sk * sg - mu * ci
        take = bool(okin[r]) & (disc >= 0.0) & good & (k >= 0.0) & (abs(x1) < INF) & (abs(y1) < INF)
        # a frozen ray passes its adjoint through; only its failure margin depends on this surface
        on = 1.0 if take else 0.0
        off = 1.0 - on
        a1, a2, a3 = on * aL[r], on * aM[r], on * aN[r]
        gt -= az[r]
        # refraction
        ag = a1 * nx + a2 * ny + a3 * nz
        ak = (0.5 * ag * sg / sk if k > TINY else 0.0) - (a_fail[r] if k < 0.0 else 0.0)
        aci = 2.0 * mu * mu * ci * ak - mu * ag
        gm = a1 * Lr + a2 * Mr + a3 * Nr - ag * ci - 2.0 * mu * (1.0 - ci * ci) * ak
        anx, any_, anz = g * a1 + aci * Lr, g * a2 + aci * Mr, g * a3 + aci * Nr
        bL, bM, bN = mu * a1 + aci * nx, mu * a2 + aci * ny, mu * a3 + aci * nz
        # normal and intersection point
        dc = -(x1 * anx + y1 * any_ + z1 * anz)
        b1, b2, b3 = on * ax[r] - c * anx, on * ay[r] - c * any_, on * az[r] - c * anz
        as_ = b1 * Lr + b2 * Mr + b3 * Nr + on * a_opl[r] * n0
        bL += s * b1
        bM += s * b2
        bN += s * b3
        # path length
        aF = as_ / den
        ad = -aF * s if good else 0.0
        aD = (0.5 * ad / q if disc > TINY else 0.0) - (a_fail[r] if disc < 0.0 else 0.0)
        aG = ad + 2.0 * G * aD
        aF -= c * aD
        dc += rr * aF - F * aD - p * aG
        b1 += 2.0 * c * xr * aF - c * Lr * aG
        b2 += 2.0 * c * yr * aF - c * Mr * aG
        b3 += (2.0 * c * zr - 2.0) * aF - c * Nr * aG
        bL -= c * xr * aG
        bM -= c * yr * aG
        bN += (1.0 - c * zr) * aG
        # a ray whose reverse pass overflows contributes nothing
        tot = abs(b1) + abs(b2) + abs(b3) + abs(bL) + abs(bM) + abs(bN) + abs(dc) + abs(gm)
        fin = tot < 1e150
        ax[r] = off * ax[r] + (b1 if fin else 0.0)
        ay[r] = off * ay[r] + (b2 if fin else 0.0)
        az[r] = off * az[r] + (b3 if fin else 0.0)
        aL[r] = off * aL[r] + (bL if fin else 0.0)
        aM[r] = off * aM[r] + (bM if fin else 0.0)
        aN[r] = off * aN[r] + (bN if fin else 0.0)
        gc += dc if fin else 0.0
        gmu += gm if fin else 0.0
        g0 += on * a_opl[r] * s if fin else 0.0
    return gc, gt, g0 + gmu / n1, -gmu * mu / n1


@njit(**_JIT)
def trace_adjoint(c, t, n, pad, n_img, ray_w, arg, states, okin, out, a_out, a_ca):
    """Reverse of `trace_batch`: gradients ``(gc (B, S), gt (B, S), gn (B, W, S))``.

    ``a_out`` (7, B, W, R) and ``a_ca`` (B, S) are the adjoints of ``out`` and ``ca``; the entrance rays are constants.
    """
    B, W, S = n.shape
    R = ray_w.shape[1]
    gc, gt, gn = np.zeros((B, S)), np.zeros((B, S)), np.zeros((B, W, S))
    a, behind = np.empty((6, R)), np.empty((6, R))
    st, ok, fail, opl = np.empty((6, R)), np.empty(R, np.bool_), np.empty(R), np.empty(R)
    real = np.empty(S, np.int64)
    for b in range(B):
        m = 0
        for k in range(S):
            if not pad[b, k]:
                real[m] = k
                m += 1
        if m == 0:
            continue
        for w in range(W):
            a_fail, a_opl = a_out[5, b, w], a_out[6, b, w]
            # state behind the last surface: only z is not an output
            k = real[m - 1]
            n0 = n[b, w, real[m - 2]] if m > 1 else 1.0
            st[:] = states[b, w, m - 1]
            ok[:] = okin[b, w, m - 1]
            fail[:] = 0.0
            opl[:] = 0.0
            _refract(c[b, k], t[b, k], n0, n[b, w, k], st, ok, fail, opl)
            gi = 0.0
            for r in range(R):
                x_, y_, op = a_out[0, b, w, r], a_out[1, b, w, r], a_opl[r]
                z, L, M, N = st[2, r], st[3, r], st[4, r], st[5, r]
                fwd = N > 1e-9
                iN = 1.0 / (N if fwd else 1.0)
                e = (x_ * L + y_ * M + op * n_img[b, w]) * iN
                a[0, r], a[1, r], a[2, r] = x_, y_, -e
                a[3, r] = a_out[2, b, w, r] - x_ * z * iN
                a[4, r] = a_out[3, b, w, r] - y_ * z * iN
                a[5, r] = a_out[4, b, w, r] + (e * z * iN if fwd else 0.0) - (a_fail[r] if N < 1e-3 else 0.0)
                gi -= op * z * iN
            gn[b, w, k] += gi
            for i in range(m - 1, -1, -1):
                k = real[i]
                at = arg[b, k]
                if at >= 0 and at // R == w and a_ca[b, k] != 0.0:  # the ray that sets the clear aperture
                    r = at - w * R
                    src = behind if i < m - 1 else st
                    h = math.sqrt(src[0, r] * src[0, r] + src[1, r] * src[1, r] + 1e-24)
                    a[0, r] += a_ca[b, k] * ray_w[b, r] * src[0, r] / h
                    a[1, r] += a_ca[b, k] * ray_w[b, r] * src[1, r] / h
                n0 = n[b, w, real[i - 1]] if i > 0 else 1.0
                d = _refract_adjoint(c[b, k], t[b, k], n0, n[b, w, k], states[b, w, i], okin[b, w, i], a, a_opl, a_fail)
                gc[b, k] += d[0]
                gt[b, k] += d[1]
                if i > 0:
                    gn[b, w, real[i - 1]] += d[2]
                gn[b, w, k] += d[3]
                behind[:] = states[b, w, i]
    return gc, gt, gn


@njit(**_JIT)
def paraxial_trace(c, t, n, pad, y0, u0):
    """`paraxial._trace_impl`: heights (B, S), final slope (B,), height at the last real surface (B,)."""
    B, S = c.shape
    ys, u_end, y_last = np.empty((B, S)), np.empty(B), np.empty(B)
    for b in range(B):
        y, u, n0, yl = y0[b], u0[b], 1.0, y0[b]
        for k in range(S):
            ys[b, k] = y
            if not pad[b, k]:
                u = (n0 * u - y * c[b, k] * (n[b, k] - n0)) / n[b, k]
                yl = y
                y += u * t[b, k]
                n0 = n[b, k]
        u_end[b], y_last[b] = u, yl
    return ys, u_end, y_last


@njit(**_JIT)
def paraxial_adjoint(c, t, n, pad, y0, u0, a_ys, a_u, a_last):
    """Reverse of `paraxial_trace`: gradients ``(gc, gt, gn, gy0, gu0)``."""
    B, S = c.shape
    gc, gt, gn, gy, gu = np.zeros((B, S)), np.zeros((B, S)), np.zeros((B, S)), np.empty(B), np.empty(B)
    ys, us, ns = np.empty(S), np.empty(S), np.empty(S)
    for b in range(B):
        y, u, n0, last, prev = y0[b], u0[b], 1.0, -1, -1
        for k in range(S):
            ys[k], us[k], ns[k] = y, u, n0
            if not pad[b, k]:
                u = (n0 * u - y * c[b, k] * (n[b, k] - n0)) / n[b, k]
                y += u * t[b, k]
                n0, last = n[b, k], k
        ay, au = 0.0, a_u[b]
        for k in range(S - 1, -1, -1):
            if pad[b, k]:
                ay += a_ys[b, k]
                continue
            n1, n0, y, u, ck = n[b, k], ns[k], ys[k], us[k], c[b, k]
            u1 = (n0 * u - y * ck * (n1 - n0)) / n1
            gt[b, k] = ay * u1
            v = (au + ay * t[b, k]) / n1
            gc[b, k] = -v * y * (n1 - n0)
            gn[b, k] -= v * (y * ck + u1)
            prev = k - 1
            while prev >= 0 and pad[b, prev]:
                prev -= 1
            if prev >= 0:
                gn[b, prev] += v * (u + y * ck)
            ay += a_ys[b, k] - v * ck * (n1 - n0) + (a_last[b] if k == last else 0.0)
            au = v * n0
        gy[b], gu[b] = ay + (a_last[b] if last < 0 else 0.0), au
    return gc, gt, gn, gy, gu
