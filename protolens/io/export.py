"""Canonical sequence -> optiland `Optic` / JSON, and the metrics reported for an exported lens.

Construction rules (the contract with ``optiland.design``): object at infinity; aperture ``imageFNO`` = requested F/#;
angle fields at 0, 0.7 and 1.0 x HFOV (each with the pupil scale the lens was validated at); wavelengths F, d, C with d
primary; glasses as named catalog materials; the stop surface flagged; the image surface at the polished
(polychromatic best) focus; semi-diameters left to optiland's automatic sizing; iterative ray aiming above 45 deg HFOV.

A lens is first turned into a backend-neutral `LensSpec` (plain floats and names), then built with `build_optic` under
whichever optiland backend is active, so the same spec yields an `Optic` for numpy or torch.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from protolens.core.config import Config, load_config
from protolens.core.encoding import Stats, decode, vd_from_ginv
from protolens.core.types import GLASS, PAD
from protolens.materials.glassmap import GlassMap

FIELD_FRACS = (0.0, 0.7, 1.0)
RAY_AIM_HFOV = 45.0  # deg: iterative ray aiming above this half field of view
SPOT_RINGS = 6  # hexapolar rings of the reported spot size


@dataclass
class LensSpec:
    """Backend-neutral prescription, mm. Lists have one entry per real surface (object and image excluded).

    ``material`` entries: ``"air"``, ``("catalog", name, catalog, nd, vd)`` or ``("abbe", nd, vd)`` (Buchdahl model).
    ``field_vy``: pupil scale per field fraction in `FIELD_FRACS` (1 = full pupil).
    """

    radius: list[float]
    thickness: list[float]
    material: list
    stop: int  # index into the lists
    fno: float
    hfov: float
    field_vy: list[float]
    wavelengths_um: tuple[float, float, float]  # F, d, C


def lens_spec(
    tok: torch.Tensor,
    x: torch.Tensor,
    y: tuple[float, float],
    stop: int,
    st: Stats,
    cfg: Config | None = None,
    gmap: GlassMap | None = None,
    efl_mm: float = 50.0,
    snap: bool = True,
    refocus: bool = True,
    field_vy: list[float] | None = None,
) -> LensSpec:
    """One encoded lens -> `LensSpec` scaled to ``efl_mm``.

    Args:
        tok: (N,) token ids.
        x: (N, 4) encoded lens (EFL = 1).
        y: (F/#, HFOV deg).
        stop: stop slot index.
        st: encoding stats.
        snap: nearest catalog glass (named material); else the (nd, Vd) Buchdahl model.
        refocus: image plane at the polychromatic best focus, where the lens was optimized and scored (False when
            ``x`` is canonical: its image distance already is that focus).
        field_vy: precomputed pupil scales per field (see `pupil_scales`); computed when None.
    """
    cfg = cfg or load_config()
    if gmap is None:
        from protolens.optics.polish import get_ctx

        gmap = get_ctx(cfg)[2]
    c, t, nd, ginv = decode(st, tok[None], x[None])
    c, t, nd, ginv = (a[0].double().cpu().numpy() for a in (c, t, nd, ginv))
    vd = vd_from_ginv(torch.tensor(ginv)).numpy()
    tk = tok.cpu().numpy()
    gl = tk == GLASS
    names: dict[int, tuple[str, str]] = {}
    if snap and gl.any():
        name, cat, _, _ = gmap.snap(nd[gl], vd[gl])
        names = {int(i): (str(a), str(b)) for i, a, b in zip(np.flatnonzero(gl), name, cat, strict=True)}
    names_nv = {i: (float(nd[i]), float(vd[i])) for i in names}
    real = np.flatnonzero(tk != PAD)
    if refocus:
        t = t.copy()
        t[real[-1]] += _focus_shift(tok, x, y, stop, st, cfg, gmap, efl_mm)
    mats: list = []
    for i in real:
        if int(i) in names:
            mats.append(("catalog", *names[int(i)], *names_nv[int(i)]))
        elif tk[i] == GLASS:
            mats.append(("abbe", float(nd[i]), float(vd[i])))
        else:
            mats.append("air")
    wl = cfg.wavelengths_um
    return LensSpec(
        radius=[math.inf if abs(c[i]) < 1e-12 else efl_mm / float(c[i]) for i in real],
        thickness=[float(t[i]) * efl_mm for i in real],
        material=mats,
        stop=int(np.flatnonzero(real == stop)[0]) if stop in real else -1,
        fno=float(y[0]),
        hfov=float(y[1]),
        field_vy=field_vy if field_vy is not None else _pupil_scales(tok, c, t, nd, ginv, y, stop, cfg, FIELD_FRACS),
        wavelengths_um=(wl["F"], wl["d"], wl["C"]),
    )


def _material(m):
    from optiland.materials import Material
    from optiland.materials.abbe import AbbeMaterial

    if m == "air":
        return "air"
    if m[0] == "catalog":
        try:
            return Material(m[1], catalog=m[2])
        except Exception:  # noqa: BLE001 - name not resolvable in this optiland version: (nd, Vd) model
            warnings.warn(f"glass {m[1]} ({m[2]}) not found in optiland's catalog; using its (nd, Vd)", stacklevel=3)
            return AbbeMaterial(m[3], m[4], model="buchdahl")
    return AbbeMaterial(m[1], m[2], model="buchdahl")


def build_optic(spec: LensSpec):
    """`LensSpec` -> optiland `Optic` under the active optiland backend (see the module docstring for the rules)."""
    from optiland.optic import Optic

    o = Optic()
    o.surfaces.add(index=0, thickness=np.inf)
    for k, (r, t, m) in enumerate(zip(spec.radius, spec.thickness, spec.material, strict=True)):
        o.surfaces.add(index=k + 1, radius=r, thickness=t, material=_material(m), is_stop=k == spec.stop)
    o.surfaces.add(index=len(spec.radius) + 1)
    o.set_aperture(aperture_type="imageFNO", value=spec.fno)
    o.fields.set_type("angle")
    for f, v in zip(FIELD_FRACS, spec.field_vy, strict=True):
        o.fields.add(y=float(f * spec.hfov), vy=float(1.0 - v))
    wF, wd, wC = spec.wavelengths_um
    o.wavelengths.add(wF)
    o.wavelengths.add(wd, is_primary=True)
    o.wavelengths.add(wC)
    if spec.hfov > RAY_AIM_HFOV:
        rt = getattr(o, "ray_tracer", None)
        if rt is not None and hasattr(rt, "set_aiming"):
            rt.set_aiming("iterative")
        elif hasattr(o, "set_ray_aiming"):
            o.set_ray_aiming("iterative")
    return o


def to_optic(
    tok: torch.Tensor,
    x: torch.Tensor,
    y: tuple[float, float],
    stop: int,
    st: Stats,
    cfg: Config | None = None,
    gmap: GlassMap | None = None,
    efl_mm: float = 50.0,
    snap: bool = True,
    refocus: bool = True,
):
    """One lens -> optiland `Optic` scaled to ``efl_mm`` (`lens_spec` then `build_optic`; same arguments)."""
    return build_optic(lens_spec(tok, x, y, stop, st, cfg, gmap, efl_mm, snap, refocus))


@contextlib.contextmanager
def numpy64():
    """Run the block under optiland's numpy backend in float64; restores the caller's backend and precision."""
    import optiland.backend as be

    name = be.get_backend()
    prec = int(be.get_precision())
    try:
        be.set_backend("numpy")
        prec_np = int(be.get_precision())
        be.set_precision("float64")
        try:
            yield
        finally:
            be.set_precision(f"float{prec_np}")
    finally:
        be.set_backend(name)
        be.set_precision(f"float{prec}")


def _f(v) -> float:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return float(np.ravel(np.asarray(v, dtype=float))[0])


def spot_rms_um(optic, rings: int = SPOT_RINGS) -> float:
    """Worst-field polychromatic RMS spot radius, um: per field the RMS over F, d, C of optiland's per-wavelength RMS
    radius (`SpotDiagram`, hexapolar, ``rings`` rings, chief-ray reference); then the largest field value."""
    from optiland.analysis import SpotDiagram

    r = SpotDiagram(optic, num_rings=rings).rms_spot_radius()
    per_field = [math.sqrt(sum(_f(w) ** 2 for w in fld) / len(fld)) for fld in r]
    return 1000.0 * max(per_field)


def _z(surface) -> float:
    return _f(surface.geometry.cs.z)


def optic_metrics(optic, hfov: float) -> dict[str, float]:
    """Metrics of an `Optic` built by `build_optic`, from optiland's own analyses (any backend).

    Keys: ``efl_mm`` (paraxial, d line), ``fno`` (EFL / EPD), ``ttl_mm`` (first surface to image), ``bfd_mm`` (last
    surface to image), ``rms_spot_um`` (`spot_rms_um`), ``max_distortion_pct`` (largest |distortion| at the 0.7 and 1.0
    fields, d-line real chief ray height against f tan(theta)).
    """
    efl = _f(optic.paraxial.f2())
    epd = _f(optic.paraxial.EPD())
    s = optic.surfaces.surfaces
    ttl, bfd = _z(s[-1]) - _z(s[1]), _z(s[-1]) - _z(s[-2])
    wd = _f(optic.wavelengths.primary_wavelength.value)
    dist = 0.0
    for fr in (0.7, 1.0):
        th = math.radians(fr * hfov)
        rays = optic.trace_generic(0.0, fr, 0.0, 0.0, wd)
        yi = abs(_f(rays.y))
        ref = abs(efl) * math.tan(th)
        if ref > 0:
            dist = max(dist, abs(100.0 * (yi - ref) / ref))
    return {
        "efl_mm": efl,
        "fno": abs(efl) / epd if epd > 0 else float("nan"),
        "ttl_mm": ttl,
        "bfd_mm": bfd,
        "rms_spot_um": spot_rms_um(optic),
        "max_distortion_pct": dist,
    }


def _focus_shift(tok, x, y, stop, st, cfg, gmap, efl_mm) -> float:
    """Shift of the image plane to the polychromatic best focus, in EFL units (see `losses.evaluate`)."""
    from protolens.optics.polish import evaluate_x

    yy = torch.tensor([[y[0], y[1]]], dtype=x.dtype)
    out = evaluate_x(x[None].cpu(), tok[None].cpu(), yy, stop, cfg, st, gmap, efl_mm)
    return float(out.metrics["focus_shift"][0])


def _pupil_scales(tok, c, t, nd, ginv, y, stop, cfg, fracs) -> list[float]:
    """Pupil scale per field that the lens was validated at (see `protolens.optics.vignette`), 1 where undefined."""
    from protolens.materials.dispersion import index_stack
    from protolens.optics.aim import stop_radius
    from protolens.optics.vignette import vignette_scales

    c, t, nd, ginv = (torch.as_tensor(a)[None] for a in (c, t, nd, ginv))
    pad = (tok.cpu() == PAD)[None]
    n_d = index_stack(tok.cpu()[None], nd, ginv, [cfg.wavelengths_um["d"]])[:, 0]
    fnum = torch.tensor([y[0]], dtype=c.dtype)
    rs = stop_radius(c, t, n_d, pad, stop, 0.5 / fnum)
    half = torch.deg2rad(torch.tensor([y[1]], dtype=c.dtype))
    frac = torch.tensor(fracs, dtype=c.dtype)
    v = vignette_scales(c, t, n_d, pad, stop, fnum, half, frac, rs, cfg.losses.vig_min)[0]
    return [float(a) if a > 0 else 1.0 for a in v]


def pupil_scales(tok: torch.Tensor, x: torch.Tensor, y: tuple[float, float], stop: int, st: Stats, cfg: Config):
    """Batched `lens_spec` pupil scales: ``tok`` (B, N), ``x`` (B, N, 4) -> list of B lists (one per `FIELD_FRACS`)."""
    from protolens.materials.dispersion import index_stack
    from protolens.optics.aim import stop_radius
    from protolens.optics.vignette import vignette_scales

    tok = tok.cpu()
    c, t, nd, ginv = (a.double() for a in decode(st, tok, x.cpu().double()))
    B = len(tok)
    pad = tok == PAD
    n_d = index_stack(tok, nd, ginv, [cfg.wavelengths_um["d"]])[:, 0]
    fnum = torch.full((B,), float(y[0]), dtype=c.dtype)
    rs = stop_radius(c, t, n_d, pad, stop, 0.5 / fnum)
    half = torch.deg2rad(torch.full((B,), float(y[1]), dtype=c.dtype))
    frac = torch.tensor(FIELD_FRACS, dtype=c.dtype)
    v = vignette_scales(c, t, n_d, pad, stop, fnum, half, frac, rs, cfg.losses.vig_min)
    return [[float(a) if a > 0 else 1.0 for a in row] for row in v]


def save_json(optic, path: Path | str) -> None:
    from optiland.fileio import save_optiland_file

    save_optiland_file(optic, str(path))
