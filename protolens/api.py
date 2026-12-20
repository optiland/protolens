"""Public inference API: ``protolens.design(fno, hfov, efl, ...) -> list[Candidate]``.

This is the contract ``optiland.design.starting_points()`` calls (``__optiland_contract__``). Candidates are valid,
ranked best first and diverse; each carries an optiland `Optic` built under the caller's active optiland backend.
"""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__optiland_contract__ = 1

DOMAIN = {"fno": (0.95, 16.0), "hfov": (2.0, 80.0), "n_elements": (1, 18)}
EFFORTS = ("auto", "fast", "standard")
METRIC_KEYS = (
    "rms_spot_um",
    "rms_wfe_waves",
    "strehl_est",
    "efl_mm",
    "fno",
    "ttl_mm",
    "bfd_mm",
    "max_distortion_pct",
)
FLAG_KEYS = ("valid", "out_of_domain", "near_known_design", "constraint_violated")

log = logging.getLogger("protolens")


class StartingPointError(RuntimeError):
    """No valid design for the request (message names the request, the domain box and the failing constraint)."""


@dataclass
class Candidate:
    """One starting point.

    Attributes:
        optic: optiland `Optic` scaled to the requested EFL, catalog glasses (see `protolens.io.export`).
        metrics: `METRIC_KEYS` at the requested EFL: ``rms_spot_um`` (worst field, polychromatic, optiland spot
            diagram), ``rms_wfe_waves`` (worst field, polychromatic RMS wavefront error, waves), ``strehl_est``
            (Marechal estimate from it), ``efl_mm``, ``fno``, ``ttl_mm`` (first surface to image), ``bfd_mm`` (last
            surface to image), ``max_distortion_pct`` (largest |f tan(theta) distortion| at 0.7 and 1.0 field).
        flags: `FLAG_KEYS` booleans.
        n_elements: number of glass elements (a cemented doublet counts 2).
        glasses: catalog glass names, front to back.
    """

    optic: Any
    metrics: dict[str, float]
    flags: dict[str, bool]
    n_elements: int
    glasses: list[str] = field(default_factory=list)


_BUNDLE = None


def _load_bundle():
    """The release bundle (cached per process); see `protolens._weights`."""
    global _BUNDLE
    from protolens import _weights
    from protolens.hub import load_bundle

    d = _weights.bundle_dir()
    if _BUNDLE is None or str(_BUNDLE.path) != str(d):
        _BUNDLE = load_bundle(d)
    return _BUNDLE


def optiland_catalogs() -> set[str]:
    """Lower-case glass catalog names in optiland's material database."""
    import csv
    from importlib import resources

    path = resources.files("optiland.database").joinpath("catalog_nk.csv")
    out = set()
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            parts = r["filename"].split("/")
            if r["group"].lower() == "glass" and len(parts) == 3:
                out.add(parts[1].lower())
    return out


@contextlib.contextmanager
def _compile_opt_in():
    """``torch.compile`` of the tracer only when ``PROTOLENS_COMPILE=1`` (off by default in the public API)."""
    old = os.environ.get("PROTOLENS_COMPILE")
    if old != "1":
        os.environ["PROTOLENS_COMPILE"] = "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("PROTOLENS_COMPILE", None)
        else:
            os.environ["PROTOLENS_COMPILE"] = old


def _box() -> str:
    f, h, e = DOMAIN["fno"], DOMAIN["hfov"], DOMAIN["n_elements"]
    return f"F/{f[0]:g}-{f[1]:g}, HFOV {h[0]:g}-{h[1]:g} deg, {e[0]}-{e[1]} elements"


def _elements(n_elements: int | tuple[int, int] | None) -> tuple[int, int] | None:
    if n_elements is None:
        return None
    lo, hi = (n_elements, n_elements) if isinstance(n_elements, int) else (int(n_elements[0]), int(n_elements[1]))
    if lo < 1 or hi < lo:
        raise ValueError(f"n_elements must be a positive int or a (lo, hi) range with lo <= hi, got {n_elements!r}")
    return lo, hi


def _catalogs(catalogs: Sequence[str] | None, have: set[str]) -> list[str] | None:
    if catalogs is None:
        return None
    if isinstance(catalogs, str):
        catalogs = [catalogs]
    want = [str(c).lower() for c in catalogs]
    known = optiland_catalogs()
    unknown = sorted(set(want) - known)
    if unknown:
        raise ValueError(f"unknown glass catalog(s) {unknown}; optiland has {sorted(known)}")
    use = sorted(set(want) & have)
    if not use:
        raise ValueError(
            f"no glass available from catalogs {sorted(set(want))}; protolens glasses come from {sorted(have)}"
        )
    return use


def design(
    fno: float,
    hfov: float,
    efl: float,
    *,
    n: int = 8,
    n_elements: int | tuple[int, int] | None = None,
    max_ttl: float | None = None,
    min_bfd: float | None = None,
    catalogs: Sequence[str] | None = None,
    effort: Literal["auto", "fast", "standard"] = "auto",
    seed: int | None = None,
    device: str | None = None,
) -> list[Candidate]:
    """Generate up to ``n`` valid, diverse lens starting points, ranked best first.

    Args:
        fno: image-space F/#.
        hfov: half field of view, degrees.
        efl: effective focal length, mm (designs are generated at EFL = 1 and scaled).
        n: number of candidates wanted; fewer are returned when not enough pass (with a warning).
        n_elements: exact element count or an inclusive (lo, hi) range.
        max_ttl: largest total track (first surface to image), mm.
        min_bfd: smallest back focal distance (last surface to image), mm.
        catalogs: optiland catalog names (e.g. ``["schott", "ohara"]``) that glasses may come from.
        effort: ``"fast"`` (short polish, no LM), ``"standard"`` (longer polish, LM on the best design per pass) or
            ``"auto"`` (= standard). ``PROTOLENS_LM_TOP=k`` overrides the LM count for either tier.
        seed: same seed + device + versions gives identical results; None draws a random seed.
        device: torch device for sampling (default CPU). Polish runs on the CPU unless ``PROTOLENS_COMPILE=1``.
            The call uses one torch thread and restores the caller's thread count.

    Returns:
        list of `Candidate`, best first.

    Raises:
        ValueError: invalid argument, unknown catalog name, or an empty glass set.
        StartingPointError: no valid candidate.
        RuntimeError: weights unavailable (offline without cache); the message names ``protolens download``.
    """
    from protolens.io.export import build_optic, lens_spec, numpy64, optic_metrics, pupil_scales
    from protolens.pipeline.infer import Request, installed, run, threads

    if not (fno > 0 and 0 < hfov < 90 and efl > 0):
        raise ValueError(f"need fno > 0, 0 < hfov < 90 deg and efl > 0, got fno={fno}, hfov={hfov}, efl={efl}")
    if int(n) < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}, got {effort!r}")
    for name, v in (("max_ttl", max_ttl), ("min_bfd", min_bfd)):
        if v is not None and not v > 0:
            raise ValueError(f"{name} must be > 0 mm, got {v}")
    nel = _elements(n_elements)
    dev = device or "cpu"
    if effort == "auto":
        effort = "standard"
        log.info(
            "protolens.design: effort 'auto' -> '%s' (sampling on %s, polish on %s)",
            effort,
            dev,
            "the same device" if os.environ.get("PROTOLENS_COMPILE") == "1" else "cpu",
        )
    seed = secrets.randbits(31) if seed is None else int(seed)

    (f0, f1), (h0, h1), (e0, e1) = DOMAIN["fno"], DOMAIN["hfov"], DOMAIN["n_elements"]
    ood = not (f0 <= fno <= f1 and h0 <= hfov <= h1) or (nel is not None and (nel[0] < e0 or nel[1] > e1))
    if ood:
        warnings.warn(f"request outside the training domain ({_box()}); trying anyway", UserWarning, stacklevel=2)

    b = _load_bundle()
    cats = _catalogs(catalogs, b.glassmap.catalogs)
    req = Request(float(fno), float(hfov), float(efl), int(n), nel, max_ttl, min_bfd, effort, seed, str(dev))
    with threads(), _compile_opt_in(), installed(b, cats) as gm:
        res = run(req, b)
        if len(res.tok) == 0:
            raise StartingPointError(_failure(req, res.stats))
        out = []
        import optiland.backend as be

        user_np64 = be.get_backend() == "numpy" and int(be.get_precision()) == 64
        vy = pupil_scales(res.tok, res.x, (fno, hfov), res.stop, b.stats, b.cfg)
        for i in range(len(res.tok)):
            # x is canonical: its image distance is already the polished best focus (refocus=False)
            spec = lens_spec(res.tok[i], res.x[i], (fno, hfov), res.stop, b.stats, b.cfg, gm, efl, True, False, vy[i])
            glasses = [mt[1] for mt in spec.material if mt != "air" and mt[0] == "catalog"]
            try:
                with numpy64():
                    o64 = build_optic(spec)
                    m = optic_metrics(o64, hfov)
                optic = o64 if user_np64 else build_optic(spec)
            except Exception as e:  # noqa: BLE001 - e.g. a catalog glass whose tabulated data optiland cannot interpolate
                log.warning("protolens.design: dropped a candidate that optiland cannot analyse (%s: %s); glasses %s",
                            type(e).__name__, e, glasses)  # fmt: skip
                continue
            m["rms_wfe_waves"] = float(res.wfe[i])
            m["strehl_est"] = float(res.strehl[i])
            metrics = {k: float(m[k]) for k in METRIC_KEYS}
            viol = (min_bfd is not None and metrics["bfd_mm"] < min_bfd) or (
                max_ttl is not None and metrics["ttl_mm"] > max_ttl
            )
            flags = {"valid": True, "out_of_domain": ood, "near_known_design": False, "constraint_violated": viol}
            out.append(Candidate(optic, metrics, flags, len(glasses), glasses))
    if not out:
        raise StartingPointError(f"{_failure(req, res.stats)} None of the returned designs could be analysed.")
    if len(out) < n:
        warnings.warn(f"protolens.design: {len(out)} of {n} candidates passed; {_worst(res.stats)}", stacklevel=2)
    return out


def _sum(stats: dict, key: str) -> int:
    return sum(r.get(key, 0) for r in stats.get("rounds", []))


def _worst(stats: dict) -> str:
    fails = {k: _sum(stats, k) for k in ("fail_bfd", "fail_ttl", "fail_n_elements", "near_duplicate")}
    k, v = max(fails.items(), key=lambda kv: kv[1])
    names = {"fail_bfd": "min_bfd", "fail_ttl": "max_ttl", "fail_n_elements": "n_elements"}
    if v == 0:
        return f"{_sum(stats, 'valid')} of {_sum(stats, 'sampled')} sampled designs were valid"
    return f"most failed constraint: {names.get(k, k)} ({v} designs)"


def _failure(req, stats: dict) -> str:
    cons = {k: v for k, v in (("n_elements", req.n_elements), ("max_ttl", req.max_ttl), ("min_bfd", req.min_bfd)) if v}
    return (
        f"no valid design for F/{req.fno:g}, HFOV {req.hfov:g} deg, EFL {req.efl:g} mm"
        + (f", constraints {cons}" if cons else "")
        + f" (effort {req.effort}, seed {req.seed}); {_worst(stats)}. Training domain: {_box()}."
    )
