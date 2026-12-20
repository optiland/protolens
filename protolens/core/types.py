"""Core data types: raw ingested lens, canonical stop-aligned sequence, token ids."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

PAD, AIR, GLASS = 0, 1, 2
REAL, SYNTHETIC = "real", "synthetic"  # corpus source labels


@dataclass
class RawLens:
    """One lens as read from an optiland JSON (fp64, mm, object at infinity).

    Arrays have shape (S,), S = real surfaces (object and image excluded). Entry k describes surface k:
    ``c[k]`` curvature (1/mm), ``t[k]`` gap after it (mm; the last is the image distance), ``n_*[k]`` index of the
    medium after it at the d, F, C wavelengths (``n_F == n_C == n_d`` for an ideal material).
    """

    uid: str
    source: str
    file: str
    c: np.ndarray
    t: np.ndarray
    n_d: np.ndarray
    n_F: np.ndarray
    n_C: np.ndarray
    ginv: np.ndarray  # (S,) 1/Vd: published Abbe number for AbbeMaterial, (nF - nC)/(nd - 1) otherwise, 0 for air/ideal
    stop: int
    epd: float
    hfov: float
    asphere: np.ndarray  # (S,) bool: conic or higher-order terms dropped by sphericalization
    mirror: bool
    efl_opt_d: float  # optiland paraxial EFL with the primary wavelength set to d (mm)
    meta: dict[str, Any] = field(default_factory=dict)  # per-lens columns of the input index
