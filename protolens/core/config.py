"""YAML config loader returning a dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


DEFAULT_PATH = Path(__file__).resolve().parent / "default.yaml"  # shipped with the package


def home() -> Path:
    """User cache directory for downloaded bundles; ``PROTOLENS_HOME`` overrides it."""
    import os

    from platformdirs import user_cache_dir

    return Path(os.environ.get("PROTOLENS_HOME") or user_cache_dir("protolens"))


@dataclass
class Losses:
    phi_min: float = 0.05
    d_max: float = 0.05
    min_ct_glass: float = 0.02
    min_edge: float = 0.01
    min_air: float = 0.005
    pupil_rings: int = 4
    clear_scale: float = 1.0  # polish margin: the clear loss uses minima x this; metrics keep clear_raw at 1.0
    field_fracs: list[float] = field(default_factory=lambda: [0.0, 0.7, 1.0])
    merit: str = "spot"  # spot | wfe | hybrid: what the optimizer minimizes (metrics are always reported)
    efl_ref_mm: float = 50.0  # EFL the wavefront error is quoted at (waves scale with EFL)
    wfe_weights: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.25])  # (F, d, C) spectral weights
    wfe_rings_eval: int = 6  # pupil rings of the evaluation wavefront (training uses ``pupil_rings``)
    vignette: bool = True  # field-dependent pupil scale (no grad): validity needs the rays of the vignetted pupil
    vig_min: float = 0.5  # smallest pupil scale; the grid is 5 values from 1 down to this
    mid_field: bool = True  # add the 0.5 field for HFOV > 40 deg
    dist_map: str = "auto"  # tan | auto: f tan(theta) reference, or f theta above ``dist_hfov_switch``
    dist_hfov_switch: float = 45.0  # deg (data: rectilinear is the best mapping up to ~45 deg, f theta-like above)
    max_ct_ratio: float | None = None  # largest glass centre thickness / clear diameter (None: unconstrained)
    d_max_wide: float = 0.15  # distortion tolerance above the switch (real fisheyes deviate ~10 % from f theta)
    weights: dict[str, float] = field(default_factory=dict)


@dataclass
class Config:
    data_root: str = "data/raw"
    real_dir: str = "real"
    synthetic_dirs: list[str] = field(default_factory=lambda: ["synthetic"])
    processed_dir: str = "data/processed"
    cache_dir: str = "data/cache"
    wavelengths_um: dict[str, float] = field(default_factory=lambda: {"F": 0.4861327, "d": 0.5875618, "C": 0.6562725})
    filter: dict[str, bool] = field(default_factory=dict)
    n_max: int = 32
    F: int = 14
    K: int = 17
    split: dict[str, float] = field(default_factory=dict)
    encoding: dict[str, float] = field(default_factory=dict)
    losses: Losses = field(default_factory=Losses)
    glass_catalogs: list[str] = field(default_factory=list)
    glass_grid: int = 256
    eval: dict[str, Any] = field(default_factory=dict)

    def path(self, p: str) -> Path:
        """Resolve a config path relative to the repo root."""
        q = Path(p)
        return q if q.is_absolute() else (ROOT / q).resolve()

    @property
    def data_dir(self) -> Path:
        return self.path(self.data_root)

    @property
    def out_dir(self) -> Path:
        return self.path(self.processed_dir)

    @property
    def cache(self) -> Path:
        return self.path(self.cache_dir)


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config into `Config`."""
    raw: dict[str, Any] = yaml.safe_load(Path(path or DEFAULT_PATH).read_text())
    raw["losses"] = Losses(**raw.get("losses", {}))
    return Config(**raw)
