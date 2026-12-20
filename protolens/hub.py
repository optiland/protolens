"""Inference bundles: load one from a directory or a Hugging Face repo and verify its checksums.

Bundle format v1.0: ``model.safetensors`` (EMA weights, fp32), ``model_config.json``, ``stats.json``,
``glass_table.json`` (catalog glasses: name, catalog, nd, vd, ginv, nF, nC), ``quality_lookup.json`` (requested
quality per operating point), ``topology_ar.safetensors`` (autoregressive topology prior), ``neardup.bloom`` (Bloom
filter over quantized training designs: membership only), ``sampling.json`` (sampling defaults) and ``SHA256SUMS``.
Inference needs nothing else.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from protolens.core.config import Config, home, load_config
from protolens.core.encoding import Stats
from protolens.materials.glassmap import GlassMap
from protolens.models.flow import FlowDiT

DEFAULT_SAMPLING = {
    "guide": 0.5,  # physics guidance strength of the flow ODE
    "w_q": 1.5,  # classifier-free guidance weight on quality
    "q_level": 0.9,  # requested quality quantile of nearby converged training lenses
    "steps": 8,  # Heun ODE steps
    "mut": 0.0,  # share of topologies receiving a random edit
    "topo": "ar",  # topology prior (the autoregressive prior)
    "ar_frac": 1.0,  # share of topologies drawn from the AR prior when topo == "ar" (1.0: AR only)
    "ar_temp": 0.8,  # softmax temperature of the AR topology prior
}

FILES = (
    "model.safetensors",
    "model_config.json",
    "stats.json",
    "glass_table.json",
    "quality_lookup.json",
    "topology_ar.safetensors",
    "neardup.bloom",
    "sampling.json",
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Bundle:
    """A loaded inference bundle. ``stop`` is the stop slot, ``n_slots`` = F + 1 + K."""

    path: Path
    model_cfg: dict
    cfg: Config
    stats: Stats
    glass_rows: list[dict]
    sampling: dict
    pool: None  # reserved (always None)
    quality: dict  # {"fnum": [...], "hfov": [...], "q_target": [...]} lookup grid
    _glassmap: GlassMap | None = None

    @property
    def stop(self) -> int:
        return int(self.model_cfg["stop"])

    @property
    def glassmap(self) -> GlassMap:
        """Glass penalty / snapping map, built from ``glass_table.json`` on first use."""
        if self._glassmap is None:
            self._glassmap = GlassMap(self.glass_rows, self.stats.g_mu, self.stats.g_sd, grid=self.cfg.glass_grid)
        return self._glassmap

    def load_model(self, dev: str = "cpu") -> FlowDiT:
        """Eval-mode flow network on ``dev`` (weights from safetensors)."""
        from safetensors.torch import load_file

        a = self.model_cfg["arch"]
        m = FlowDiT(**a)
        m.load_state_dict(load_file(str(self.path / "model.safetensors")))
        return m.to(dev).eval().requires_grad_(False)

    def quality_target(self, y: torch.Tensor) -> torch.Tensor:
        """(Q, 2) (F/#, HFOV) -> (Q,) requested standardized quality (nearest grid point of the lookup)."""
        q = self.quality
        fn, hf = np.asarray(q["fnum"], float), np.asarray(q["hfov"], float)
        g = torch.tensor(np.stack([np.log2(fn), hf / 90.0], 1), dtype=torch.float32)
        a = torch.stack([torch.log2(y[:, 0].clamp_min(1e-3)), y[:, 1] / 90.0], -1)
        return torch.tensor(np.asarray(q["q_target"], float), dtype=torch.float32)[torch.cdist(a, g).argmin(1)]

    def neardup(self):
        """Near-duplicate guard (`protolens.pipeline.neardup.NearDup`), or None when the bundle has no filter.

        ``contains(tok, x) -> (B,) bool tensor``; ``tok`` (B, N) long, ``x`` (B, N, 4) encoded slots (EFL = 1).
        """
        from protolens.pipeline.neardup import NearDup

        f = self.path / "neardup.bloom"
        return NearDup.load(f) if f.exists() else None

    def ar_model(self, dev: str = "cpu"):
        """The AR topology prior (None when the bundle has none)."""
        if "ar_arch" not in self.model_cfg:
            return None
        from safetensors.torch import load_file

        from protolens.models.topology_ar import TopologyAR

        m = TopologyAR(self.model_cfg["n_slots"], **self.model_cfg["ar_arch"])
        m.load_state_dict(load_file(str(self.path / "topology_ar.safetensors")))
        return m.to(dev).eval()

    def install(self) -> None:
        """Make this bundle's config, stats and glass map the process-wide polish context."""
        from protolens.optics.polish import set_ctx

        set_ctx(self.cfg, self.stats, self.glassmap)


def verify(path: Path) -> None:
    """Check ``SHA256SUMS``; raises ``ValueError`` on a mismatch or a missing file."""
    for line in (path / "SHA256SUMS").read_text().splitlines():
        h, f = line.split(None, 1)
        f = f.strip()
        if not (path / f).exists() or _sha256(path / f) != h:
            raise ValueError(f"bundle file {f} is missing or does not match SHA256SUMS")


def load_bundle(src: str | Path, revision: str | None = None, check: bool = True) -> Bundle:
    """Load a bundle from a directory or a Hugging Face repo id (``owner/name``; needs ``huggingface_hub``).

    Repo downloads go to ``<cache>/hub`` (see `protolens.core.config.home`) and are verified against SHA256SUMS.
    The returned bundle is not installed; call ``bundle.install()`` (done by `protolens.infer`).
    """
    p = Path(str(src))
    if not p.exists():
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise ImportError("downloading a bundle needs huggingface_hub: pip install huggingface_hub") from e
        p = Path(snapshot_download(str(src), revision=revision, cache_dir=str(home() / "hub")))
    if check:
        verify(p)
    mc = json.loads((p / "model_config.json").read_text())
    glass_rows = json.loads((p / "glass_table.json").read_text())
    quality = json.loads((p / "quality_lookup.json").read_text())
    cfg = load_config()
    cfg.F, cfg.K = int(mc["F"]), int(mc["K"])
    return Bundle(
        p, mc, cfg, Stats.load(p / "stats.json"), glass_rows, json.loads((p / "sampling.json").read_text()), None,
        quality,
    )  # fmt: skip


_DEFAULT: Bundle | None = None


def default_bundle() -> Bundle:
    """The bundle in ``$PROTOLENS_HOME/bundle`` (see `home`); run ``protolens download`` to fetch it."""
    global _DEFAULT
    if _DEFAULT is None:
        path = home() / "bundle"
        if not (path / "SHA256SUMS").exists():
            raise FileNotFoundError("no bundle found: run `protolens download` or pass bundle=<path or repo id>")
        _DEFAULT = load_bundle(path)
    return _DEFAULT
