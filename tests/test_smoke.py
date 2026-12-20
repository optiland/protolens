"""Package surface, command line and glass map from the release bundle (the bundle tests skip without it)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

BUNDLE = Path(os.environ.get("PROTOLENS_TEST_BUNDLE") or "no-bundle")


def test_package_surface():
    import protolens

    assert protolens.__version__.count(".") >= 2
    assert protolens.__optiland_contract__ == 1
    assert callable(protolens.design) and issubclass(protolens.StartingPointError, RuntimeError)


def test_cli_info(capsys):
    from protolens.cli import main

    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "protolens" in out and "optiland/protolens" in out


def test_default_config_is_inference_only():
    from protolens.core.config import load_config

    cfg = load_config()
    assert (cfg.F, cfg.K) == (19, 20) and cfg.n_max == 40 and cfg.glass_catalogs


@pytest.mark.skipif(not BUNDLE.exists(), reason="needs a bundle (PROTOLENS_TEST_BUNDLE)")
def test_bundle_glass_map_snaps_catalog_glasses():
    from protolens.hub import load_bundle

    b = load_bundle(BUNDLE)
    rows = b.glass_rows
    assert len(rows) > 300 and {"schott", "ohara"} <= {r["catalog"] for r in rows}
    nd, vd = np.array([r["nd"] for r in rows]), np.array([r["vd"] for r in rows])
    _, _, nd2, vd2 = b.glassmap.snap(nd, vd)
    assert np.allclose(nd2, nd) and np.allclose(vd2, vd)  # a catalog glass snaps to itself (or an exact duplicate)
    t = b.quality_target(__import__("torch").tensor([[2.8, 20.0]]))
    assert t.shape == (1,) and np.isfinite(float(t[0]))
