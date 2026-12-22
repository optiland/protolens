"""Console script: ``protolens design | download | info``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _design(a: argparse.Namespace) -> int:
    import protolens

    try:
        cands = protolens.design(
            a.fno, a.hfov, a.efl, n=a.n, effort=a.effort, seed=a.seed, max_ttl=a.max_ttl, min_bfd=a.min_bfd
        )
    except protolens.StartingPointError as e:
        print(e, file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cands):
        (out / f"design_{i:02d}.json").write_text(json.dumps(c.optic.to_dict(), indent=1))
        m = c.metrics
        print(f"design_{i:02d}.json  spot {m['rms_spot_um']:.1f} um  TTL {m['ttl_mm']:.1f} mm  {c.glasses}")
    print(f"wrote {len(cands)} optiland files to {out}")
    return 0


def _download(a: argparse.Namespace) -> int:
    from protolens import _weights

    try:
        d = _weights.download(a.revision, force=a.force)
    except (RuntimeError, ImportError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"bundle ready at {d}")
    from protolens.optics import native

    print("compiling the CPU kernels (once per installation)", flush=True)
    native.warmup()
    return 0


def _info(_: argparse.Namespace) -> int:
    import torch

    from protolens import __version__, _weights
    from protolens.core.config import home

    print(f"protolens {__version__}  torch {torch.__version__}  cuda {torch.cuda.is_available()}")
    print(f"cache dir {home()}")
    print(f"weights {_weights.REPO_ID} @ {_weights.REVISION}")
    b = _weights.cache_dir()
    print(f"bundle {'present: ' + str(b) if (b / 'SHA256SUMS').exists() else 'not downloaded (protolens download)'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``protolens`` console script."""
    ap = argparse.ArgumentParser(prog="protolens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design", help="write starting points (optiland JSON files) for one specification")
    d.add_argument("--fno", type=float, required=True, help="F-number")
    d.add_argument("--hfov", type=float, required=True, help="half field of view, deg")
    d.add_argument("--efl", type=float, default=50.0, help="effective focal length, mm")
    d.add_argument("--n", type=int, default=8, help="designs returned")
    d.add_argument("--effort", choices=["auto", "fast", "standard"], default="auto")
    d.add_argument("--max-ttl", type=float, default=None, help="largest total track, mm")
    d.add_argument("--min-bfd", type=float, default=None, help="smallest back focal distance, mm")
    d.add_argument("--seed", type=int, default=None)
    d.add_argument("--out", default="designs")
    d.set_defaults(fn=_design)
    dl = sub.add_parser("download", help="download the model weights into the cache and compile the CPU kernels")
    dl.add_argument("--revision", default=None, help="Hugging Face revision (default: the pinned one)")
    dl.add_argument("--force", action="store_true", help="download again")
    dl.set_defaults(fn=_download)
    sub.add_parser("info", help="versions, device, weights cache").set_defaults(fn=_info)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
