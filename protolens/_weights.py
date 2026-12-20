"""Model weights pin and download: the Hugging Face repo, revision and per-file SHA-256 of the release bundle.

The bundle lives in ``$PROTOLENS_HOME/bundle`` (default: the user cache dir, see `protolens.core.config.home`).
``protolens download`` (or `download`) fetches it; with ``HF_HUB_OFFLINE=1`` only the cache is used.
``PROTOLENS_BUNDLE=<dir>`` points at a local bundle directory instead (development, air-gapped installs).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

REPO_ID = "optiland/protolens"
# Hugging Face commit of the weights bundle
REVISION: str | None = "0c46ad4f2ec66a04c68dac2394c63d6009da241d"
# per-file SHA-256 of that bundle (its SHA256SUMS)
SHA256: dict[str, str] = {
    "model.safetensors": "d8f72c3e0b57096e8a7136ffd3027f2afb1fae0e1601c90d85371994d36a6d2a",
    "model_config.json": "5aeb28b35c7e651e51c6c5551b9894c573bb5ae3585c499e8df3ffcc689b7622",
    "stats.json": "548a169dcc59c5171f006b20c512039b3b655208ce35379be814b928bf68ee6f",
    "glass_table.json": "72b039eb11f7f993743c6f1cabaf3b73e8e82ee4053ebcd322936a4c1f572c95",
    "quality_lookup.json": "9b458b76162230ad3c0b73fbbeb5e20d09c6f940e899a5da7679e2601fc137b4",
    "topology_ar.safetensors": "cfc4687a36e286b4212081fb5de42feeee72bde3484d114b894dd3392584ffe0",
    "neardup.bloom": "4351a23d9c9ab0dbcb38ba6fed65e182400ecb1ae02c663d4547899dfe8c1e77",
    "sampling.json": "34f4290fad0345715e0b369e0935492b7c1acf430e62d5605b2aa7dbfd19e42e",
}

DOWNLOAD_HINT = (
    'run `protolens download` (or python -c "import protolens._weights as w; w.download()") with network access, '
    "or set PROTOLENS_HOME to a directory that holds the bundle, or PROTOLENS_BUNDLE to a bundle directory"
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cache_dir() -> Path:
    """``$PROTOLENS_HOME/bundle`` (or the platform cache dir), where the release bundle is stored."""
    from protolens.core.config import home

    return home() / "bundle"


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes", "on")


def _complete(d: Path) -> bool:
    return (d / "SHA256SUMS").exists() and all((d / f).exists() for f in SHA256)


def verify(d: Path) -> None:
    """Check the pinned per-file SHA-256 (`SHA256`), then the bundle's own ``SHA256SUMS``; raises ``ValueError``."""
    for f, h in SHA256.items():
        if not (d / f).exists() or _sha256(d / f) != h:
            raise ValueError(f"bundle file {f} in {d} is missing or does not match the pinned SHA-256; re-download")
    from protolens.hub import verify as verify_sums

    verify_sums(d)


def download(revision: str | None = None, force: bool = False) -> Path:
    """Fetch the bundle from ``REPO_ID`` at ``revision`` (default `REVISION`) into `cache_dir`; returns the directory.

    Raises:
        RuntimeError: offline (``HF_HUB_OFFLINE=1``) or the download failed; the message says how to fix it.
    """
    d = cache_dir()
    if _complete(d) and not force:
        verify(d)
        return d
    if _offline():
        raise RuntimeError(f"protolens weights are not in the cache ({d}) and HF_HUB_OFFLINE=1: {DOWNLOAD_HINT}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError("downloading the protolens weights needs huggingface_hub: pip install huggingface_hub") from e
    try:
        snapshot_download(
            REPO_ID,
            revision=revision or REVISION,
            local_dir=str(d),
            allow_patterns=[*SHA256, "SHA256SUMS"] if SHA256 else None,
        )
    except Exception as e:  # noqa: BLE001 - network, auth, missing revision: one actionable message
        raise RuntimeError(f"could not download the protolens weights from {REPO_ID}: {e}. {DOWNLOAD_HINT}") from e
    verify(d)
    return d


def bundle_dir() -> Path:
    """Directory of the bundle to load: ``PROTOLENS_BUNDLE``, else the cache (downloaded on first use when online)."""
    env = os.environ.get("PROTOLENS_BUNDLE")
    if env:
        return Path(env)
    d = cache_dir()
    if _complete(d):
        return d
    return download()


def pin_from(d: str | Path) -> str:
    """Python source of the `SHA256` dict for the bundle in ``d`` (every file listed in its ``SHA256SUMS``)."""
    d = Path(d)
    rows = [ln.split(None, 1) for ln in (d / "SHA256SUMS").read_text().splitlines() if ln.strip()]
    body = "".join(f'    "{f.strip()}": "{h}",\n' for h, f in rows)
    return "SHA256: dict[str, str] = {\n" + body + "}\n"
