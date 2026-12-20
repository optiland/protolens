"""Test setup: eager tracer, and the release bundle from the weights cache when it is there."""

from __future__ import annotations

import os

# eager tracer in tests: compiling the unrolled loops costs minutes
os.environ.setdefault("PROTOLENS_COMPILE", "0")

from protolens import _weights  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: minutes on a CPU (deselect with -m 'not slow')")


_BUNDLE = _weights.cache_dir()
if (_BUNDLE / "SHA256SUMS").exists():
    os.environ.setdefault("PROTOLENS_TEST_BUNDLE", str(_BUNDLE))
