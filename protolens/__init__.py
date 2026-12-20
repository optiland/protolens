"""protolens: generative starting points for rotationally symmetric refractive lens design.

Public API: `design` (returns `Candidate` objects with an optiland `Optic`), `StartingPointError`, and
``__optiland_contract__`` (the version of the contract ``optiland.design`` relies on).
"""

from __future__ import annotations

__version__ = "1.0.0"
__optiland_contract__ = 1
__all__ = [
    "Candidate",
    "Design",
    "StartingPointError",
    "__optiland_contract__",
    "__version__",
    "design",
    "infer",
    "summarize",
]


def __getattr__(name: str):
    # torch-heavy imports are deferred until first use
    if name in ("design", "Candidate", "StartingPointError"):
        from protolens import api as _a

        return getattr(_a, name)
    if name in ("infer", "Design", "summarize"):
        from protolens.pipeline import infer as _m

        return getattr(_m, name)
    raise AttributeError(f"module 'protolens' has no attribute {name!r}")
