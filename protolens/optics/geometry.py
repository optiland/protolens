"""Lens geometry helpers: hexapolar pupil pattern and exact spherical sag."""

from __future__ import annotations

import functools
import math

import torch


@functools.lru_cache(maxsize=64)
def pupil_pattern(rings: int, device: torch.device | str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Hexapolar points in the unit disk (cached; do not modify the result in place).

    Args:
        rings: Rings; ring ``rings`` is the rim.
        device: Device of the result.
        dtype: Dtype of the result.

    Returns:
        ``(px, py)`` each (1 + 3 rings (rings + 1),): the centre (index 0), then ``6 k`` points on ring ``k``.
    """
    px, py = [0.0], [0.0]
    for k in range(1, rings + 1):
        rho = k / rings
        for j in range(6 * k):
            a = 2 * math.pi * j / (6 * k)
            px.append(rho * math.cos(a))
            py.append(rho * math.sin(a))
    return torch.tensor(px, device=device, dtype=dtype), torch.tensor(py, device=device, dtype=dtype)


def sag(c: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Exact spherical sag at height ``h`` (clamped just short of a hemisphere).

    Args:
        c: curvature, 1/length.
        h: height, length.

    Returns:
        The sag, length.
    """
    ch = (c * h).clamp(-0.999, 0.999)
    return c * h * h / (1.0 + torch.sqrt(1.0 - ch * ch))


def field_set(
    fracs: list[float], mid_field: bool, hfov: torch.Tensor, all_fields: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Field fractions and per-lens weights.

    Args:
        fracs: configured field fractions of the half field of view.
        mid_field: add the 0.5 field for wide lenses (HFOV > 40 deg); other lenses give it weight 0. It is left out
            when no lens of the batch is wide, unless ``all_fields``.
        hfov: (B,) half field of view, degrees.

    Returns:
        ``(frac, fw)``: (F,) sorted fractions and (B, F) weights in {0, 1}, both in the dtype of ``hfov``.
    """
    wide = hfov > 40.0
    mid_field = mid_field and 0.5 not in fracs and (all_fields or bool(wide.any()))
    fr = sorted(set(fracs) | ({0.5} if mid_field else set()))
    fw = torch.ones(len(hfov), len(fr), dtype=hfov.dtype, device=hfov.device)
    if mid_field:
        fw[:, fr.index(0.5)] = wide.to(hfov.dtype)
    return torch.tensor(fr, dtype=hfov.dtype, device=hfov.device), fw
