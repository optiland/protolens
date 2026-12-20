"""Near-duplicate guard: a Bloom filter over quantized canonical designs (membership only, no listing).

A design is ``tok`` (N,) ids and ``x`` (N, 4) encoded slots (EFL = 1). Each real slot is quantized to ``res``
(encoded units) and hashed with the tokens. A design hits when every slot rounds to the same cell, so a single rounding
boundary crossing is a miss: the guard catches copies, not close neighbours (`report` gives the distance view).
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

Tensor = torch.Tensor


def _keys(tok: Tensor, x: Tensor, res: float) -> list[bytes]:
    """(B, N) tok, (B, N, 4) x -> one hashable key per design (PAD slots dropped)."""
    q = torch.round(x / res).to(torch.int32).cpu().numpy()
    t = tok.cpu().numpy().astype(np.int8)
    out = []
    for i in range(len(t)):
        r = t[i] != 0
        out.append(t[i].tobytes() + q[i][r].tobytes())
    return out


class Bloom:
    """Bloom filter with ``m_bits`` bits and ``k`` hashes (default 1.5 MB, FPR ~1e-4 at ~1e5 items)."""

    def __init__(self, m_bits: int = 12_582_912, k: int = 13, res: float = 0.05) -> None:
        self.m, self.k, self.res = m_bits, k, res
        self.bits = np.zeros(m_bits // 8, np.uint8)

    def _idx(self, key: bytes) -> list[int]:
        h = hashlib.blake2b(key, digest_size=16).digest()
        a, b = int.from_bytes(h[:8], "little"), int.from_bytes(h[8:], "little") | 1
        return [(a + i * b) % self.m for i in range(self.k)]

    def add(self, tok: Tensor, x: Tensor) -> None:
        for key in _keys(tok, x, self.res):
            for j in self._idx(key):
                self.bits[j >> 3] |= 1 << (j & 7)

    def contains(self, tok: Tensor, x: Tensor) -> np.ndarray:
        """(B,) bool: True when the design is (probably) in the filter."""
        return np.array(
            [all(self.bits[j >> 3] >> (j & 7) & 1 for j in self._idx(key)) for key in _keys(tok, x, self.res)], bool
        )

    def save(self, path) -> None:
        """Write to ``path`` (str/Path gets ``.npz`` appended by numpy; pass an open binary file to keep the name)."""
        np.savez_compressed(path, bits=self.bits, m=self.m, k=self.k, res=self.res)

    @classmethod
    def load(cls, path) -> Bloom:
        d = np.load(path)
        b = cls(int(d["m"]), int(d["k"]), float(d["res"]))
        b.bits = d["bits"]
        return b


class NearDup(Bloom):
    """`Bloom` with torch-facing ``contains`` (bundle file ``neardup.bloom``, loaded by ``Bundle.neardup()``)."""

    def contains(self, tok: Tensor, x: Tensor) -> Tensor:  # type: ignore[override]
        """(B, N) long tok, (B, N, 4) x (encoded, EFL = 1) -> (B,) bool tensor; True: (probably) a training design."""
        return torch.from_numpy(super().contains(tok, x))

    @classmethod
    def load(cls, path) -> NearDup:
        with np.load(path) as d:
            b = cls(int(d["m"]), int(d["k"]), float(d["res"]))
            b.bits = d["bits"].copy()
        return b
