"""Catalog glass table, validity penalty on the standardized (nd, 1/Vd) plane, and glass snapping."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

Tensor = torch.Tensor
COLUMNS = ("name", "catalog", "nd", "vd", "ginv")


def glass_columns(table) -> dict[str, np.ndarray]:
    """Catalog table -> column arrays ``name``, ``catalog`` (object) and ``nd``, ``vd``, ``ginv`` (float64), each (G,).

    ``table``: a ``pandas.DataFrame``, a list of row dicts, or a mapping of column -> sequence.
    """
    if isinstance(table, list):
        cols = {k: [r[k] for r in table] for k in COLUMNS}
    elif hasattr(table, "to_dict") and hasattr(table, "columns"):  # DataFrame (pandas stays optional)
        cols = {k: table[k].tolist() for k in COLUMNS}
    else:
        cols = {k: list(table[k]) for k in COLUMNS}
    out = {k: np.asarray(cols[k], dtype=object) for k in ("name", "catalog")}
    out.update({k: np.asarray(cols[k], dtype=float) for k in ("nd", "vd", "ginv")})
    return out


class GlassMap:
    """Validity penalty and snapping on the standardized plane ``ĝ = ((nd - mu0) / sd0, (1/Vd - mu1) / sd1)``.

    Args:
        catalog: glass table (see `glass_columns`: DataFrame, row dicts or columns; named glasses, used for snapping
            and the penalty).
        mu: (2,) means of (nd, 1/Vd).
        sd: (2,) standard deviations.
        extra: optional (M, 2) additional (nd, 1/Vd) points (glasses occurring in the corpus) for the penalty region.
        k: the penalty uses the distance to the k-th nearest glass point.
        grid: grid size per axis of the precomputed penalty.
    """

    def __init__(
        self,
        catalog,
        mu: tuple[float, float],
        sd: tuple[float, float],
        extra: np.ndarray | None = None,
        k: int = 3,
        grid: int = 256,
    ) -> None:
        self.cat = glass_columns(catalog)
        self.mu, self.sd = np.asarray(mu, float), np.asarray(sd, float)
        self.cat_g = self.to_hat(np.stack([self.cat["nd"], self.cat["ginv"]], -1))
        self._args = (extra, k, grid)
        pts = self.cat_g if extra is None or len(extra) == 0 else np.concatenate([self.cat_g, self.to_hat(extra)])
        self.pts = np.unique(np.round(pts, 12), axis=0)
        self.tree = cKDTree(self.cat_g)
        self._tree_all = cKDTree(self.pts)
        self.k = k
        # r0: 1.1 x the largest k-th neighbour distance among the glass points (the margin keeps the bilinear read of
        # the grid exactly 0 on every one of them)
        self.r0 = 1.1 * float(self._tree_all.query(self.pts, k=k)[0][:, -1].max())
        lo, hi = self.pts.min(0) - 1.0, self.pts.max(0) + 1.0
        self.lo, self.hi, self.grid = lo, hi, grid
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid), indexing="ij")
        d = self._tree_all.query(np.stack([gx.ravel(), gy.ravel()], -1), k=k)[0][:, -1].reshape(grid, grid)
        self.table = torch.tensor(np.maximum(d - self.r0, 0.0) ** 2)
        self._lo_t, self._hi_t = torch.tensor(lo), torch.tensor(hi)

    def to_hat(self, g: np.ndarray) -> np.ndarray:
        """(..., 2) (nd, 1/Vd) -> standardized."""
        return (np.asarray(g, float) - self.mu) / self.sd

    def penalty(self, nd: Tensor, ginv: Tensor) -> Tensor:
        """Validity penalty >= 0 (bilinear read of the grid; beyond the grid add the squared distance to the box).

        Args:
            nd: (...,) d-line index.
            ginv: (...,) 1/Vd.

        Returns:
            (...,) penalty, 0 inside the glass region.
        """
        dt, dev = nd.dtype, nd.device
        mu, sd = torch.as_tensor(self.mu, dtype=dt, device=dev), torch.as_tensor(self.sd, dtype=dt, device=dev)
        g = torch.nan_to_num((torch.stack([nd, ginv], -1) - mu) / sd, nan=0.0, posinf=1e3, neginf=-1e3)
        lo, hi = self._lo_t.to(dt).to(dev), self._hi_t.to(dt).to(dev)
        gc = torch.maximum(torch.minimum(g, hi), lo)
        out = ((g - gc) ** 2).sum(-1)
        u = (gc - lo) / (hi - lo) * (self.grid - 1)
        i0 = u.floor().clamp(0, self.grid - 2)
        f = u - i0
        i0 = i0.long()
        tab = self.table.to(dt).to(dev)
        a, b = i0[..., 0], i0[..., 1]
        fx, fy = f[..., 0], f[..., 1]
        v = (
            (1 - fx) * (1 - fy) * tab[a, b]
            + fx * (1 - fy) * tab[a + 1, b]
            + (1 - fx) * fy * tab[a, b + 1]
            + fx * fy * tab[a + 1, b + 1]
        )
        return v + out

    def snap(self, nd: np.ndarray, vd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Nearest catalog glass in ĝ: returns (name, catalog, nd, vd) arrays for inputs (N,)."""
        nd, vd = np.asarray(nd, float), np.asarray(vd, float)
        ginv = np.where(np.isfinite(vd), 1.0 / vd, 0.0)
        _, i = self.tree.query(self.to_hat(np.stack([nd, ginv], -1)))
        i = np.atleast_1d(i)
        c = self.cat
        return c["name"][i], c["catalog"][i], c["nd"][i], c["vd"][i]

    @property
    def catalogs(self) -> set[str]:
        """Lower-case catalog names present in the table."""
        return {str(c).lower() for c in self.cat["catalog"]}

    def restrict(self, catalogs) -> GlassMap:
        """Copy whose snapping uses only glasses of ``catalogs`` (names, case ignored); same standardization.

        Raises:
            ValueError: no glass of the table belongs to ``catalogs``.
        """
        want = {str(c).lower() for c in catalogs}
        keep = np.array([str(c).lower() in want for c in self.cat["catalog"]], dtype=bool)
        if not keep.any():
            raise ValueError(f"no glass of catalogs {sorted(want)} in the glass table (has {sorted(self.catalogs)})")
        sub = {k: v[keep] for k, v in self.cat.items()}
        extra, k, grid = self._args
        return GlassMap(sub, tuple(self.mu), tuple(self.sd), extra, k, grid)
