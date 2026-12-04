"""Cellular sheaves on graphs: coboundary, residual, capacity, Euler characteristic.

Conventions (match Paper A, Section 5):
  For an oriented edge e = (u -> v) with restriction maps F_u, F_v into F(e),
      (delta x)_e = F_v x_v - F_u x_u.
  Evidence is an edge cochain y. The evidence is consistent iff y lies in im(delta).
  The obstruction is the harmonic part of y, i.e. the least-squares residual
      r = y - delta x_hat,   x_hat = argmin_x ||delta x - y||^2.
  inc(S) = ||r||^2 / (||y||^2 + eps)
  cap(S) = dim H^1 = dim C^1 - rank(delta)
  chi    = dim C^0 - dim C^1 = dim H^0 - dim H^1
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Edge:
    u: str
    v: str
    Fu: np.ndarray            # shape (edge_dim, dim(u))
    Fv: np.ndarray            # shape (edge_dim, dim(v))
    y: np.ndarray             # observed edge value, shape (edge_dim,)
    weight: float = 1.0       # rows are scaled by sqrt(weight)
    label: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return self.Fu.shape[0]


class CellularSheaf:
    def __init__(self) -> None:
        self.vdim: Dict[str, int] = {}
        self.vorder: List[str] = []
        self.edges: List[Edge] = []

    # ---------------------------------------------------------------- build
    def add_vertex(self, name: str, dim: int = 1) -> None:
        if name in self.vdim:
            if self.vdim[name] != dim:
                raise ValueError(f"vertex {name} already has dim {self.vdim[name]}")
            return
        self.vdim[name] = dim
        self.vorder.append(name)

    def add_edge(
        self,
        u: str,
        v: str,
        Fu: Sequence | np.ndarray | float,
        Fv: Sequence | np.ndarray | float,
        y: Optional[Sequence | np.ndarray | float] = None,
        weight: float = 1.0,
        label: str = "",
        **meta,
    ) -> Edge:
        Fu = np.atleast_2d(np.asarray(Fu, dtype=float))
        Fv = np.atleast_2d(np.asarray(Fv, dtype=float))
        if Fu.shape[0] != Fv.shape[0]:
            raise ValueError("Fu and Fv must map into the same edge stalk")
        if Fu.shape[1] != self.vdim[u] or Fv.shape[1] != self.vdim[v]:
            raise ValueError("restriction map does not match vertex stalk")
        d = Fu.shape[0]
        y = np.zeros(d) if y is None else np.atleast_1d(np.asarray(y, dtype=float))
        if y.shape != (d,):
            raise ValueError("edge observation has the wrong dimension")
        e = Edge(u, v, Fu, Fv, y, float(weight), label, dict(meta))
        self.edges.append(e)
        return e

    # ------------------------------------------------------------ matrices
    def _offsets(self) -> Dict[str, int]:
        off, k = {}, 0
        for name in self.vorder:
            off[name] = k
            k += self.vdim[name]
        return off

    @property
    def dim_c0(self) -> int:
        return sum(self.vdim.values())

    @property
    def dim_c1(self) -> int:
        return sum(e.dim for e in self.edges)

    def coboundary(self, weighted: bool = True) -> np.ndarray:
        off = self._offsets()
        D = np.zeros((self.dim_c1, self.dim_c0))
        row = 0
        for e in self.edges:
            s = np.sqrt(e.weight) if weighted else 1.0
            ou, ov = off[e.u], off[e.v]
            D[row:row + e.dim, ou:ou + self.vdim[e.u]] -= s * e.Fu
            D[row:row + e.dim, ov:ov + self.vdim[e.v]] += s * e.Fv
            row += e.dim
        return D

    def cochain(self, weighted: bool = True) -> np.ndarray:
        parts = [(np.sqrt(e.weight) if weighted else 1.0) * e.y for e in self.edges]
        return np.concatenate(parts) if parts else np.zeros(0)

    def laplacian(self) -> np.ndarray:
        D = self.coboundary()
        return D.T @ D

    # ----------------------------------------------------------- quantities
    def rank(self, tol: float = 1e-9) -> int:
        if self.dim_c1 == 0 or self.dim_c0 == 0:
            return 0
        return int(np.linalg.matrix_rank(self.coboundary(), tol=tol))

    def capacity(self) -> int:
        """dim H^1: number of independent checks the evidence must pass."""
        return self.dim_c1 - self.rank()

    def h0(self) -> int:
        return self.dim_c0 - self.rank()

    def euler_characteristic(self) -> int:
        return self.dim_c0 - self.dim_c1

    def residual(self, eps: float = 1e-12):
        """Return (x_hat, r, inc, per_edge) for the observed evidence cochain."""
        D = self.coboundary()
        y = self.cochain()
        if D.size == 0:
            return np.zeros(self.dim_c0), y, 0.0, []
        x_hat, *_ = np.linalg.lstsq(D, y, rcond=None)
        r = y - D @ x_hat
        inc = float(r @ r / (y @ y + eps))
        per_edge, row = [], 0
        for e in self.edges:
            per_edge.append(float(np.linalg.norm(r[row:row + e.dim])))
            row += e.dim
        return x_hat, r, inc, per_edge

    def frustration(self) -> float:
        """Smallest eigenvalue of the sheaf Laplacian, normalised by its largest.

        For a signed graph with y = 0 this is zero iff the graph is balanced.
        """
        L = self.laplacian()
        if L.size == 0:
            return 0.0
        w = np.linalg.eigvalsh(L)
        return float(w[0] / (w[-1] + 1e-12))

    def localize(self, labels: Optional[set] = None, gap_factor: float = 2.0, noise: float = 0.0):
        """Edge with the largest residual (optionally restricted by label).

        Proposition 6: only name a single edge when the top residual beats the
        runner-up by more than gap_factor * noise; otherwise return None.
        """
        _, _, _, per = self.residual()
        idx = [i for i, e in enumerate(self.edges) if labels is None or e.label in labels]
        if not idx:
            return None, per
        idx.sort(key=lambda i: per[i], reverse=True)
        if len(idx) > 1 and per[idx[0]] - per[idx[1]] <= gap_factor * noise:
            return None, per
        return self.edges[idx[0]], per
