"""SVD reduced basis for a set of real time series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SVDBasis:
    """Centred SVD basis: y ~ mean + coeffs @ vectors."""

    mean: np.ndarray  # (L,)
    vectors: np.ndarray  # (k, L), orthonormal rows
    singular_values: np.ndarray  # all singular values of the centred data (diagnostic)

    @classmethod
    def fit(cls, Y: np.ndarray, rtol: float = 1e-6, max_rank: int | None = None) -> "SVDBasis":
        """Keep the fewest vectors whose relative Frobenius truncation error is <= rtol."""
        Y = np.asarray(Y, dtype=float)
        mean = Y.mean(axis=0)
        _, s, vt = np.linalg.svd(Y - mean, full_matrices=False)
        energy = np.sum(s**2)
        if energy == 0.0:
            k = 1
        else:
            tail = np.sqrt(np.clip(energy - np.cumsum(s**2), 0.0, None) / energy)
            ok = np.nonzero(tail <= rtol)[0]
            k = int(ok[0]) + 1 if len(ok) else len(s)
        if max_rank is not None:
            k = min(k, int(max_rank))
        return cls(mean, vt[:k].copy(), s)

    @property
    def rank(self) -> int:
        return self.vectors.shape[0]

    def project(self, Y: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(Y) - self.mean) @ self.vectors.T

    def reconstruct(self, C: np.ndarray) -> np.ndarray:
        return np.atleast_2d(C) @ self.vectors + self.mean

    def empirical_interpolant(self) -> "EmpiricalInterpolant":
        """Greedy DEIM/EIM time nodes and exact interpolation operator for this basis."""
        return EmpiricalInterpolant.from_basis(self)


@dataclass
class EmpiricalInterpolant:
    """Discrete Empirical Interpolation Method (DEIM / EIM; Chaturantabut & Sorensen 2010).

    Selects ``k = basis.rank`` greedy time indices ``nodes`` from an orthonormal SVD basis
    ``V`` (shape ``(k, L)``) so that any waveform ``y`` in the span of ``V`` is reconstructed
    exactly from its values at those ``k`` time samples alone:

        y ~ mean + (y[nodes] - mean[nodes]) @ B,   where B = V[:, nodes]^{-1} V.
    """

    mean: np.ndarray  # (L,)
    nodes: np.ndarray  # (k,) integer sample indices
    interp_matrix: np.ndarray  # (k, L), maps values at nodes to full grid

    @classmethod
    def from_basis(cls, basis: SVDBasis) -> "EmpiricalInterpolant":
        V = basis.vectors  # (k, L)
        k = V.shape[0]
        nodes: list[int] = [int(np.argmax(np.abs(V[0])))]
        for j in range(1, k):
            # Solve V[:j, nodes]^T c = V[j, nodes] and pick the largest residual index.
            A = V[:j, nodes].T  # (j, j)
            c = np.linalg.solve(A, V[j, nodes])
            residual = V[j] - c @ V[:j]
            residual[nodes] = 0.0
            nodes.append(int(np.argmax(np.abs(residual))))
        node_arr = np.asarray(nodes, dtype=int)
        # B has rows satisfying V = V[:, nodes]^T @ B  =>  B = (V[:, nodes]^T)^{-1} V
        # For a single row y - mean = a @ V, y[nodes] - mean[nodes] = a @ V[:, nodes],
        # so (y[nodes] - mean[nodes]) @ solve(V[:, nodes], V) = a @ V = y - mean.
        B = np.linalg.solve(V[:, node_arr], V)
        return cls(basis.mean.copy(), node_arr, B)

    @property
    def rank(self) -> int:
        return len(self.nodes)

    def interpolate(self, values_at_nodes: np.ndarray) -> np.ndarray:
        """Reconstruct full time series (shape ``(n, L)``) from values at ``self.nodes``."""
        vals = np.atleast_2d(np.asarray(values_at_nodes, dtype=float))
        return (vals - self.mean[self.nodes]) @ self.interp_matrix + self.mean

    def reconstruct_from_full(self, Y: np.ndarray) -> np.ndarray:
        """Sample ``Y`` at ``self.nodes`` and reconstruct onto the full grid."""
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return self.interpolate(Y[:, self.nodes])
