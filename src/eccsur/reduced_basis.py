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
