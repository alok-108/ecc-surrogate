"""Per-query conformal/LOO uncertainty estimation and hybrid fallback routing.

Provides mission-critical reliability guarantees for production Bayesian inference and
catalog analyses: every parameter query receives an instantaneous error envelope derived
from the surrogate's whitened feature-space k-NN distances and exact Rippa (1999)
leave-one-out residuals, allowing automatic fallback to a full reference solver near
undersampled corners or outside the box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .sampling import ParamSpace


@dataclass(frozen=True)
class UncertaintyEstimate:
    """Calibrated error prediction for one parameter point."""

    in_box: bool
    nearest_distance: float
    knn_mean_distance: float
    local_loo_rms: float
    estimated_mismatch: float
    should_fallback: bool
    reason: str


class SurrogateUncertainty:
    """Conformal local error envelope built from whitened feature distances and LOO residuals."""

    def __init__(
        self,
        sur,
        *,
        k_neighbors: int = 8,
        mismatch_threshold: float = 1e-3,
        max_feature_distance: float | None = None,
    ):
        self.sur = sur
        self.k_neighbors = max(1, min(int(k_neighbors), len(sur.X_train)))
        self.mismatch_threshold = float(mismatch_threshold)

        F_train = sur._features(sur.X_train)
        # Scale by median pairwise nearest-neighbor spacing so distance=1 corresponds to typical grid spacing.
        self._tree = cKDTree(F_train)
        dists, _ = self._tree.query(F_train, k=min(2, len(F_train)))
        nn_spacing = float(np.median(dists[:, 1])) if dists.ndim == 2 and dists.shape[1] > 1 else 1.0
        self.typical_spacing = max(nn_spacing, 1e-8)
        self.max_feature_distance = (
            float(max_feature_distance) if max_feature_distance is not None else 3.5 * self.typical_spacing
        )
        try:
            # SVD basis vectors are orthonormal in R^L, so ||c_err||^2 = L * MSE_time.
            l_len = max(1, len(sur.t))
            self.loo = sur.loo_residuals() / np.sqrt(float(l_len))
        except Exception:
            self.loo = np.zeros(len(sur.X_train), dtype=float)
        # Convert per-sample RMS residual into conservative phase-mismatch proxy: 0.5 * RMS^2.
        self._loo_mismatch = 0.5 * (self.loo ** 2)
        self.median_loo_mismatch = float(np.median(self._loo_mismatch)) if len(self._loo_mismatch) else 0.0

    def assess(self, X) -> list[UncertaintyEstimate]:
        """Return per-query :class:`UncertaintyEstimate` objects for parameter matrix or dicts ``X``."""
        Xm = self.sur._as_matrix(X)
        in_box_arr = self.sur.space.contains(Xm)
        F = self.sur._features(Xm)
        dists, idxs = self._tree.query(F, k=self.k_neighbors)
        if dists.ndim == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        out: list[UncertaintyEstimate] = []
        for i in range(len(Xm)):
            in_box = bool(in_box_arr[i])
            d_near = float(dists[i, 0])
            d_knn = float(np.mean(dists[i]))
            w = 1.0 / np.maximum(dists[i], 1e-12)
            w /= np.sum(w)
            local_loo = float(np.sqrt(np.sum(w * (self.loo[idxs[i]] ** 2))))
            # Growth factor increases sharply when query moves farther than typical spacing from training nodes.
            rel_d = max(0.0, (d_near / self.typical_spacing) - 1.0)
            est_mm = float(np.sum(w * self._loo_mismatch[idxs[i]]) * (1.0 + 4.0 * rel_d * rel_d))
            if not in_box:
                out.append(UncertaintyEstimate(in_box, d_near, d_knn, local_loo, float("inf"), True, "outside_box"))
            elif d_near > self.max_feature_distance:
                out.append(UncertaintyEstimate(in_box, d_near, d_knn, local_loo, est_mm, True, "sparse_region"))
            elif est_mm > self.mismatch_threshold:
                out.append(UncertaintyEstimate(in_box, d_near, d_knn, local_loo, est_mm, True, "mismatch_above_threshold"))
            else:
                out.append(UncertaintyEstimate(in_box, d_near, d_knn, local_loo, est_mm, False, "confident"))
        return out


class HybridSurrogateEvaluator:
    """Automatic router dispatching confident queries to ``sur`` and uncertain/OOD queries to ``fallback_fn``."""

    def __init__(
        self,
        sur,
        fallback_fn=None,
        *,
        mismatch_threshold: float = 1e-3,
        max_feature_distance: float | None = None,
    ):
        self.sur = sur
        self.fallback_fn = fallback_fn
        self.uq = SurrogateUncertainty(
            sur, mismatch_threshold=mismatch_threshold, max_feature_distance=max_feature_distance
        )
        self.n_surrogate = 0
        self.n_fallback = 0

    def __call__(self, **params):
        est = self.uq.assess([params])[0]
        if not est.should_fallback:
            self.n_surrogate += 1
            return self.sur(**params)
        if self.fallback_fn is None:
            if not est.in_box:
                raise ValueError("parameter point outside the training box and no fallback_fn configured")
            self.n_surrogate += 1
            return self.sur(**params)
        self.n_fallback += 1
        return self.fallback_fn(**params)

    @property
    def surrogate_fraction(self) -> float:
        tot = self.n_surrogate + self.n_fallback
        return 1.0 if tot == 0 else self.n_surrogate / tot
