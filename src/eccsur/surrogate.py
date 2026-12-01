"""Surrogate: SVD bases for amplitude and phase, RBF interpolation of the coefficients.

Two decompositions are available:

``direct``
    Interpolate amplitude and phase of h22 themselves.

``circ_residual``
    Write h22 = A_c exp(dlnA) exp(-i (phi_c + dphi)), where (A_c, phi_c) is the quasi-circular
    twin with the same mass ratio and spins. The twin depends only on (q, chi1, chi2) and gets
    its own lower-dimensional surrogate. The eccentric correction (dlnA, dphi) is small,
    vanishes at e = 0, and gets the full-dimensional surrogate. This takes the large secular
    phase variation with q and the spins out of the hard, high-dimensional part.

The length scales of the interpolation coordinates can be tuned (``tune_scales``) by
minimising the exact leave-one-out error of the polyharmonic interpolant (Rippa's formula
for the augmented system), which costs one matrix inverse per trial.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .dataset import WaveformSet
from .generators import Waveform
from .reduced_basis import SVDBasis
from .sampling import ParamSpace

ECC_NAMES = ("ecc", "anomaly")


def _tps(r):
    out = np.zeros_like(r)
    nz = r > 0
    out[nz] = r[nz] ** 2 * np.log(r[nz])
    return out


# kernel -> (phi(r), minimal polynomial degree), matching scipy's RBFInterpolator defaults
_POLYHARMONIC = {
    "quintic": (lambda r: -(r**5), 2),
    "cubic": (lambda r: r**3, 1),
    "thin_plate_spline": (_tps, 1),
}


def _monomials(F: np.ndarray, degree: int) -> np.ndarray:
    d = F.shape[1]
    cols = [np.ones(len(F))]
    if degree >= 1:
        cols += [F[:, i] for i in range(d)]
    if degree >= 2:
        cols += [F[:, i] * F[:, j] for i in range(d) for j in range(i, d)]
    return np.column_stack(cols)


def loo_errors(F: np.ndarray, Y: np.ndarray, kernel: str = "quintic") -> np.ndarray:
    """Exact leave-one-out residuals of the polyharmonic interpolant of Y on points F.

    For the augmented system M = [[K, P], [P^T, 0]], the error at point i is
    (M^-1 [Y; 0])_i / (M^-1)_ii (Rippa 1999; Fasshauer & Zhang 2007).
    """
    phi, degree = _POLYHARMONIC[kernel]
    n = len(F)
    K = phi(cdist(F, F))
    P = _monomials(F - F.mean(axis=0), degree)
    m = P.shape[1]
    M = np.block([[K, P], [P.T, np.zeros((m, m))]])
    Minv = np.linalg.inv(M)
    C = Minv[:n, :n] @ Y
    return C / np.diag(Minv)[:n, None]


def tune_scales(F: np.ndarray, groups: np.ndarray, Y: np.ndarray, weights: np.ndarray,
                kernel: str = "quintic", max_points: int = 800, seed: int = 0):
    """Per-group length scales minimising the weighted leave-one-out error.

    Polyharmonic interpolation is invariant under a uniform rescaling, so only the ratios
    matter; the returned log-scales have zero mean.
    """
    if kernel not in _POLYHARMONIC:
        raise ValueError(f"scale tuning supports {sorted(_POLYHARMONIC)}, not {kernel!r}")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(F), max_points, replace=False)) if len(F) > max_points else np.arange(len(F))
    F, Y = F[idx], Y[idx]
    n_groups = int(groups.max()) + 1

    def objective(log_s):
        E = loo_errors(F * np.exp(log_s[groups]), Y, kernel)
        return float(np.log(np.mean(np.sum(E**2 * weights, axis=1))))

    x0 = np.zeros(n_groups)
    f0 = objective(x0)
    if n_groups == 1:  # nothing to tune: polyharmonic interpolation ignores a uniform scale
        return np.ones(len(groups)), {"loo_before": float(np.exp(f0)), "loo_after": float(np.exp(f0)),
                                      "group_scales": [1.0], "n_points": int(len(F)), "iterations": 0}
    res = minimize(objective, x0, method="Nelder-Mead",
                   options={"maxiter": 80 * n_groups, "xatol": 1e-2, "fatol": 1e-4})
    log_s = res.x - res.x.mean()
    info = {"loo_before": float(np.exp(f0)), "loo_after": float(np.exp(res.fun)),
            "group_scales": np.exp(log_s).tolist(), "n_points": int(len(F)), "iterations": int(res.nit)}
    return np.exp(log_s[groups]), info


def thin_points(F: np.ndarray, min_sep: float) -> np.ndarray:
    """Indices of a well-spaced subset (farthest-point order) with pairwise distance >= min_sep.

    Polyharmonic systems become ill-conditioned when points crowd together. This happens
    when many training points project onto a low-dimensional subspace, as the quasi-circular
    twins do onto (q, chi1, chi2). Crowded points add round-off, not information.
    """
    keep = [0]
    dist = np.linalg.norm(F - F[0], axis=1)
    while True:
        i = int(np.argmax(dist))
        if dist[i] < min_sep:
            break
        keep.append(i)
        dist = np.minimum(dist, np.linalg.norm(F - F[i], axis=1))
    return np.sort(np.array(keep))


class Surrogate:
    """Maps a parameter point to the aligned (2,2) mode on a fixed time grid."""

    def __init__(self, space: ParamSpace, t: np.ndarray, amp_basis: SVDBasis,
                 phase_basis: SVDBasis, X_train: np.ndarray, coeffs: np.ndarray,
                 rbf_options: dict, meta: dict | None = None, feature_opts: dict | None = None,
                 circ: "Surrogate | None" = None):
        self.space = space
        self.t = np.asarray(t, dtype=float)
        self.amp_basis = amp_basis
        self.phase_basis = phase_basis
        self.X_train = np.asarray(X_train, dtype=float)
        self.coeffs = np.asarray(coeffs, dtype=float)
        self.rbf_options = dict(rbf_options)
        self.meta = dict(meta or {})
        self.feature_opts = {"spin_basis": None, "scales": None, **(feature_opts or {})}
        self.circ = circ
        self._rbf = RBFInterpolator(self._features(self.X_train), self.coeffs, **self.rbf_options)

    @property
    def decomposition(self) -> str:
        return "direct" if self.circ is None else "circ_residual"

    def _features(self, X: np.ndarray) -> np.ndarray:
        return self.space.features(X, spin_basis=self.feature_opts["spin_basis"],
                                   scales=self.feature_opts["scales"])

    # ----------------------------------------------------------------------- fit

    @classmethod
    def _fit_component(cls, space, t, X, amp_data, phase_data, *, amp_rtol, phase_rtol,
                       rbf_options, max_rank, spin_basis, tune, amp_weight, meta, circ=None,
                       tune_points=800):
        amp_b = SVDBasis.fit(amp_data, amp_rtol, max_rank)
        ph_b = SVDBasis.fit(phase_data, phase_rtol, max_rank)
        coeffs = np.hstack([amp_b.project(amp_data), ph_b.project(phase_data)])
        scales, tune_info = None, None
        if tune:
            F = space.features(X, spin_basis=spin_basis)
            weights = np.concatenate([np.full(amp_b.rank, amp_weight), np.ones(ph_b.rank)])
            scales, tune_info = tune_scales(F, space.feature_groups(spin_basis), coeffs, weights,
                                            rbf_options["kernel"], max_points=tune_points)
        meta = {**meta, "amp_rank": amp_b.rank, "phase_rank": ph_b.rank, "tune": tune_info}
        feature_opts = {"spin_basis": spin_basis, "scales": None if scales is None else scales.tolist()}
        return cls(space, t, amp_b, ph_b, X, coeffs, rbf_options, meta, feature_opts, circ)

    @classmethod
    def fit(cls, train: WaveformSet, amp_rtol: float = 1e-4, phase_rtol: float = 1e-6,
            kernel: str = "quintic", degree: int | None = None,
            smoothing: float = 0.0, epsilon: float | None = None,
            neighbors: int | None = None, max_rank: int | None = None,
            decomposition: str = "direct", spin_basis: str | None = None,
            tune_scales: bool = False, circ_min_sep: float = 0.02,
            tune_points: int = 800) -> "Surrogate":
        rbf_options = {"kernel": kernel, "smoothing": smoothing}
        for key, val in (("degree", degree), ("epsilon", epsilon), ("neighbors", neighbors)):
            if val is not None:
                rbf_options[key] = val
        if tune_scales and (kernel not in _POLYHARMONIC or degree is not None or smoothing != 0.0):
            raise ValueError("scale tuning needs a polyharmonic kernel with default degree and no smoothing")
        common = dict(amp_rtol=amp_rtol, phase_rtol=phase_rtol, rbf_options=rbf_options,
                      max_rank=max_rank, spin_basis=spin_basis, tune=tune_scales,
                      tune_points=tune_points)
        meta = {
            "n_train": len(train), "amp_rtol": amp_rtol, "phase_rtol": phase_rtol,
            "decomposition": decomposition,
            "train_meta": {k: v for k, v in train.meta.items() if k not in ("failed", "gen_params")},
        }

        if decomposition == "direct":
            amp_weight = 1.0 / float(np.mean(train.amp**2))  # amplitude errors count as relative
            return cls._fit_component(train.space, train.t, train.params, train.amp, train.phase,
                                      amp_weight=amp_weight, meta=meta, **common)
        if decomposition != "circ_residual":
            raise ValueError(f"unknown decomposition {decomposition!r}")
        if train.circ_amp is None or len(train.circ_amp) != len(train):
            raise ValueError("circ_residual needs the quasi-circular twins: generate with --reference-time")
        circ_names = [n for n in train.space.names if n not in ECC_NAMES]
        if not circ_names:
            raise ValueError("circ_residual needs at least one free non-eccentric parameter")

        circ_space = train.space.without(ECC_NAMES)
        Xc = train.params[:, [train.space.names.index(n) for n in circ_names]]
        # The twins live in fewer dimensions, so they crowd: keep a well-spaced subset.
        sel = thin_points(circ_space.features(Xc, spin_basis=spin_basis), circ_min_sep)
        circ = cls._fit_component(
            circ_space, train.t, Xc[sel], train.circ_amp[sel], train.circ_phase[sel],
            amp_weight=1.0 / float(np.mean(train.circ_amp**2)),
            meta={"n_train": int(len(sel)), "min_sep": circ_min_sep}, **common)
        d_lnamp = np.log(train.amp / train.circ_amp)
        d_phase = train.phase - train.circ_phase
        meta.update({"circ_n_train": int(len(sel)), "circ_amp_rank": circ.amp_basis.rank,
                     "circ_phase_rank": circ.phase_basis.rank})
        return cls._fit_component(train.space, train.t, train.params, d_lnamp, d_phase,
                                  amp_weight=1.0, meta=meta, circ=circ, **common)

    # ------------------------------------------------------------------ evaluate

    def _as_matrix(self, X) -> np.ndarray:
        if isinstance(X, dict):
            X = [X]
        if isinstance(X, (list, tuple)) and X and isinstance(X[0], dict):
            X = [[d[name] for name in self.space.names] for d in X]
        return np.atleast_2d(np.asarray(X, dtype=float))

    def _component(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self._rbf(self._features(X))
        k = self.amp_basis.rank
        return self.amp_basis.reconstruct(c[:, :k]), self.phase_basis.reconstruct(c[:, k:])

    def evaluate(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Amplitude and phase arrays of shape (n, L) for n parameter points."""
        X = self._as_matrix(X)
        if not np.all(self.space.contains(X)):
            raise ValueError("parameter point outside the training box; the surrogate does not extrapolate")
        a, p = self._component(X)
        if self.circ is None:
            return a, p
        ac, pc = self.circ._component(X[:, [self.space.names.index(n) for n in self.circ.space.names]])
        return ac * np.exp(a), pc + p

    def __call__(self, **params) -> Waveform:
        """Single waveform: ``sur(q=2.0, ecc=0.1, anomaly=1.0)``. Fixed parameters may be omitted."""
        missing = [n for n in self.space.names if n not in params]
        if missing:
            raise TypeError(f"missing parameters: {missing}")
        amp, phase = self.evaluate([params])
        return Waveform(self.t, amp[0], phase[0], 0.0, {**self.space.fixed, **params})

    # ---------------------------------------------------------------------- io

    def _state(self, prefix: str = ""):
        header = {"space": self.space.to_json(), "rbf_options": self.rbf_options,
                  "meta": self.meta, "feature_opts": self.feature_opts, "circ": None}
        arrays = {
            f"{prefix}t": self.t, f"{prefix}X_train": self.X_train, f"{prefix}coeffs": self.coeffs,
            f"{prefix}amp_mean": self.amp_basis.mean, f"{prefix}amp_vectors": self.amp_basis.vectors,
            f"{prefix}amp_sv": self.amp_basis.singular_values,
            f"{prefix}phase_mean": self.phase_basis.mean,
            f"{prefix}phase_vectors": self.phase_basis.vectors,
            f"{prefix}phase_sv": self.phase_basis.singular_values,
        }
        if self.circ is not None:
            header["circ"], circ_arrays = self.circ._state(prefix + "circ_")
            arrays.update(circ_arrays)
        return header, arrays

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header, arrays = self._state()
        np.savez_compressed(path, header=json.dumps(header), **arrays)

    @classmethod
    def _from_state(cls, header: dict, z, prefix: str = "") -> "Surrogate":
        circ = cls._from_state(header["circ"], z, prefix + "circ_") if header.get("circ") else None
        amp = SVDBasis(z[prefix + "amp_mean"], z[prefix + "amp_vectors"], z[prefix + "amp_sv"])
        phase = SVDBasis(z[prefix + "phase_mean"], z[prefix + "phase_vectors"], z[prefix + "phase_sv"])
        return cls(ParamSpace.from_json(header["space"]), z[prefix + "t"], amp, phase,
                   z[prefix + "X_train"], z[prefix + "coeffs"], header["rbf_options"],
                   header["meta"], header.get("feature_opts"), circ)

    @classmethod
    def load(cls, path: str | Path) -> "Surrogate":
        with np.load(path, allow_pickle=False) as z:
            return cls._from_state(json.loads(str(z["header"])), z)
