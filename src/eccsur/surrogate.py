"""Baseline surrogate: SVD of amplitude and phase, RBF interpolation of the coefficients."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

from .dataset import WaveformSet
from .generators import Waveform
from .reduced_basis import SVDBasis
from .sampling import ParamSpace


class Surrogate:
    """Maps a parameter point to the aligned (2,2) mode on a fixed time grid.

    Amplitude and phase each get an SVD basis. The basis coefficients are interpolated
    over parameter space with a radial basis function interpolant (scipy's
    ``RBFInterpolator``), in the coordinates given by ``ParamSpace.features``.
    """

    def __init__(self, space: ParamSpace, t: np.ndarray, amp_basis: SVDBasis,
                 phase_basis: SVDBasis, X_train: np.ndarray, coeffs: np.ndarray,
                 rbf_options: dict, meta: dict | None = None):
        self.space = space
        self.t = np.asarray(t, dtype=float)
        self.amp_basis = amp_basis
        self.phase_basis = phase_basis
        self.X_train = np.asarray(X_train, dtype=float)
        self.coeffs = np.asarray(coeffs, dtype=float)
        self.rbf_options = dict(rbf_options)
        self.meta = dict(meta or {})
        self._rbf = RBFInterpolator(space.features(self.X_train), self.coeffs, **self.rbf_options)

    @classmethod
    def fit(cls, train: WaveformSet, amp_rtol: float = 1e-4, phase_rtol: float = 1e-6,
            kernel: str = "thin_plate_spline", degree: int | None = None,
            smoothing: float = 0.0, epsilon: float | None = None,
            neighbors: int | None = None, max_rank: int | None = None) -> "Surrogate":
        amp_basis = SVDBasis.fit(train.amp, amp_rtol, max_rank)
        phase_basis = SVDBasis.fit(train.phase, phase_rtol, max_rank)
        coeffs = np.hstack([amp_basis.project(train.amp), phase_basis.project(train.phase)])
        rbf_options = {"kernel": kernel, "smoothing": smoothing}
        for key, val in (("degree", degree), ("epsilon", epsilon), ("neighbors", neighbors)):
            if val is not None:
                rbf_options[key] = val
        meta = {
            "n_train": len(train),
            "amp_rank": amp_basis.rank,
            "phase_rank": phase_basis.rank,
            "amp_rtol": amp_rtol,
            "phase_rtol": phase_rtol,
            "train_meta": {k: v for k, v in train.meta.items() if k != "failed"},
        }
        return cls(train.space, train.t, amp_basis, phase_basis, train.params, coeffs,
                   rbf_options, meta)

    # ------------------------------------------------------------------ evaluate

    def _as_matrix(self, X) -> np.ndarray:
        if isinstance(X, dict):
            X = [X]
        if isinstance(X, (list, tuple)) and X and isinstance(X[0], dict):
            X = [[d[name] for name in self.space.names] for d in X]
        return np.atleast_2d(np.asarray(X, dtype=float))

    def evaluate(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Amplitude and phase arrays of shape (n, L) for n parameter points."""
        X = self._as_matrix(X)
        if not np.all(self.space.contains(X)):
            raise ValueError("parameter point outside the training box; the surrogate does not extrapolate")
        c = self._rbf(self.space.features(X))
        k = self.amp_basis.rank
        return self.amp_basis.reconstruct(c[:, :k]), self.phase_basis.reconstruct(c[:, k:])

    def __call__(self, **params) -> Waveform:
        """Single waveform: ``sur(q=2.0, ecc=0.1)``. Fixed parameters may be omitted."""
        missing = [n for n in self.space.names if n not in params]
        if missing:
            raise TypeError(f"missing parameters: {missing}")
        amp, phase = self.evaluate([params])
        return Waveform(self.t, amp[0], phase[0], 0.0, {**self.space.fixed, **params})

    # ---------------------------------------------------------------------- io

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {"space": self.space.to_json(), "rbf_options": self.rbf_options, "meta": self.meta}
        np.savez_compressed(
            path, header=json.dumps(header), t=self.t, X_train=self.X_train, coeffs=self.coeffs,
            amp_mean=self.amp_basis.mean, amp_vectors=self.amp_basis.vectors,
            amp_sv=self.amp_basis.singular_values, phase_mean=self.phase_basis.mean,
            phase_vectors=self.phase_basis.vectors, phase_sv=self.phase_basis.singular_values,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Surrogate":
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            amp = SVDBasis(z["amp_mean"], z["amp_vectors"], z["amp_sv"])
            phase = SVDBasis(z["phase_mean"], z["phase_vectors"], z["phase_sv"])
            return cls(ParamSpace.from_json(header["space"]), z["t"], amp, phase,
                       z["X_train"], z["coeffs"], header["rbf_options"], header["meta"])
