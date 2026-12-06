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
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .dataset import WaveformSet
from .generators import Waveform
from .modes import from_coorbital, to_coorbital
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


class CheckpointError(ValueError):
    """A checkpoint file is truncated, corrupt, or not an eccsur checkpoint of the expected kind."""


def read_checkpoint(path, reader):
    """Open ``path`` with ``np.load(allow_pickle=False)`` and return ``reader(npz)``.

    Truncated downloads, flipped bytes and files of the wrong kind raise :class:`CheckpointError`
    with the file name, instead of a bare zip/zlib/key error. A missing file still raises
    ``FileNotFoundError``.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            return reader(z)
    except FileNotFoundError:
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, KeyError, OSError, ValueError) as exc:
        raise CheckpointError(f"{path}: not a valid eccsur checkpoint of this kind "
                              f"({type(exc).__name__}: {exc})") from exc


def tune_scales(F: np.ndarray, groups: np.ndarray, Y: np.ndarray, weights: np.ndarray,
                kernel: str = "quintic", max_points: int = 800, seed: int = 0):
    """Per-group length scales minimising the weighted leave-one-out error.

    Polyharmonic interpolation is invariant under a uniform rescaling, so only the ratios
    matter; the returned log-scales have zero mean.
    """
    if kernel not in _POLYHARMONIC:
        raise ValueError(f"scale tuning supports {sorted(_POLYHARMONIC)}, not {kernel!r}")
    # Drop near-coincident nodes (e.g. repeated e = 0 anchors) before LOO inversion.
    keep = thin_points(F, 1e-4)
    if len(keep) >= 2 * (F.shape[1] + 2):
        F, Y = F[keep], Y[keep]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(F), max_points, replace=False)) if len(F) > max_points else np.arange(len(F))
    F, Y = F[idx], Y[idx]
    n_groups = int(groups.max()) + 1

    def objective(log_s):
        log_s = np.clip(log_s - np.mean(log_s), -5.0, 5.0)
        try:
            E = loo_errors(F * np.exp(log_s[groups]), Y, kernel)
        except np.linalg.LinAlgError:
            return 1e9
        val = float(np.mean(np.sum(E**2 * weights, axis=1)))
        return float(np.log(val)) if (np.isfinite(val) and val > 0.0) else 1e9

    x0 = np.zeros(n_groups)
    f0 = objective(x0)
    if n_groups == 1:  # nothing to tune: polyharmonic interpolation ignores a uniform scale
        return np.ones(len(groups)), {"loo_before": float(np.exp(f0)), "loo_after": float(np.exp(f0)),
                                      "group_scales": [1.0], "n_points": int(len(F)), "iterations": 0}
    # Explicit initial simplex (step 0.6 in log-scale): SciPy's default zdelt=0.00025 at x0=0
    # can stall Nelder-Mead at [1, ..., 1] on smooth high-dimensional LOO landscapes.
    simplex = np.zeros((n_groups + 1, n_groups), dtype=float)
    for j in range(n_groups):
        simplex[j + 1, j] = 0.6
    res = minimize(objective, x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxiter": 80 * n_groups,
                            "xatol": 1e-2, "fatol": 1e-4})
    log_s = np.clip(res.x - res.x.mean(), -5.0, 5.0)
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
    """Maps a parameter point to the aligned (2,2) mode (and optional higher modes) on a fixed time grid."""

    def __init__(self, space: ParamSpace, t: np.ndarray, amp_basis: SVDBasis,
                 phase_basis: SVDBasis, X_train: np.ndarray, coeffs: np.ndarray,
                 rbf_options: dict, meta: dict | None = None, feature_opts: dict | None = None,
                 circ: "Surrogate | None" = None,
                 hm_bases: dict[tuple[int, int], tuple[SVDBasis, SVDBasis]] | None = None,
                 hm_coeffs: np.ndarray | None = None):
        self.space = space
        self.t = np.asarray(t, dtype=float)
        self.amp_basis = amp_basis
        self.phase_basis = phase_basis
        self.X_train = np.asarray(X_train, dtype=float)
        self.coeffs = np.asarray(coeffs, dtype=float)
        self.rbf_options = dict(rbf_options)
        self.meta = dict(meta or {})
        self.feature_opts = {
            "spin_basis": None, "scales": None, "feature_map": None, "odd_scales": None,
            **(feature_opts or {}),
        }
        self.circ = circ
        self.hm_bases = dict(hm_bases) if hm_bases else None
        self.hm_coeffs = None if hm_coeffs is None else np.asarray(hm_coeffs, dtype=float)
        # Partition higher modes by m-parity when using the peters_pn GR manifold:
        # even-m modes share the 1/nu symmetric manifold with (2,2); odd-m modes (2,1),(3,3)
        # use the antisymmetric delta=(q-1)/(q+1) manifold to avoid the q=1 branch point.
        self._odd_hm_rbf = None
        self._even_hm_modes: list[tuple[int, int]] = []
        self._odd_hm_modes: list[tuple[int, int]] = []
        use_parity_split = (
            self.feature_opts.get("feature_map") == "peters_pn"
            and bool(self.hm_bases)
            and self.hm_coeffs is not None
            and any(m % 2 == 1 for _, m in self.hm_bases)
        )
        if use_parity_split:
            even_blocks = [self.coeffs]
            odd_blocks: list[np.ndarray] = []
            col = 0
            for (l, m), (re_b, im_b) in self.hm_bases.items():
                width = re_b.rank + im_b.rank
                blk = self.hm_coeffs[:, col : col + width]
                col += width
                if m % 2 == 1:
                    self._odd_hm_modes.append((l, m))
                    odd_blocks.append(blk)
                else:
                    self._even_hm_modes.append((l, m))
                    even_blocks.append(blk)
            self._rbf = RBFInterpolator(self._features(self.X_train), np.hstack(even_blocks), **self.rbf_options)
            self._odd_hm_rbf = RBFInterpolator(self._odd_features(self.X_train), np.hstack(odd_blocks), **self.rbf_options)
        else:
            if self.hm_bases:
                self._even_hm_modes = list(self.hm_bases.keys())
            all_coeffs = self.coeffs if self.hm_coeffs is None else np.hstack([self.coeffs, self.hm_coeffs])
            self._rbf = RBFInterpolator(self._features(self.X_train), all_coeffs, **self.rbf_options)

    @property
    def decomposition(self) -> str:
        return "direct" if self.circ is None else "circ_residual"

    @property
    def modes(self) -> tuple[tuple[int, int], ...]:
        if not self.hm_bases:
            return ((2, 2),)
        return ((2, 2),) + tuple(self.hm_bases.keys())

    def empirical_nodes(self) -> dict[str, np.ndarray]:
        """DEIM/EIM empirical time nodes (in M) for the (2,2) amplitude and phase bases."""
        eim_amp = self.amp_basis.empirical_interpolant()
        eim_phase = self.phase_basis.empirical_interpolant()
        return {
            "amp_indices": eim_amp.nodes,
            "amp_times": self.t[eim_amp.nodes],
            "phase_indices": eim_phase.nodes,
            "phase_times": self.t[eim_phase.nodes],
        }

    def _features(self, X: np.ndarray) -> np.ndarray:
        return self.space.features(X, spin_basis=self.feature_opts["spin_basis"],
                                   scales=self.feature_opts["scales"],
                                   feature_map=self.feature_opts.get("feature_map"))

    def _odd_features(self, X: np.ndarray) -> np.ndarray:
        scales = self.feature_opts.get("odd_scales")
        if scales is None:
            scales = self.feature_opts.get("scales")
        return self.space.features(X, spin_basis=self.feature_opts["spin_basis"],
                                   scales=scales, feature_map="peters_pn_odd")

    def loo_residuals(self) -> np.ndarray:
        """Exact weighted Rippa leave-one-out residual norm at every training point (shape (N,))."""
        kernel = self.rbf_options.get("kernel", "quintic")
        if kernel not in _POLYHARMONIC or self.rbf_options.get("smoothing", 0.0) != 0.0:
            raise ValueError("exact LOO residuals require a polyharmonic kernel with smoothing=0")
        F = self._features(self.X_train)
        # Guard against coincident feature nodes (e.g. repeated e=0 anchors with different anomalies).
        keep = thin_points(F, 1e-7)
        if len(keep) < len(F):
            E_sub = loo_errors(F[keep], self.coeffs[keep], kernel)
            E = np.zeros_like(self.coeffs)
            E[keep] = E_sub
        else:
            E = loo_errors(F, self.coeffs, kernel)
        k = self.amp_basis.rank
        amp_scale = float(np.mean(self.amp_basis.mean**2)) or 1.0
        amp_w = 1.0 if self.circ is not None else 1.0 / amp_scale
        weights = np.concatenate([np.full(k, amp_w), np.ones(self.phase_basis.rank)])
        return np.sqrt(np.sum((E**2) * weights, axis=1))

    # ----------------------------------------------------------------------- fit

    @staticmethod
    def _fit_higher_modes(train: WaveformSet, hm_rtol: float, max_rank: int | None):
        if not train.higher_modes:
            return None, None, {}
        hm_bases: dict[tuple[int, int], tuple[SVDBasis, SVDBasis]] = {}
        coeff_blocks: list[np.ndarray] = []
        hm_ranks: dict[str, list[int]] = {}
        for (l, m), h_lm in train.higher_modes.items():
            h_co = to_coorbital(h_lm, train.phase, m)
            re_b = SVDBasis.fit(h_co.real, hm_rtol, max_rank)
            im_b = SVDBasis.fit(h_co.imag, hm_rtol, max_rank)
            hm_bases[(l, m)] = (re_b, im_b)
            coeff_blocks.append(re_b.project(h_co.real))
            coeff_blocks.append(im_b.project(h_co.imag))
            hm_ranks[f"{l}{m}"] = [re_b.rank, im_b.rank]
        return hm_bases, np.hstack(coeff_blocks), hm_ranks

    @classmethod
    def _fit_component(cls, space, t, X, amp_data, phase_data, *, amp_rtol, phase_rtol,
                       rbf_options, max_rank, spin_basis, tune, amp_weight, meta, circ=None,
                       tune_points=800, hm_bases=None, hm_coeffs=None, feature_map=None):
        amp_b = SVDBasis.fit(amp_data, amp_rtol, max_rank)
        ph_b = SVDBasis.fit(phase_data, phase_rtol, max_rank)
        coeffs = np.hstack([amp_b.project(amp_data), ph_b.project(phase_data)])
        scales, tune_info = None, None
        odd_scales, odd_tune_info = None, None
        if tune:
            F = space.features(X, spin_basis=spin_basis, feature_map=feature_map)
            weights = np.concatenate([np.full(amp_b.rank, amp_weight), np.ones(ph_b.rank)])
            scales, tune_info = tune_scales(F, space.feature_groups(spin_basis, feature_map=feature_map),
                                            coeffs, weights,
                                            rbf_options["kernel"], max_points=tune_points)
            if feature_map == "peters_pn" and hm_bases and hm_coeffs is not None:
                odd_blocks = []
                col = 0
                for (_, m), (re_b, im_b) in hm_bases.items():
                    width = re_b.rank + im_b.rank
                    if m % 2 == 1:
                        odd_blocks.append(hm_coeffs[:, col : col + width])
                    col += width
                if odd_blocks:
                    Y_odd = np.hstack(odd_blocks)
                    F_odd = space.features(X, spin_basis=spin_basis, feature_map="peters_pn_odd")
                    odd_scales, odd_tune_info = tune_scales(
                        F_odd, space.feature_groups(spin_basis, feature_map="peters_pn_odd"),
                        Y_odd, np.ones(Y_odd.shape[1]),
                        rbf_options["kernel"], max_points=tune_points,
                    )
        meta = {**meta, "amp_rank": amp_b.rank, "phase_rank": ph_b.rank,
                "tune": tune_info, "odd_tune": odd_tune_info}
        feature_opts = {
            "spin_basis": spin_basis,
            "scales": None if scales is None else scales.tolist(),
            "feature_map": feature_map,
            "odd_scales": None if odd_scales is None else odd_scales.tolist(),
        }
        return cls(space, t, amp_b, ph_b, X, coeffs, rbf_options, meta, feature_opts, circ,
                   hm_bases=hm_bases, hm_coeffs=hm_coeffs)

    @classmethod
    def fit(cls, train: WaveformSet, amp_rtol: float = 1e-4, phase_rtol: float = 1e-6,
            kernel: str = "quintic", degree: int | None = None,
            smoothing: float = 0.0, epsilon: float | None = None,
            neighbors: int | None = None, max_rank: int | None = None,
            decomposition: str = "direct", spin_basis: str | None = None,
            tune_scales: bool = False, circ_min_sep: float = 0.02,
            tune_points: int = 800, hm_rtol: float = 1e-4,
            feature_map: str | None = None) -> "Surrogate":
        rbf_options = {"kernel": kernel, "smoothing": smoothing}
        for key, val in (("degree", degree), ("epsilon", epsilon), ("neighbors", neighbors)):
            if val is not None:
                rbf_options[key] = val
        if tune_scales and (kernel not in _POLYHARMONIC or degree is not None or smoothing != 0.0):
            raise ValueError("scale tuning needs a polyharmonic kernel with default degree and no smoothing")
        if feature_map == "default":
            feature_map = None
        common = dict(amp_rtol=amp_rtol, phase_rtol=phase_rtol, rbf_options=rbf_options,
                      max_rank=max_rank, spin_basis=spin_basis, tune=tune_scales,
                      tune_points=tune_points, feature_map=feature_map)
        hm_bases, hm_coeffs, hm_ranks = cls._fit_higher_modes(train, hm_rtol, max_rank)
        meta = {
            "n_train": len(train), "amp_rtol": amp_rtol, "phase_rtol": phase_rtol,
            "hm_rtol": hm_rtol if hm_bases else None,
            "modes": [[int(l), int(m)] for l, m in train.modes],
            "hm_ranks": hm_ranks,
            "decomposition": decomposition,
            "feature_map": feature_map,
            "train_meta": {k: v for k, v in train.meta.items() if k not in ("failed", "gen_params")},
        }

        if decomposition == "direct":
            amp_weight = 1.0 / float(np.mean(train.amp**2))  # amplitude errors count as relative
            return cls._fit_component(train.space, train.t, train.params, train.amp, train.phase,
                                      amp_weight=amp_weight, meta=meta,
                                      hm_bases=hm_bases, hm_coeffs=hm_coeffs, **common)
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
        sel = thin_points(circ_space.features(Xc, spin_basis=spin_basis, feature_map=feature_map), circ_min_sep)
        circ = cls._fit_component(
            circ_space, train.t, Xc[sel], train.circ_amp[sel], train.circ_phase[sel],
            amp_weight=1.0 / float(np.mean(train.circ_amp**2)),
            meta={"n_train": int(len(sel)), "min_sep": circ_min_sep}, **common)
        d_lnamp = np.log(train.amp / train.circ_amp)
        d_phase = train.phase - train.circ_phase
        meta.update({"circ_n_train": int(len(sel)), "circ_amp_rank": circ.amp_basis.rank,
                     "circ_phase_rank": circ.phase_basis.rank})
        return cls._fit_component(train.space, train.t, train.params, d_lnamp, d_phase,
                                  amp_weight=1.0, meta=meta, circ=circ,
                                  hm_bases=hm_bases, hm_coeffs=hm_coeffs, **common)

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
        p_end = k + self.phase_basis.rank
        return self.amp_basis.reconstruct(c[:, :k]), self.phase_basis.reconstruct(c[:, k:p_end])

    def _eval_all(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], np.ndarray] | None]:
        X = self._as_matrix(X)
        if not np.all(self.space.contains(X)):
            raise ValueError("parameter point outside the training box; the surrogate does not extrapolate")
        c = self._rbf(self._features(X))
        k = self.amp_basis.rank
        p_end = k + self.phase_basis.rank
        a = self.amp_basis.reconstruct(c[:, :k])
        p = self.phase_basis.reconstruct(c[:, k:p_end])
        if self.circ is not None:
            ac, pc = self.circ._component(X[:, [self.space.names.index(n) for n in self.circ.space.names]])
            a, p = ac * np.exp(a), pc + p
        if not self.hm_bases:
            return a, p, None
        hm: dict[tuple[int, int], np.ndarray] = {}
        e1 = np.exp(-0.5j * p)
        e_cache: dict[int, np.ndarray] = {1: e1}

        def _exp_m(m: int) -> np.ndarray:
            if m not in e_cache:
                if m == 2:
                    e_cache[2] = e1 * e1
                elif m == 3:
                    e_cache[3] = _exp_m(2) * e1
                elif m == 4:
                    e2 = _exp_m(2)
                    e_cache[4] = e2 * e2
                else:
                    e_cache[m] = np.exp(-0.5j * m * p)
            return e_cache[m]

        col = p_end
        for lm in self._even_hm_modes:
            re_b, im_b = self.hm_bases[lm]
            re_co = re_b.reconstruct(c[:, col : col + re_b.rank])
            col += re_b.rank
            im_co = im_b.reconstruct(c[:, col : col + im_b.rank])
            col += im_b.rank
            hm[lm] = (re_co + 1j * im_co) * _exp_m(lm[1])
        if self._odd_hm_rbf is not None and self._odd_hm_modes:
            c_odd = self._odd_hm_rbf(self._odd_features(X))
            col_o = 0
            for lm in self._odd_hm_modes:
                re_b, im_b = self.hm_bases[lm]
                re_co = re_b.reconstruct(c_odd[:, col_o : col_o + re_b.rank])
                col_o += re_b.rank
                im_co = im_b.reconstruct(c_odd[:, col_o : col_o + im_b.rank])
                col_o += im_b.rank
                hm[lm] = (re_co + 1j * im_co) * _exp_m(lm[1])
        # Preserve deterministic ordering matching self.hm_bases.
        hm = {lm: hm[lm] for lm in self.hm_bases}
        return a, p, hm

    def evaluate(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Amplitude and phase arrays of shape (n, L) for the (2,2) mode at n parameter points."""
        X = self._as_matrix(X)
        if not np.all(self.space.contains(X)):
            raise ValueError("parameter point outside the training box; the surrogate does not extrapolate")
        a, p = self._component(X)
        if self.circ is None:
            return a, p
        ac, pc = self.circ._component(X[:, [self.space.names.index(n) for n in self.circ.space.names]])
        return ac * np.exp(a), pc + p

    def evaluate_modes(self, X) -> dict[tuple[int, int], np.ndarray]:
        """Complex multipoles ``{(l, m): array(n, L)}`` for all modes in ``self.modes``."""
        a, p, hm = self._eval_all(X)
        out: dict[tuple[int, int], np.ndarray] = {(2, 2): a * np.exp(-1j * p)}
        if hm:
            out.update(hm)
        return out

    def polarizations(self, inclination: float, phi_ref: float = 0.0, **params) -> tuple[np.ndarray, np.ndarray]:
        """Single-point ``(h_plus, h_cross)`` polarizations from all stored modes."""
        return self(**params).polarizations(inclination, phi_ref)

    def __call__(self, **params) -> Waveform:
        """Single waveform: ``sur(q=2.0, ecc=0.1, anomaly=1.0)``. Fixed parameters may be omitted."""
        missing = [n for n in self.space.names if n not in params]
        if missing:
            raise TypeError(f"missing parameters: {missing}")
        amp, phase, hm = self._eval_all([params])
        hm_one = None if not hm else {lm: arr[0] for lm, arr in hm.items()}
        return Waveform(self.t, amp[0], phase[0], 0.0, {**self.space.fixed, **params}, higher_modes=hm_one)

    # ---------------------------------------------------------------------- io

    def _state(self, prefix: str = ""):
        header = {"space": self.space.to_json(), "rbf_options": self.rbf_options,
                  "meta": self.meta, "feature_opts": self.feature_opts, "circ": None,
                  "hm_modes": None}
        arrays = {
            f"{prefix}t": self.t, f"{prefix}X_train": self.X_train, f"{prefix}coeffs": self.coeffs,
            f"{prefix}amp_mean": self.amp_basis.mean, f"{prefix}amp_vectors": self.amp_basis.vectors,
            f"{prefix}amp_sv": self.amp_basis.singular_values,
            f"{prefix}phase_mean": self.phase_basis.mean,
            f"{prefix}phase_vectors": self.phase_basis.vectors,
            f"{prefix}phase_sv": self.phase_basis.singular_values,
        }
        if self.hm_bases and self.hm_coeffs is not None:
            header["hm_modes"] = [[int(l), int(m)] for l, m in self.hm_bases]
            arrays[f"{prefix}hm_coeffs"] = self.hm_coeffs
            for (l, m), (re_b, im_b) in self.hm_bases.items():
                tag = f"{prefix}hm_{l}_{m}_"
                arrays[f"{tag}re_mean"] = re_b.mean
                arrays[f"{tag}re_vectors"] = re_b.vectors
                arrays[f"{tag}re_sv"] = re_b.singular_values
                arrays[f"{tag}im_mean"] = im_b.mean
                arrays[f"{tag}im_vectors"] = im_b.vectors
                arrays[f"{tag}im_sv"] = im_b.singular_values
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
        hm_bases = None
        hm_coeffs = None
        if header.get("hm_modes"):
            hm_bases = {}
            for l, m in header["hm_modes"]:
                tag = f"{prefix}hm_{l}_{m}_"
                re_b = SVDBasis(z[f"{tag}re_mean"], z[f"{tag}re_vectors"], z[f"{tag}re_sv"])
                im_b = SVDBasis(z[f"{tag}im_mean"], z[f"{tag}im_vectors"], z[f"{tag}im_sv"])
                hm_bases[(int(l), int(m))] = (re_b, im_b)
            hm_coeffs = z[f"{prefix}hm_coeffs"]
        return cls(ParamSpace.from_json(header["space"]), z[prefix + "t"], amp, phase,
                   z[prefix + "X_train"], z[prefix + "coeffs"], header["rbf_options"],
                   header["meta"], header.get("feature_opts"), circ,
                   hm_bases=hm_bases, hm_coeffs=hm_coeffs)

    @classmethod
    def load(cls, path: str | Path) -> "Surrogate":
        return read_checkpoint(path, lambda z: cls._from_state(json.loads(str(z["header"])), z))
