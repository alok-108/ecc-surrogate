"""LOO-guided adaptive enrichment for polyharmonic RBF waveform surrogates.

Uniform quasi-random designs spend equal budget in low-error regions (small eccentricity,
moderate spin) and high-error pockets (high eccentricity near the box boundary, extreme
effective spins). Because polyharmonic interpolation provides exact leave-one-out (LOO)
residuals at every training node in one matrix inverse (Rippa's formula; see
``eccsur.surrogate.loo_errors``), we can target new model evaluations directly where the
surrogate is least accurate while enforcing space-filling separation in the tuned
anisotropic feature space.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from .dataset import WaveformSet, generate_set
from .sampling import ParamSpace
from .surrogate import Surrogate


def propose_points(
    sur: Surrogate,
    n_add: int,
    *,
    pool_size: int = 16384,
    beta: float = 0.5,
    k_nn: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Select ``n_add`` new parameter points combining local Rippa LOO error and fill distance.

    Each candidate ``x`` in a Sobol pool is scored by
    ``alpha(x) = r_hat(x)**beta * d(x)**(1 - beta)``, where ``r_hat(x)`` is the
    inverse-distance-weighted LOO residual of the ``k_nn`` nearest training points and
    ``d(x)`` is the distance to the nearest existing or already-selected point in the
    surrogate's (possibly spin-rotated and length-scale-tuned) feature space.

    Updating ``d(x)`` after each selection (kriging-believer greedy batching) spreads a
    parallel batch across distinct high-error pockets instead of clustering around one node.
    """
    if n_add <= 0:
        raise ValueError("n_add must be positive")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")

    r_train = sur.loo_residuals()
    F_train = sur._features(sur.X_train)
    C = sur.space.sample(max(pool_size, 4 * n_add), method="sobol", seed=seed)
    F_cand = sur._features(C)

    k = min(k_nn, len(F_train))
    tree = cKDTree(F_train)
    dists, idxs = tree.query(F_cand, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # Inverse-distance-weighted local LOO error field on candidates.
    w = 1.0 / (dists + 1e-12)
    r_hat = np.sum(w * r_train[idxs], axis=1) / np.sum(w, axis=1)
    d_fill = dists[:, 0].copy()

    r_scale = float(np.median(r_hat)) or 1.0
    d_scale = float(np.median(d_fill)) or 1.0
    r_term = (r_hat / r_scale) ** beta

    chosen: list[int] = []
    for _ in range(n_add):
        score = r_term * ((d_fill / d_scale) ** (1.0 - beta))
        if chosen:
            score[chosen] = -1.0
        idx = int(np.argmax(score))
        chosen.append(idx)
        d_new = np.linalg.norm(F_cand - F_cand[idx], axis=1)
        d_fill = np.minimum(d_fill, d_new)

    worst_i = int(np.argmax(r_train))
    diag = {
        "n_train": int(len(sur.X_train)),
        "n_add": int(n_add),
        "beta": float(beta),
        "loo_median": float(np.median(r_train)),
        "loo_p95": float(np.percentile(r_train, 95)),
        "loo_max": float(r_train[worst_i]),
        "worst_train_params": dict(zip(sur.space.names, map(float, sur.X_train[worst_i]))),
    }
    return C[chosen], diag


def targets_to_gen_params(
    train: WaveformSet,
    X_target: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[ParamSpace, np.ndarray]:
    """Map proposed target parameters in ``train.space`` to generator inputs.

    For generator-labelled sets this is the identity. For reference-time sets, ``e_ref`` is
    mapped back to the generator's starting eccentricity ``e0`` via an empirical interpolant
    fitted on ``(train.params, train.meta['gen_params'])``, while the starting anomaly ``l0``
    is drawn uniformly on ``[0, 2*pi)``.
    """
    X_target = np.atleast_2d(np.asarray(X_target, dtype=float))
    if "reference" not in train.meta or "gen_space" not in train.meta or "gen_params" not in train.meta:
        return train.space, X_target

    gen_space = ParamSpace.from_json(train.meta["gen_space"])
    X_gen_known = np.asarray(train.meta["gen_params"], dtype=float)
    rng = np.random.default_rng(seed)

    # Fit smooth inverse mapping (non-eccentric params, e_ref) -> e0 from existing dataset.
    other = [n for n in gen_space.names if n not in ("ecc", "anomaly")]
    ref_ecc_col = train.space.names.index("ecc")
    gen_ecc_col = gen_space.names.index("ecc")

    ref_other_cols = [train.space.names.index(n) for n in other]
    gen_other_cols = [gen_space.names.index(n) for n in other]

    # Normalise predictors onto [0, 1] for stable thin-plate-spline inversion.
    lo = np.array([train.space.bounds[n][0] for n in other] + [train.space.bounds["ecc"][0]])
    hi = np.array([train.space.bounds[n][1] for n in other] + [train.space.bounds["ecc"][1]])
    span = np.where(hi > lo, hi - lo, 1.0)

    X_fit = np.column_stack([train.params[:, ref_other_cols], train.params[:, ref_ecc_col]])
    y_fit = X_gen_known[:, gen_ecc_col]
    # Keep positive-eccentricity points plus a few zeros; deduplicate nearly identical predictors.
    U_fit = (X_fit - lo) / span
    inv_model = RBFInterpolator(U_fit, y_fit, kernel="thin_plate_spline", smoothing=1e-4)

    X_q = np.column_stack([X_target[:, ref_other_cols], X_target[:, ref_ecc_col]])
    U_q = (X_q - lo) / span
    e0_pred = inv_model(U_q)
    e0_lo, e0_hi = gen_space.bounds["ecc"]
    e0_pred = np.clip(e0_pred, e0_lo, e0_hi)
    # Zero target eccentricity stays zero.
    e0_pred = np.where(X_target[:, ref_ecc_col] <= 1e-6, 0.0, e0_pred)

    out = np.zeros((len(X_target), gen_space.dim), dtype=float)
    for k, j_gen in enumerate(gen_other_cols):
        out[:, j_gen] = X_target[:, ref_other_cols[k]]
    out[:, gen_ecc_col] = e0_pred
    if "anomaly" in gen_space.names:
        a_lo, a_hi = gen_space.bounds["anomaly"]
        out[:, gen_space.names.index("anomaly")] = rng.uniform(a_lo, a_hi, size=len(X_target))
    return gen_space, out


def _subset_waveform_set(ws: WaveformSet, keep: np.ndarray) -> WaveformSet:
    keep = np.asarray(keep, dtype=int)
    circ_amp = None if ws.circ_amp is None else ws.circ_amp[keep]
    circ_phase = None if ws.circ_phase is None else ws.circ_phase[keep]
    hm = None if not ws.higher_modes else {lm: arr[keep] for lm, arr in ws.higher_modes.items()}
    meta = dict(ws.meta)
    if "gen_params" in meta:
        meta["gen_params"] = [meta["gen_params"][i] for i in keep]
    return WaveformSet(
        ws.space, ws.params[keep], ws.t.copy(), ws.amp[keep], ws.phase[keep],
        meta, circ_amp, circ_phase, higher_modes=hm,
    )


def _filter_crowded(existing_F: np.ndarray, new_F: np.ndarray, min_sep: float) -> np.ndarray:
    """Indices of ``new_F`` staying at least ``min_sep`` from ``existing_F`` and each other.

    Polyharmonic RBF matrices become ill-conditioned when two nodes nearly coincide, which
    can happen in reference-time mode when a newly generated waveform's measured anomaly
    happens to land right next to an existing training point.
    """
    if min_sep <= 0.0 or len(new_F) == 0:
        return np.arange(len(new_F), dtype=int)
    active = existing_F
    keep: list[int] = []
    for i in range(len(new_F)):
        d_min = float(np.min(np.linalg.norm(active - new_F[i], axis=1)))
        if d_min >= min_sep:
            keep.append(i)
            active = np.vstack([active, new_F[i : i + 1]])
    return np.asarray(keep, dtype=int)


def refine_dataset(
    train: WaveformSet,
    sur: Surrogate,
    n_add: int,
    *,
    n_jobs: int = 1,
    beta: float = 0.5,
    pool_size: int = 16384,
    min_sep: float = 0.025,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[WaveformSet, dict]:
    """Generate ``n_add`` LOO-targeted waveforms and merge well-separated ones into ``train``."""
    X_target, diag = propose_points(sur, n_add, pool_size=pool_size, beta=beta, seed=seed)
    gen_space, X_gen = targets_to_gen_params(train, X_target, seed=seed + 1)

    backend = train.meta["backend"]
    gen_kwargs = dict(train.meta.get("gen_kwargs", {}))
    if "modes" in gen_kwargs:
        gen_kwargs["modes"] = tuple(tuple(lm) for lm in gen_kwargs["modes"])
    reference = train.meta.get("reference")
    ecc_max = train.space.bounds["ecc"][1] if (reference and "ecc" in train.space.bounds) else None

    if verbose:
        print(
            f"Adaptive refine: LOO median={diag['loo_median']:.2e}, max={diag['loo_max']:.2e}; "
            f"generating {n_add} targeted waveforms...",
            flush=True,
        )
    batch = generate_set(
        gen_space,
        X_gen,
        backend,
        train.t,
        gen_kwargs=gen_kwargs,
        n_jobs=n_jobs,
        verbose=verbose,
        reference=reference,
        ecc_max=ecc_max,
        modes=train.modes if len(train.modes) > 1 else None,
    )
    spin_basis = sur.feature_opts.get("spin_basis")
    feature_map = sur.feature_opts.get("feature_map")
    F_exist = train.space.features(train.params, spin_basis=spin_basis, feature_map=feature_map)
    F_batch = train.space.features(batch.params, spin_basis=spin_basis, feature_map=feature_map)
    keep = _filter_crowded(F_exist, F_batch, min_sep=min_sep)
    n_dropped = len(batch) - len(keep)
    if len(keep) == 0:
        merged = train
    else:
        merged = WaveformSet.concat([train, _subset_waveform_set(batch, keep)])
    diag["n_added_raw"] = int(len(batch))
    diag["n_dropped_crowded"] = int(n_dropped)
    diag["n_added_usable"] = int(len(keep))
    diag["n_total"] = int(len(merged))
    if verbose and n_dropped:
        print(f"  dropped {n_dropped}/{len(batch)} crowded points (min_sep={min_sep})", flush=True)
    return merged, diag
