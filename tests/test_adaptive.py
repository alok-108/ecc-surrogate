import numpy as np

from eccsur import ParamSpace, Surrogate, generate_set, mismatch_white, propose_points, refine_dataset, time_grid


def test_propose_points_targets_high_loo_regions():
    sp = ParamSpace({"q": (1.0, 2.0), "ecc": (0.0, 0.12)}, {"chi1": 0.0, "chi2": 0.0, "anomaly": np.pi})
    grid = time_grid(-400.0, 0.0, 1.0)
    kw = {"f0": 0.01, "dt": 0.5}
    tr = generate_set(sp, sp.sample(36, "sobol", seed=1, include_corners=True), "toy", grid, kw, verbose=False)
    sur = Surrogate.fit(tr)

    X_new, diag = propose_points(sur, n_add=12, pool_size=4096, beta=0.6, seed=7)
    assert X_new.shape == (12, 2)
    assert np.all(sp.contains(X_new))
    assert diag["loo_max"] >= diag["loo_median"] > 0.0

    # Proposed points must stay mutually separated in feature space (no collapsing onto one node).
    F_new = sur._features(X_new)
    dists = np.linalg.norm(F_new[:, None, :] - F_new[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    assert np.min(dists) > 1e-3


def test_refine_dataset_improves_held_out_accuracy_and_supports_reference_mode():
    gen = ParamSpace({"q": (1.0, 2.0), "ecc": (0.0, 0.18), "anomaly": (0.0, 2.0 * np.pi)},
                     {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
    grid = time_grid(-500.0, 0.0, 1.0)
    kw = {"f0": 0.009, "dt": 0.5}
    ref = {"t_ref": -500.0, "method": "residual_frequency"}

    X0 = gen.sample(64, "sobol", seed=1, include_corners=True)
    # Interior circular anchors (q=1.0 and q=2.0 with ecc=0 are already in corners).
    X0 = np.vstack([X0, [[1.25, 0.0, 0.0], [1.5, 0.0, 0.0], [1.75, 0.0, 0.0]]])
    tr0 = generate_set(gen, X0, "toy", grid, kw, verbose=False, reference=ref, ecc_max=0.14)
    te = generate_set(gen, gen.sample(16, "uniform", seed=11), "toy", grid, kw, verbose=False,
                      reference=ref, ecc_max=0.13)

    sur0 = Surrogate.fit(tr0)
    a0, p0 = sur0.evaluate(te.params)
    mm0 = [mismatch_white(te.amp[i] * np.exp(-1j * te.phase[i]), a0[i] * np.exp(-1j * p0[i]))
           for i in range(len(te))]

    tr1, diag = refine_dataset(tr0, sur0, n_add=32, beta=0.5, pool_size=4096, seed=3, verbose=False)
    assert len(tr1) > len(tr0)
    assert tr1.circ_amp is not None and len(tr1.circ_amp) == len(tr1)
    assert diag["n_total"] == len(tr1)

    sur1 = Surrogate.fit(tr1)
    a1, p1 = sur1.evaluate(te.params)
    mm1 = [mismatch_white(te.amp[i] * np.exp(-1j * te.phase[i]), a1[i] * np.exp(-1j * p1[i]))
           for i in range(len(te))]
    assert np.median(mm1) < np.median(mm0)
