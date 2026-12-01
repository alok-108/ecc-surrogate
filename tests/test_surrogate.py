import json

import numpy as np
import pytest

from eccsur import ParamSpace, Surrogate, SVDBasis, WaveformSet, generate_set, mismatch_white, time_grid
from eccsur.cli import main

FIX = {"chi1": 0.0, "chi2": 0.0, "anomaly": np.pi}
GEN = {"f0": 0.01, "dt": 0.5}  # short toy waveforms (about 600 M) keep the tests fast
GRID = time_grid(-400.0, 0.0, 1.0)


@pytest.fixture(scope="module")
def space():
    return ParamSpace({"q": (1.0, 2.0), "ecc": (0.0, 0.1)}, FIX)


@pytest.fixture(scope="module")
def train(space):
    X = space.sample(60, "sobol", seed=1, include_corners=True)
    return generate_set(space, X, "toy", GRID, GEN, verbose=False)


@pytest.fixture(scope="module")
def test_set(space):
    X = space.sample(12, "uniform", seed=7)
    return generate_set(space, X, "toy", GRID, GEN, verbose=False)


@pytest.fixture(scope="module")
def sur(train):
    return Surrogate.fit(train)


def test_svd_basis_finds_exact_rank():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 200)) + 5.0
    b = SVDBasis.fit(Y, rtol=1e-10)
    assert b.rank == 3
    np.testing.assert_allclose(b.reconstruct(b.project(Y)), Y, atol=1e-10)


def test_param_space_sampling_and_periodic_features():
    sp = ParamSpace({"q": (1, 3), "anomaly": (0, 2 * np.pi)}, {"ecc": 0.1}, periodic=("anomaly",))
    X = sp.sample(50, "halton", seed=3, include_corners=True)
    assert np.all(sp.contains(X))
    assert len(sp.corners_unit()) == 2  # periodic axis contributes one corner value
    f = sp.features(np.array([[2.0, 0.0], [2.0, 2 * np.pi]]))
    np.testing.assert_allclose(f[0], f[1], atol=1e-12)
    assert sp.as_dicts(X[:1])[0]["ecc"] == 0.1
    with pytest.raises(ValueError):
        ParamSpace({"q": (2, 1)})


def test_waveform_set_roundtrip(tmp_path, train):
    path = tmp_path / "set.npz"
    train.save(path)
    back = WaveformSet.load(path)
    np.testing.assert_array_equal(back.amp, train.amp)
    assert back.space.names == train.space.names
    assert back.meta["backend"] == "toy"


def test_surrogate_reproduces_training_points(sur, train):
    amp, phase = sur.evaluate(train.params[:10])
    for i in range(10):
        h_true = train.amp[i] * np.exp(-1j * train.phase[i])
        h_sur = amp[i] * np.exp(-1j * phase[i])
        assert mismatch_white(h_true, h_sur) < 1e-7


def test_surrogate_accuracy_on_held_out_points(sur, test_set):
    amp, phase = sur.evaluate(test_set.params)
    mm = [mismatch_white(test_set.amp[i] * np.exp(-1j * test_set.phase[i]),
                         amp[i] * np.exp(-1j * phase[i])) for i in range(len(test_set))]
    # Small, easy toy box (short window, ecc <= 0.1); measured median ~2e-7, max ~7e-5.
    # This guards against regressions; it is not an accuracy claim for real waveforms.
    assert np.median(mm) < 1e-5
    assert np.max(mm) < 1e-3


def test_surrogate_save_load_and_call(tmp_path, sur):
    path = tmp_path / "sur.npz"
    sur.save(path)
    back = Surrogate.load(path)
    a = sur(q=1.3, ecc=0.05)
    b = back(q=1.3, ecc=0.05)
    np.testing.assert_allclose(a.amp, b.amp, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a.phase, b.phase, rtol=1e-12, atol=1e-12)
    assert a.params["anomaly"] == np.pi


def test_surrogate_refuses_to_extrapolate(sur):
    with pytest.raises(ValueError):
        sur(q=5.0, ecc=0.05)


def test_cli_end_to_end(tmp_path):
    common = ["--backend", "toy", "--bound", "q", "1", "2", "--bound", "ecc", "0", "0.1",
              "--fix", "chi1", "0", "--fix", "chi2", "0", "--f0", "0.01",
              "--t-start", "-400", "--t-end", "0", "--dt", "1"]
    tr, te = tmp_path / "train.npz", tmp_path / "test.npz"
    model, report = tmp_path / "sur.npz", tmp_path / "report.json"
    assert main(["generate", *common, "--n", "30", "--corners", "--out", str(tr)]) == 0
    assert main(["generate", *common, "--n", "5", "--method", "uniform", "--seed", "3", "--out", str(te)]) == 0
    assert main(["build", "--train", str(tr), "--out", str(model)]) == 0
    assert main(["validate", "--model", str(model), "--test", str(te), "--total-mass", "60",
                 "--json", str(report)]) == 0
    rep = json.loads(report.read_text())
    assert rep["n_test"] == 5
    assert {"mismatch_white", "mismatch_psd_60Msun", "l2_error"} <= set(rep["summary"])
    assert rep["timing"]["speedup_single_call"] > 0


def test_polar_features_collapse_at_zero_eccentricity_and_wrap_the_angle():
    sp = ParamSpace({"q": (1, 3), "ecc": (0, 0.2), "anomaly": (0, 2 * np.pi)}, polar=("ecc", "anomaly"))
    f = sp.features(np.array([[2.0, 0.0, 0.3], [2.0, 0.0, 5.0], [2.0, 0.1, 1.0], [2.0, 0.1, 1.0 + 2 * np.pi]]))
    assert f.shape == (4, 3)
    np.testing.assert_allclose(f[0], f[1])  # anomaly is irrelevant at e = 0
    np.testing.assert_allclose(f[2], f[3])  # and periodic
    assert sp.contains(np.array([[2.0, 0.1, 7.0]]))[0]
    assert not sp.contains(np.array([[2.0, 0.25, 1.0]]))[0]
    assert ParamSpace.from_json(sp.to_json()).polar == ("ecc", "anomaly")


@pytest.fixture(scope="module")
def ref_sets():
    """Labels are measured at t_ref = -600 M (window start), the anomaly is free."""
    gen = ParamSpace({"q": (1.0, 2.0), "ecc": (0.0, 0.2), "anomaly": (0.0, 2 * np.pi)},
                     {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
    grid = time_grid(-600.0, 0.0, 1.0)
    kw = {"f0": 0.008, "dt": 0.5}
    ref = {"t_ref": -600.0, "method": "residual_frequency"}
    Xtr = gen.sample(150, "sobol", seed=1, include_corners=True)
    Xtr = np.vstack([Xtr, [[1.25, 0.0, 0.0], [1.5, 0.0, 0.0], [1.75, 0.0, 0.0]]])
    train = generate_set(gen, Xtr, "toy", grid, kw, verbose=False, reference=ref, ecc_max=0.15)
    test = generate_set(gen, gen.sample(20, "uniform", seed=5), "toy", grid, kw, verbose=False,
                        reference=ref, ecc_max=0.14)
    return train, test


def test_reference_mode_relabels_with_measured_parameters(ref_sets):
    train, _ = ref_sets
    assert train.space.names == ("q", "ecc", "anomaly")
    assert train.space.polar == ("ecc", "anomaly")
    assert train.params[:, 1].max() <= 0.15
    assert np.any(train.params[:, 1] == 0.0)  # the explicit circular points
    assert train.meta["reference"]["t_ref"] == -600.0
    assert len(train.meta["gen_params"]) == len(train)


def test_reference_mode_surrogate_accuracy(ref_sets):
    train, test = ref_sets
    sur = Surrogate.fit(train)
    amp, phase = sur.evaluate(test.params)
    mm = [mismatch_white(test.amp[i] * np.exp(-1j * test.phase[i]), amp[i] * np.exp(-1j * phase[i]))
          for i in range(len(test))]
    # 3-D box with a free anomaly on the toy model; measured median ~5e-8, max ~4e-6.
    # Guards against regressions only.
    assert np.median(mm) < 1e-6
    assert np.max(mm) < 1e-4
    w = sur(q=1.4, ecc=0.05, anomaly=2.0)
    assert w.params["ecc"] == 0.05 and np.isfinite(w.amp).all()


def test_reference_sets_store_quasi_circular_twins(ref_sets, tmp_path):
    train, _ = ref_sets
    assert train.circ_amp.shape == train.amp.shape
    circular = train.params[:, 1] == 0.0
    np.testing.assert_allclose(train.amp[circular], train.circ_amp[circular])
    train.save(tmp_path / "s.npz")
    back = WaveformSet.load(tmp_path / "s.npz")
    np.testing.assert_array_equal(back.circ_phase, train.circ_phase)


def test_circ_residual_surrogate(ref_sets, tmp_path):
    train, test = ref_sets
    sur = Surrogate.fit(train, decomposition="circ_residual")
    assert sur.decomposition == "circ_residual" and sur.circ.space.names == ("q",)
    amp, phase = sur.evaluate(test.params)
    mm = [mismatch_white(test.amp[i] * np.exp(-1j * test.phase[i]), amp[i] * np.exp(-1j * phase[i]))
          for i in range(len(test))]
    assert np.median(mm) < 1e-6 and np.max(mm) < 1e-4
    sur.save(tmp_path / "c.npz")
    back = Surrogate.load(tmp_path / "c.npz")
    a2, p2 = back.evaluate(test.params[:3])
    np.testing.assert_allclose(a2, amp[:3], rtol=1e-10)
    np.testing.assert_allclose(p2, phase[:3], atol=1e-9)


def test_circ_residual_needs_twins(train):
    with pytest.raises(ValueError):
        Surrogate.fit(train, decomposition="circ_residual")


def test_loo_errors_match_brute_force():
    from scipy.interpolate import RBFInterpolator

    from eccsur.surrogate import loo_errors

    rng = np.random.default_rng(1)
    F = rng.random((40, 2))
    Y = np.column_stack([np.sin(3 * F[:, 0]) + F[:, 1] ** 2])
    E = loo_errors(F, Y, "quintic")
    for i in (0, 17, 39):
        m = np.arange(40) != i
        brute = Y[i] - RBFInterpolator(F[m], Y[m], kernel="quintic")(F[i : i + 1])[0]
        np.testing.assert_allclose(E[i], brute, rtol=1e-8, atol=1e-12)


def test_tuned_scales_lower_the_leave_one_out_error(ref_sets):
    train, _ = ref_sets
    sur = Surrogate.fit(train, tune_scales=True)
    tune = sur.meta["tune"]
    assert tune["loo_after"] <= tune["loo_before"]
    assert np.isclose(np.exp(np.mean(np.log(tune["group_scales"]))), 1.0)
    with pytest.raises(ValueError):
        Surrogate.fit(train, kernel="gaussian", epsilon=1.0, tune_scales=True)


def test_spin_basis_features_and_groups():
    sp = ParamSpace({"q": (1, 3), "chi1": (-0.5, 0.5), "chi2": (-0.5, 0.5), "ecc": (0, 0.2),
                     "anomaly": (0, 2 * np.pi)}, polar=("ecc", "anomaly"))
    X = np.array([[2.0, 0.5, -0.5, 0.1, 1.0]])
    f = sp.features(X, spin_basis="eff")
    chi_eff, chi_a = (2 * 0.5 - 0.5) / 3, 0.5
    np.testing.assert_allclose(f[0, 1:3], [chi_eff + 0.5, 0.5 + chi_a])
    for basis in (None, "eff"):
        assert len(sp.feature_groups(basis)) == sp.features(X, spin_basis=basis).shape[1]
    assert sp.without(("ecc", "anomaly")).names == ("q", "chi1", "chi2")


def test_peters_pn_feature_map_smooth_at_zero_and_roundtrips(ref_sets, tmp_path):
    from eccsur import peters_flux_enhancement

    # Analytic Peters (1964) small-e Taylor check: F(e) - 1 = (157/24) e^2 + O(e^4)
    assert peters_flux_enhancement(0.0) == 0.0
    np.testing.assert_allclose(peters_flux_enhancement(1e-4), (157.0 / 24.0) * 1e-8, rtol=1e-6)

    sp = ParamSpace({"q": (1, 3), "chi1": (-0.5, 0.5), "chi2": (-0.5, 0.5),
                     "ecc": (0, 0.2), "anomaly": (0, 2 * np.pi)}, polar=("ecc", "anomaly"))
    X = np.array([
        [2.0, 0.3, -0.2, 0.0, 0.5],
        [2.0, 0.3, -0.2, 0.0, 4.9],
        [2.0, 0.3, -0.2, 0.15, 1.2],
        [2.0, 0.3, -0.2, 0.15, 1.2 + 2 * np.pi],
    ])
    F = sp.features(X, feature_map="peters_pn")
    assert F.shape == (4, 6)
    assert len(sp.feature_groups(feature_map="peters_pn")) == 6
    np.testing.assert_allclose(F[0], F[1], atol=1e-12)  # smooth & anomaly-invariant at e = 0
    np.testing.assert_allclose(F[2], F[3], atol=1e-12)  # periodic in anomaly
    assert F[0, -1] == 0.0 and 0.0 < F[2, -1] < 1.0

    # End-to-end fit + tune_scales + save/load + refine on ref_sets
    train, test = ref_sets
    sur = Surrogate.fit(train, feature_map="peters_pn", tune_scales=True)
    assert sur.feature_opts["feature_map"] == "peters_pn"
    assert sur.meta["tune"]["loo_after"] <= sur.meta["tune"]["loo_before"]
    a1, p1 = sur.evaluate(test.params)
    mm = [mismatch_white(test.amp[i] * np.exp(-1j * test.phase[i]), a1[i] * np.exp(-1j * p1[i]))
          for i in range(len(test))]
    assert np.median(mm) < 1e-6 and np.max(mm) < 1e-4
    path = tmp_path / "sur_peters.npz"
    sur.save(path)
    back = Surrogate.load(path)
    a2, p2 = back.evaluate(test.params[:4])
    np.testing.assert_allclose(a2, a1[:4], rtol=1e-12)
    np.testing.assert_allclose(p2, p1[:4], atol=1e-12)
    assert np.all(np.isfinite(back.loo_residuals()))


def test_peters_pn_multimode_parity_split_save_load(tmp_path):
    """Odd-m modes use the antisymmetric delta=(q-1)/(q+1) manifold without q=1 blowup."""
    gen = ParamSpace({"q": (1.0, 2.0), "ecc": (0.0, 0.14), "anomaly": (0.0, 2 * np.pi)},
                     {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
    grid = time_grid(-500.0, 0.0, 1.0)
    kw = {"f0": 0.008, "dt": 0.5}
    ref = {"t_ref": -500.0, "method": "residual_frequency"}
    modes = ((2, 2), (2, 1), (3, 3), (4, 4))
    Xtr = gen.sample(70, "sobol", seed=2, include_corners=True)
    Xtr = np.vstack([Xtr, [[1.25, 0.0, 0.0], [1.6, 0.0, 0.0]]])
    train = generate_set(gen, Xtr, "toy", grid, kw, verbose=False, reference=ref, ecc_max=0.12, modes=modes)
    test = generate_set(gen, gen.sample(8, "uniform", seed=9), "toy", grid, kw, verbose=False,
                        reference=ref, ecc_max=0.11, modes=modes)
    sur = Surrogate.fit(train, feature_map="peters_pn", tune_scales=True, tune_points=100)
    assert sur._odd_hm_rbf is not None
    assert set(sur._odd_hm_modes) == {(2, 1), (3, 3)}
    assert set(sur._even_hm_modes) == {(4, 4)}
    m1 = sur.evaluate_modes(test.params)
    for lm in ((2, 1), (3, 3), (4, 4)):
        mms = [mismatch_white(test.higher_modes[lm][i], m1[lm][i])
               for i in range(len(test))
               if np.linalg.norm(test.higher_modes[lm][i]) > 1e-2 * np.linalg.norm(test.amp[i])]
        assert np.median(mms) < 1e-4
        assert np.max(mms) < 1e-2
    path = tmp_path / "hm_peters.npz"
    sur.save(path)
    back = Surrogate.load(path)
    assert back._odd_hm_rbf is not None
    m2 = back.evaluate_modes(test.params[:3])
    for lm in modes:
        np.testing.assert_allclose(m2[lm], m1[lm][:3], rtol=1e-11, atol=1e-12)
