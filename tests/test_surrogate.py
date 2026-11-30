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
    assert {"mismatch_white", "mismatch_psd", "l2_error"} <= set(rep["summary"])
    assert rep["timing"]["speedup_single_call"] > 0
