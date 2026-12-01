import numpy as np
import pytest

from eccsur import (
    EmpiricalInterpolant,
    ParamSpace,
    RandomFourierSurrogate,
    SVDBasis,
    Surrogate,
    eccsur_frequency_domain_source_model,
    eccsur_time_domain_source_model,
    generate_set,
    time_grid,
    torch_available,
    validate,
)


@pytest.fixture(scope="module")
def v10_surrogate():
    gen = ParamSpace({"q": (1.0, 2.5), "ecc": (0.0, 0.14), "anomaly": (0.0, 2.0 * np.pi)},
                     {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
    grid = time_grid(-500.0, 0.0, 1.0)
    kw = {"f0": 0.009, "dt": 0.5}
    ref = {"t_ref": -500.0, "method": "residual_frequency"}
    X = gen.sample(72, "sobol", seed=5, include_corners=True)
    X = np.vstack([X, [[1.35, 0.0, 0.0], [1.75, 0.0, 0.0], [2.15, 0.0, 0.0]]])
    tr = generate_set(gen, X, "toy", grid, kw, verbose=False, reference=ref, ecc_max=0.11,
                      modes="22,33")
    te = generate_set(gen, gen.sample(12, "uniform", seed=19), "toy", grid, kw, verbose=False,
                      reference=ref, ecc_max=0.10, modes="22,33")
    return tr, te, Surrogate.fit(tr)


def test_empirical_interpolant_reconstructs_basis_span_exactly():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(40, 6)) @ rng.normal(size=(6, 150)) + 2.0
    basis = SVDBasis.fit(Y, rtol=1e-12)
    eim = basis.empirical_interpolant()
    assert isinstance(eim, EmpiricalInterpolant)
    assert eim.rank == 6
    assert len(set(eim.nodes.tolist())) == 6
    rec = eim.reconstruct_from_full(Y)
    np.testing.assert_allclose(rec, Y, rtol=1e-10, atol=1e-10)


def test_surrogate_empirical_nodes(v10_surrogate):
    _, _, sur = v10_surrogate
    en = sur.empirical_nodes()
    assert len(en["amp_times"]) == sur.amp_basis.rank
    assert len(en["phase_times"]) == sur.phase_basis.rank
    assert np.all((en["amp_times"] >= sur.t[0]) & (en["amp_times"] <= sur.t[-1]))


def test_bilby_td_and_fd_source_models_scaling_swap_and_bounds(v10_surrogate, tmp_path):
    _, _, sur = v10_surrogate
    path = tmp_path / "sur.npz"
    sur.save(path)

    # 1. Time-domain 1/D_L physical scaling and m1 <-> m2 component swap symmetry.
    t_arr = np.linspace(-0.2, 0.02, 512)
    td1 = eccsur_time_domain_source_model(
        t_arr, mass_1=40.0, mass_2=20.0, a_1=0.0, a_2=0.0,
        eccentricity=0.05, mean_anomaly=1.0, luminosity_distance=500.0,
        theta_jn=np.pi / 3.0, phase=0.2, surrogate=path,
    )
    td2 = eccsur_time_domain_source_model(
        t_arr, mass_1=20.0, mass_2=40.0, a_1=0.0, a_2=0.0,
        eccentricity=0.05, mean_anomaly=1.0, luminosity_distance=1000.0,
        theta_jn=np.pi / 3.0, phase=0.2, surrogate=sur,
    )
    assert td1 is not None and td2 is not None
    assert np.max(np.abs(td1["plus"])) > 0.0
    np.testing.assert_allclose(td1["plus"], 2.0 * td2["plus"], rtol=1e-12, atol=1e-30)
    np.testing.assert_allclose(td1["cross"], 2.0 * td2["cross"], rtol=1e-12, atol=1e-30)

    # 2. Frequency-domain 1/D_L scaling, minimum_frequency cutoff, and out-of-box returning None.
    f_arr = np.linspace(0.0, 512.0, 1025)
    fd1 = eccsur_frequency_domain_source_model(
        f_arr, mass_1=40.0, mass_2=20.0, a_1=0.0, a_2=0.0,
        eccentricity=0.05, mean_anomaly=1.0, luminosity_distance=500.0,
        theta_jn=np.pi / 3.0, phase=0.2, surrogate=sur, minimum_frequency=25.0,
    )
    fd2 = eccsur_frequency_domain_source_model(
        f_arr, mass_1=40.0, mass_2=20.0, a_1=0.0, a_2=0.0,
        eccentricity=0.05, mean_anomaly=1.0, luminosity_distance=1000.0,
        theta_jn=np.pi / 3.0, phase=0.2, surrogate=sur, minimum_frequency=25.0,
    )
    assert fd1 is not None and fd2 is not None
    assert np.all(fd1["plus"][f_arr < 25.0] == 0.0)
    assert np.max(np.abs(fd1["plus"])) > 0.0
    np.testing.assert_allclose(fd1["plus"], 2.0 * fd2["plus"], rtol=1e-12, atol=1e-35)

    # Out-of-box proposal (q = 10 > 2.5) must return None cleanly for Bilby samplers.
    oob = eccsur_frequency_domain_source_model(
        f_arr, mass_1=100.0, mass_2=10.0, a_1=0.0, a_2=0.0,
        eccentricity=0.05, mean_anomaly=1.0, luminosity_distance=500.0,
        theta_jn=0.5, phase=0.0, surrogate=sur,
    )
    assert oob is None


def test_random_fourier_surrogate_and_optional_torch(v10_surrogate):
    tr, te, _ = v10_surrogate
    rff = RandomFourierSurrogate.fit(tr, n_features=128, gamma=2.0, reg=1e-5, seed=0)
    rep = validate(rff, te, total_mass=60.0)
    assert np.isfinite(rep["summary"]["mismatch_white"]["median"])
    assert rep["summary"]["mismatch_white"]["median"] < 5e-2

    if torch_available():
        from eccsur import FNOSurrogate, NeuralSurrogate

        mlp = NeuralSurrogate.fit(tr, hidden_dim=32, n_blocks=1, n_fourier=8, epochs=15, seed=0)
        assert np.isfinite(validate(mlp, te)["summary"]["mismatch_white"]["median"])
        fno = FNOSurrogate.fit(tr, n_grid=64, modes=16, width=16, n_layers=2, epochs=10, seed=0)
        assert np.isfinite(validate(fno, te)["summary"]["mismatch_white"]["median"])
