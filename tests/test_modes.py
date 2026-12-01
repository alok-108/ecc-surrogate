import numpy as np
import pytest

from eccsur import (
    ParamSpace,
    Surrogate,
    WaveformSet,
    from_coorbital,
    generate_set,
    k_to_mode,
    mismatch_white,
    mode_to_k,
    parse_modes,
    spin_weighted_ylm,
    synthesize_polarizations,
    time_grid,
    to_coorbital,
    toy_newtonian,
    validate,
)


def test_teob_mode_index_bijection():
    expected = {(2, 1): 0, (2, 2): 1, (3, 1): 2, (3, 2): 3, (3, 3): 4, (4, 4): 8, (5, 5): 13}
    for lm, k in expected.items():
        assert mode_to_k(*lm) == k
        assert k_to_mode(k) == lm
    assert parse_modes("33,21,44") == ((2, 2), (3, 3), (2, 1), (4, 4))
    with pytest.raises(ValueError):
        mode_to_k(1, 1)


def test_spin_weighted_ylm_orthonormality_and_face_on_limits():
    # Gauss-Legendre quadrature over x = cos(theta) in [-1, 1], azimuthal analytic check via m == m'.
    x, w = np.polynomial.legendre.leggauss(32)
    theta = np.arccos(x)
    modes = [(2, 2), (2, 1), (2, -1), (2, -2), (3, 3), (3, 2), (3, -3), (4, 4), (4, -4)]
    for l1, m1 in modes:
        y1 = spin_weighted_ylm(-2, l1, m1, theta, 0.0)
        for l2, m2 in modes:
            if m1 != m2:
                continue
            y2 = spin_weighted_ylm(-2, l2, m2, theta, 0.0)
            integral = float(2.0 * np.pi * np.sum(w * np.conj(y1) * y2).real)
            assert integral == pytest.approx(1.0 if l1 == l2 else 0.0, abs=1e-11)

    # Exact face-on (iota = 0) values.
    assert spin_weighted_ylm(-2, 2, 2, 0.0, 0.0) == pytest.approx(np.sqrt(5.0 / (4.0 * np.pi)), rel=1e-12)
    assert abs(spin_weighted_ylm(-2, 2, -2, 0.0, 0.0)) < 1e-14
    assert abs(spin_weighted_ylm(-2, 3, 3, 0.0, 0.0)) < 1e-14
    assert abs(spin_weighted_ylm(-2, 4, 4, 0.0, 0.0)) < 1e-14


def test_coorbital_invariance_to_phase_shift():
    wf = toy_newtonian(q=2.0, ecc=0.1, f0=0.01, dt=0.5, modes="22,21,33,44")
    phi0 = 1.37
    for (l, m), h_lm in wf.higher_modes.items():
        co1 = to_coorbital(h_lm, wf.phase, m)
        # Orbital rotation delta_Phi = phi0 / 2 rotates h_lm by exp(+i (m/2) phi0) and shifts phi22 by -phi0.
        co2 = to_coorbital(h_lm * np.exp(1j * 0.5 * m * phi0), wf.phase - phi0, m)
        np.testing.assert_allclose(co1, co2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(from_coorbital(co1, wf.phase, m), h_lm, rtol=1e-12, atol=1e-12)


def test_toy_odd_modes_vanish_at_equal_mass():
    wf = toy_newtonian(q=1.0, ecc=0.1, f0=0.01, dt=0.5, modes="22,21,33,44")
    assert np.max(np.abs(wf.mode(2, 1))) == 0.0
    assert np.max(np.abs(wf.mode(3, 3))) == 0.0
    assert np.max(np.abs(wf.mode(4, 4))) > 0.0
    r = wf.resample(time_grid(-400.0, 0.0, 1.0))
    assert np.all(np.isfinite(r.mode(2, 1))) and np.max(np.abs(r.mode(2, 1))) == 0.0


def test_multimode_surrogate_roundtrip_and_validation(tmp_path):
    sp = ParamSpace({"q": (1.0, 2.5), "ecc": (0.0, 0.1)}, {"chi1": 0.0, "chi2": 0.0, "anomaly": np.pi})
    grid = time_grid(-400.0, 0.0, 1.0)
    kw = {"f0": 0.01, "dt": 0.5}
    modes = ((2, 2), (2, 1), (3, 3), (4, 4))

    tr = generate_set(sp, sp.sample(50, "sobol", seed=1, include_corners=True),
                      "toy", grid, kw, verbose=False, modes=modes)
    te = generate_set(sp, sp.sample(10, "uniform", seed=9),
                      "toy", grid, kw, verbose=False, modes=modes)
    assert tr.modes == modes

    tr_path = tmp_path / "hm_train.npz"
    tr.save(tr_path)
    tr_back = WaveformSet.load(tr_path)
    assert tr_back.modes == modes
    np.testing.assert_allclose(tr_back.higher_modes[(3, 3)], tr.higher_modes[(3, 3)])

    sur = Surrogate.fit(tr_back, hm_rtol=1e-4)
    assert sur.modes == modes
    sur_path = tmp_path / "hm_sur.npz"
    sur.save(sur_path)
    sur_back = Surrogate.load(sur_path)
    assert sur_back.modes == modes

    # Exact consistency between saved/loaded multi-mode predictions.
    m1 = sur.evaluate_modes(te.params[:3])
    m2 = sur_back.evaluate_modes(te.params[:3])
    for lm in modes:
        np.testing.assert_allclose(m1[lm], m2[lm], rtol=1e-11, atol=1e-13)

    # Polarisation synthesis works directly from surrogate.
    hp, hc = sur_back.polarizations(np.pi / 3.0, q=2.0, ecc=0.05)
    assert hp.shape == grid.shape and hc.shape == grid.shape
    hp2, hc2 = synthesize_polarizations(sur_back(q=2.0, ecc=0.05).all_modes(), np.pi / 3.0)
    np.testing.assert_allclose(hp, hp2)
    np.testing.assert_allclose(hc, hc2)

    # Validation reports per-mode and inclined polarisation mismatches.
    rep = validate(sur_back, te, total_mass=60.0)
    for key in ("mismatch_mode_21", "mismatch_mode_33", "mismatch_mode_44",
                "mismatch_pol60_white", "mismatch_pol90_white", "mismatch_pol90_60Msun"):
        assert key in rep["summary"]
        assert rep["summary"][key]["median"] < 5e-4
