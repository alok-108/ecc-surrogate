import numpy as np
import pytest

from eccsur import (
    ParamSpace,
    Surrogate,
    aligo_psd_analytic,
    aplus_psd,
    ce_psd,
    cutler_vallisneri_bias,
    distinguishability_threshold,
    et_d_psd,
    evolve_ecc_peters,
    fisher_analysis,
    generate_set,
    measure_at_frequency,
    mismatch_real_psd,
    time_grid,
    toy_newtonian,
)


@pytest.fixture(scope="module")
def ref_hm_surrogate():
    gen = ParamSpace({"q": (1.0, 2.5), "ecc": (0.0, 0.16), "anomaly": (0.0, 2.0 * np.pi)},
                     {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
    grid = time_grid(-600.0, 0.0, 1.0)
    kw = {"f0": 0.008, "dt": 0.5}
    ref = {"t_ref": -600.0, "method": "residual_frequency"}
    X = gen.sample(110, "sobol", seed=2, include_corners=True)
    X = np.vstack([X, [[1.35, 0.0, 0.0], [1.75, 0.0, 0.0], [2.15, 0.0, 0.0]]])
    ws = generate_set(gen, X, "toy", grid, kw, verbose=False, reference=ref, ecc_max=0.12,
                      modes="22,21,33,44")
    return Surrogate.fit(ws)


def test_detector_psd_hierarchy():
    f5 = np.array([5.0])
    f10 = np.array([10.0])
    f100 = np.array([100.0])
    # At 5 Hz ET-D xylophone beats Cosmic Explorer, and both crush A+.
    assert et_d_psd(f5)[0] < ce_psd(f5)[0] < aplus_psd(f5)[0]
    # At 10 Hz both 3G detectors are orders of magnitude quieter than A+.
    assert max(et_d_psd(f10)[0], ce_psd(f10)[0]) < 1e-3 * aplus_psd(f10)[0]
    # At 100 Hz 3G detectors beat A+, which beats design aLIGO.
    assert ce_psd(f100)[0] < et_d_psd(f100)[0] < aplus_psd(f100)[0] < aligo_psd_analytic(f100)[0]


def test_mismatch_real_psd_identity_and_shift_invariance():
    wf = toy_newtonian(q=1.8, ecc=0.05, f0=0.01, dt=0.5, modes="22,21,33,44").resample(time_grid(-400.0, 0.0, 1.0))
    hp, _ = wf.polarizations(np.pi / 3.0)
    assert mismatch_real_psd(hp, hp, 1.0, 60.0) == pytest.approx(0.0, abs=1e-12)
    # Pad both ends so shifting by 5 samples does not clip the inspiral peak at t=0.
    pad = np.pad(hp, (10, 10))
    shifted = np.roll(pad, 5)
    assert mismatch_real_psd(pad, shifted, 1.0, 60.0, taper=1) == pytest.approx(0.0, abs=1e-12)


def test_peters_evolution_and_measure_at_frequency():
    # Small-eccentricity analytic scaling e2 / e1 -> (f1 / f2)^(19/18).
    e1 = 1e-4
    e2 = evolve_ecc_peters(e1, 10.0, 20.0)
    assert e2 == pytest.approx(e1 * (10.0 / 20.0) ** (19.0 / 18.0), rel=1e-5)
    # Exact reversibility.
    assert evolve_ecc_peters(evolve_ecc_peters(0.15, 10.0, 30.0), 30.0, 10.0) == pytest.approx(0.15, rel=1e-10)

    # Direct measurement at physical frequency matches Keplerian dyn['e'] on the toy model.
    wf = toy_newtonian(q=1.5, ecc=0.12, anomaly=1.0, f0=0.005, dt=0.5)
    circ = toy_newtonian(q=1.5, ecc=0.0, anomaly=0.0, f0=0.005, dt=0.5)
    res = measure_at_frequency(
        wf.t - wf.t_ref, wf.phase, total_mass=60.0, f_ref_hz=25.0,
        method="residual_frequency", circ_t=circ.t - circ.t_ref, circ_phase=circ.phase,
    )
    assert not res["extrapolated"]
    e_true = float(np.interp(res["t_ref_M"], wf.t - wf.t_ref, wf.dyn["e"]))
    assert res["e_gw"] == pytest.approx(e_true, rel=1e-3)


def test_fisher_snr_scaling_and_circular_limit(ref_hm_surrogate):
    # Circular null limit (e = 0) must remain completely non-singular in Cartesian (e_x, e_y).
    p_zero = {"q": 1.8, "ecc": 0.0, "anomaly": 0.0}
    r20 = fisher_analysis(ref_hm_surrogate, p_zero, total_mass=60.0, snr=20.0, psd="aligo")
    r40 = fisher_analysis(ref_hm_surrogate, p_zero, total_mass=60.0, snr=40.0, psd="aligo")
    assert np.isfinite(r20.sigma_e) and r20.sigma_e > 0.0
    for rho in r20.correlations.values():
        assert abs(rho) <= 1.0 + 1e-9
    assert r40.sigma_e == pytest.approx(0.5 * r20.sigma_e, rel=1e-10)
    assert r40.e_min_3sigma == pytest.approx(0.5 * r20.e_min_3sigma, rel=1e-10)

    # Finite eccentricity and multi-mode inclination check.
    p_ecc = {"q": 2.0, "ecc": 0.04, "anomaly": 1.0}
    r_22 = fisher_analysis(ref_hm_surrogate, p_ecc, total_mass=60.0, snr=20.0, psd="aplus",
                           inclination=np.pi / 3.0, use_modes=((2, 2),))
    r_hm = fisher_analysis(ref_hm_surrogate, p_ecc, total_mass=60.0, snr=20.0, psd="aplus",
                           inclination=np.pi / 3.0)
    assert np.isfinite(r_hm.sigma_e) and r_hm.sigma_e > 0.0
    assert np.isfinite(r_22.sigma_e) and r_22.sigma_e > 0.0

    # Distinguishability lower bound check.
    dist = distinguishability_threshold(ref_hm_surrogate, p_zero, total_mass=60.0, snr=20.0, psd="aligo")
    assert np.isfinite(dist["e_distinguishable"]) and dist["e_distinguishable"] > 0.0


def test_cutler_vallisneri_bias_scaling(ref_hm_surrogate):
    base = {"q": 1.6}
    b20 = cutler_vallisneri_bias(ref_hm_surrogate, base, [0.0, 0.02, 0.05], total_mass=60.0, snr=20.0, psd="aligo")
    b40 = cutler_vallisneri_bias(ref_hm_surrogate, base, [0.0, 0.02, 0.05], total_mass=60.0, snr=40.0, psd="aligo")

    # Zero residual eccentricity gives zero bias.
    assert abs(b20["rows"][0]["delta_M_chirp"]) < 1e-12
    # Systematic bias is SNR-independent; bias-to-stat ratio doubles when SNR doubles.
    assert b40["rows"][2]["delta_M_chirp"] == pytest.approx(b20["rows"][2]["delta_M_chirp"], rel=1e-8)
    assert b40["rows"][2]["bias_ratio_M_chirp"] == pytest.approx(2.0 * b20["rows"][2]["bias_ratio_M_chirp"], rel=1e-8)
    # Larger eccentricity produces larger mismatch vs circular template.
    assert b20["rows"][2]["mismatch_vs_circ"] > b20["rows"][1]["mismatch_vs_circ"] > 0.0
