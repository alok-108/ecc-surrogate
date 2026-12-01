"""Checks against the real TEOBResumS-Dali module. Skipped when it is not installed."""

import numpy as np
import pytest

from eccsur.generators import check_eccentric_support, count_amplitude_bumps, teob_available, teob_dali

pytestmark = [
    pytest.mark.teob,
    pytest.mark.skipif(not teob_available(), reason="EOBRun_module (TEOBResumS Dali) not installed"),
]


def test_installed_teobresums_is_the_eccentric_dali_build():
    check_eccentric_support()


def test_teob_waveform_is_peak_aligned_and_resamplable():
    w = teob_dali(q=2.0, ecc=0.1, f0=0.004)
    assert np.all(np.isfinite(w.amp)) and np.all(np.isfinite(w.phase))
    assert w.t[0] < w.t_ref < w.t[-1]
    r = w.resample(np.arange(-3000.0, 50.0, 1.0))
    assert np.argmax(r.amp) == pytest.approx(3000, abs=2)
    assert count_amplitude_bumps(w) > 3


def test_teob_aligned_spin_runs():
    w = teob_dali(q=1.5, ecc=0.1, chi1=0.4, chi2=-0.2, f0=0.004)
    assert np.all(np.isfinite(w.amp))


def test_teob_higher_modes_and_polarizations_match_eobrun():
    import EOBRun_module

    from eccsur.metrics import mismatch_white
    from eccsur.modes import mode_to_k

    # 1. Equal-mass non-spinning: odd-m modes (2,1) and (3,3) vanish cleanly without NaNs.
    w_eq = teob_dali(q=1.0, ecc=0.1, f0=0.004, modes="22,21,33,44")
    assert w_eq.modes == ((2, 2), (2, 1), (3, 3), (4, 4))
    assert np.all(np.isfinite(w_eq.mode(2, 1))) and np.max(np.abs(w_eq.mode(2, 1))) < 1e-12
    assert np.all(np.isfinite(w_eq.mode(3, 3))) and np.max(np.abs(w_eq.mode(3, 3))) < 1e-12
    assert np.max(np.abs(w_eq.mode(4, 4))) > 0.0

    # 2. Unequal-mass aligned-spin: our spin-weighted Ylm synthesis must match TEOBResumS's hp, hc!
    # TEOBResumS.c calls compute_hpc with phi = pi/2 - coalescence_angle.
    iota, phi_c = np.pi / 3.0, 0.4
    modes = ((2, 2), (2, 1), (3, 3), (4, 4))
    w = teob_dali(q=2.5, ecc=0.1, chi1=0.3, chi2=-0.2, f0=0.004, modes=modes)
    hp_our, hc_our = w.polarizations(iota, np.pi / 2.0 - phi_c)

    pars = {
        "M": 1.0, "q": 2.5, "chi1": 0.3, "chi2": -0.2,
        "LambdaAl2": 0.0, "LambdaBl2": 0.0, "ecc": 0.1, "anomaly": np.pi, "ecc_freq": 3,
        "domain": 0, "use_geometric_units": "yes", "initial_frequency": 0.004,
        "interp_uniform_grid": "no", "inclination": iota, "coalescence_angle": phi_c,
        "use_mode_lm": [mode_to_k(l, m) for l, m in modes], "arg_out": "yes",
    }
    t_raw, hp_raw, hc_raw, _hlm, _dyn = EOBRun_module.EOBRunPy(pars)
    keep = np.concatenate([[True], np.diff(t_raw) > 0])
    hp_teob = np.asarray(hp_raw, dtype=float)[keep]
    hc_teob = np.asarray(hc_raw, dtype=float)[keep]
    # TEOBResumS geometric units uses amplitude_prefactor = -1 in compute_hpc.
    np.testing.assert_allclose(-hp_our, hp_teob, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(-hc_our, hc_teob, rtol=1e-10, atol=1e-12)
