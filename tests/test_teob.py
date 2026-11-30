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
