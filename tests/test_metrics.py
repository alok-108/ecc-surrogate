import numpy as np
import pytest

from eccsur.metrics import aligo_psd_analytic, l2_error, mismatch_psd, mismatch_white


def _chirp(n=4096, shift=0):
    t = np.arange(n, dtype=float)
    env = np.exp(-0.5 * ((t - n / 2 - shift) / (n / 10)) ** 2)
    return env * np.exp(-1j * (0.05 * t + 2e-5 * t**2))


def test_white_mismatch_is_zero_for_identical_signals():
    h = _chirp()
    assert mismatch_white(h, h) == pytest.approx(0.0, abs=1e-12)


def test_white_mismatch_ignores_phase_and_whole_sample_shift():
    h = _chirp()
    assert mismatch_white(h, h * np.exp(1j * 0.7)) == pytest.approx(0.0, abs=1e-12)
    assert mismatch_white(h, np.roll(h, 37)) == pytest.approx(0.0, abs=1e-10)


def test_white_mismatch_detects_a_different_signal():
    h = _chirp()
    t = np.arange(len(h)) - len(h) / 2
    # a quadratic phase error cannot be removed by a time shift plus a constant phase
    assert mismatch_white(h, h * np.exp(-1j * 3e-6 * t**2)) > 1e-3


def test_psd_mismatch_self_and_phase():
    h = _chirp()
    assert mismatch_psd(h, h, dt=1.0, total_mass=60.0) == pytest.approx(0.0, abs=1e-12)
    assert mismatch_psd(h, h * np.exp(1j * 2.0), dt=1.0, total_mass=60.0) == pytest.approx(0.0, abs=1e-12)


def test_l2_error():
    h = _chirp()
    assert l2_error(h, h) == 0.0
    assert l2_error(h, 0.9 * h) == pytest.approx(0.5 * 0.01, rel=1e-12)


def test_aligo_psd_is_positive_with_a_bucket():
    f = np.linspace(10, 2000, 2000)
    s = aligo_psd_analytic(f)
    assert np.all(s > 0)
    assert 100 < f[np.argmin(s)] < 400
