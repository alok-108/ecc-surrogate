"""SEOBNRv5EHM backend: convention handling everywhere, live checks only where pyseobnr exists."""

import numpy as np
import pytest

from eccsur.generators import seobnr_available, standardize_modes, teob_available


def _chirp(sign: float):
    t = np.linspace(-1000.0, 30.0, 4000)
    phi = 0.02 * (t - t[0]) + 1e-6 * (t - t[0]) ** 2
    amp = 0.1 + np.exp(-(t / 40.0) ** 2)
    h22 = amp * np.exp(sign * 1j * phi)
    h21 = 0.1 * amp * np.exp(sign * 1j * 0.5 * phi)
    return t, amp, phi, {(2, 2): h22, (2, 1): h21}


@pytest.mark.parametrize("sign", [-1.0, +1.0])
def test_standardize_modes_fixes_rotation_sign_and_nu(sign):
    t, amp, phi, modes = _chirp(sign)
    nu = 0.2
    w = standardize_modes(t, modes, nu=nu)
    np.testing.assert_allclose(w.amp, amp / nu, rtol=1e-12)
    assert w.phase[-1] > w.phase[0]  # h22 = amp exp(-i phase) with increasing phase
    np.testing.assert_allclose(w.h22, (modes[(2, 2)] if sign < 0 else np.conj(modes[(2, 2)])) / nu, rtol=1e-10)
    # Higher modes are conjugated together with (2,2), so relative mode phases are preserved.
    expect21 = (modes[(2, 1)] if sign < 0 else np.conj(modes[(2, 1)])) / nu
    np.testing.assert_allclose(w.mode(2, 1), expect21, rtol=1e-10)
    assert w.t_ref == pytest.approx(0.0, abs=0.5)


needs_seob = pytest.mark.skipif(not seobnr_available(), reason="pyseobnr (SEOBNRv5EHM) not installed")


@pytest.mark.seobnr
@needs_seob
def test_seobnr_backend_conventions():
    from eccsur.generators import seobnrv5ehm

    w = seobnrv5ehm(q=2.0, ecc=0.1, anomaly=0.5, chi1=0.3, chi2=-0.2, f0=0.004, modes="22,21,33,44")
    assert w.modes == ((2, 2), (2, 1), (3, 3), (4, 4))
    assert np.all(np.isfinite(w.amp)) and np.all(np.diff(w.phase[: len(w.phase) // 2]) > 0)
    # h/nu convention: equal-ish mass peak r|h22|/(M nu) ~ 1.4-1.7 (NR: 0.40 / 0.25 at q = 1).
    assert 1.3 < w.amp.max() < 1.8
    assert w.t[0] - w.t_ref < -4000.0  # f0 = 0.004 covers the -4000 M training window
    r = w.resample(np.arange(-3000.0, 50.0, 1.0))
    assert np.argmax(r.amp) == pytest.approx(3000, abs=2)


@pytest.mark.seobnr
@needs_seob
@pytest.mark.skipif(not teob_available(), reason="TEOBResumS-Dali not installed")
def test_seobnr_and_teob_share_amplitude_normalisation():
    """Both backends store h/nu, so circular (2,2) peak amplitudes agree to a few percent."""
    from eccsur.generators import seobnrv5ehm, teob_dali

    for q in (1.0, 2.5):
        a_s = seobnrv5ehm(q=q, ecc=0.0, f0=0.004).amp.max()
        a_t = teob_dali(q=q, ecc=0.0, f0=0.004).amp.max()
        assert a_s == pytest.approx(a_t, rel=0.03)


def test_phase_branch_keeps_odd_modes_continuous_across_the_cut():
    """Initial arg h22 just either side of +-pi must give the same co-orbital odd-mode sign."""
    from eccsur.modes import to_coorbital

    t = np.linspace(-5000.0, 30.0, 6000)
    co = []
    for phi0 in (np.pi - 0.01, np.pi + 0.01):  # second one is stored by np.angle as -pi + 0.01
        phi = phi0 + 0.03 * (t - t[0])
        modes = {(2, 2): np.exp(-1j * phi), (2, 1): 0.1j * np.exp(-0.5j * phi)}
        w = standardize_modes(t, modes, phase0_center=np.pi)
        assert abs(w.phase[0] - phi0) < 1e-9
        co.append(to_coorbital(w.mode(2, 1), w.phase, 1)[0])
    assert np.real(co[0] * np.conj(co[1])) > 0  # same sign, not flipped
