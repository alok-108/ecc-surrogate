import numpy as np
import pytest

from eccsur.generators import count_amplitude_bumps, toy_newtonian


def test_toy_circular_amplitude_matches_quadrupole_formula():
    w = toy_newtonian(q=1.0, ecc=0.0, f0=0.004)
    nu, x0 = 0.25, (np.pi * 0.004) ** (2 / 3)
    assert w.amp[0] / (8 * np.sqrt(np.pi / 5) * nu * x0) == pytest.approx(1.0, rel=1e-9)


def test_toy_circular_duration_matches_peters_time():
    q, f0, a_end = 2.0, 0.004, 6.0
    nu = q / (1 + q) ** 2
    a0 = (np.pi * f0) ** (-2 / 3)
    expected = 5 / 256 * (a0**4 - a_end**4) / nu
    w = toy_newtonian(q=q, ecc=0.0, f0=f0, a_end=a_end)
    assert w.t_ref == pytest.approx(expected, rel=1e-8)


def test_toy_start_frequency():
    w = toy_newtonian(q=1.0, ecc=0.0, f0=0.004)
    mf = np.gradient(w.phase, w.t)[5] / (2 * np.pi)
    assert mf == pytest.approx(0.004, rel=1e-3)


def test_eccentric_waveform_has_one_bump_per_orbit_and_circular_has_none():
    circ = toy_newtonian(q=1.0, ecc=0.0, f0=0.004)
    ecc = toy_newtonian(q=1.0, ecc=0.2, f0=0.004)
    assert count_amplitude_bumps(circ) == 0
    assert count_amplitude_bumps(ecc) > 5
    assert np.all(np.diff(ecc.phase) > 0)


def test_eccentric_binary_merges_faster():
    assert toy_newtonian(q=1.0, ecc=0.3).t_ref < toy_newtonian(q=1.0, ecc=0.0).t_ref


def test_toy_rejects_spins_and_bad_inputs():
    with pytest.raises(ValueError):
        toy_newtonian(q=1.0, ecc=0.1, chi1=0.3)
    with pytest.raises(ValueError):
        toy_newtonian(q=0.5, ecc=0.1)
    with pytest.raises(ValueError):
        toy_newtonian(q=1.0, ecc=0.1, f0=0.2)


def test_resample_aligns_at_reference_time():
    w = toy_newtonian(q=1.5, ecc=0.1, f0=0.01)
    grid = np.arange(-400.0, 0.5, 1.0)
    r = w.resample(grid)
    assert r.t_ref == 0.0
    assert r.phase[-1] == pytest.approx(0.0, abs=1e-12)
    assert r.amp[-1] == pytest.approx(w.amp[-1], rel=1e-9)
    with pytest.raises(ValueError):
        w.resample(np.arange(-1e5, 0.5, 1.0))
