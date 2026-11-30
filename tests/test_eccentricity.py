"""The toy model is Newtonian, so its Keplerian e(t) and mean anomaly l(t) are ground truth for e_gw and l_gw."""

import numpy as np
import pytest

from eccsur.eccentricity import EccentricityError, measure
from eccsur.generators import toy_newtonian

T_REF = -4000.0


def _truth(w, t):
    tt = w.t - w.t_ref
    return np.interp(t, tt, w.dyn["e"]), np.mod(np.interp(t, tt, w.dyn["mean_anomaly"]), 2 * np.pi)


def _angle_diff(a, b):
    return abs(np.angle(np.exp(1j * (a - b))))


@pytest.mark.parametrize("q,e0,l0", [(1.0, 0.3, 1.0), (2.0, 0.15, 4.0), (3.0, 0.05, 2.5), (2.5, 0.003, 5.0)])
def test_residual_frequency_method_recovers_newtonian_eccentricity(q, e0, l0):
    w = toy_newtonian(q=q, ecc=e0, anomaly=l0)
    c = toy_newtonian(q=q, ecc=0.0)
    e, ell = measure(w.t - w.t_ref, w.phase, T_REF, "residual_frequency", c.t - c.t_ref, c.phase)
    e_true, l_true = _truth(w, T_REF)
    assert e[0] == pytest.approx(e_true, rel=1e-3, abs=1e-5)
    assert _angle_diff(ell[0], l_true) < 0.1  # l_gw is a definition; it tracks Newtonian l closely


def test_frequency_method_works_for_moderate_eccentricity_only():
    w = toy_newtonian(q=1.0, ecc=0.3, anomaly=1.0)
    e, _ = measure(w.t - w.t_ref, w.phase, T_REF, "frequency")
    assert e[0] == pytest.approx(_truth(w, T_REF)[0], rel=1e-3)
    small = toy_newtonian(q=2.5, ecc=0.003, anomaly=5.0)
    with pytest.raises(EccentricityError):
        measure(small.t - small.t_ref, small.phase, T_REF, "frequency")


def test_mean_anomaly_advances_by_two_pi_per_radial_period():
    w = toy_newtonian(q=1.5, ecc=0.2, anomaly=0.0)
    c = toy_newtonian(q=1.5, ecc=0.0)
    ts = np.linspace(-5000, -1000, 400)
    _, ell = measure(w.t - w.t_ref, w.phase, ts, "residual_frequency", c.t - c.t_ref, c.phase)
    jumps = np.sum(np.diff(ell) < -np.pi)  # wraps from 2 pi back to 0 once per orbit
    _, l_true = _truth(w, ts)
    assert jumps == np.sum(np.diff(l_true) < -np.pi)


def test_circular_waveform_has_no_extrema():
    c = toy_newtonian(q=1.0, ecc=0.0)
    with pytest.raises(EccentricityError):
        measure(c.t - c.t_ref, c.phase, T_REF, "residual_frequency", c.t - c.t_ref, c.phase)


def test_time_outside_defined_range_raises():
    w = toy_newtonian(q=1.0, ecc=0.2)
    c = toy_newtonian(q=1.0, ecc=0.0)
    with pytest.raises(EccentricityError):
        measure(w.t - w.t_ref, w.phase, -1.0, "residual_frequency", c.t - c.t_ref, c.phase)
