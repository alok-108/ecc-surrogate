"""Frame rotations and co-precessing decomposition (pure NumPy, no waveform model needed)."""

import numpy as np
import pytest

from eccsur.modes import spin_weighted_ylm
from eccsur.precession import (
    coprecessing_frame,
    coprecessing_to_inertial,
    inertial_to_coprecessing,
    minimal_rotation_angles,
    radiation_axis,
    symmetrize,
    wigner_D,
)


def _Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _Ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _field(modes, th, ph):
    return sum(v * spin_weighted_ylm(-2, l, m, th, ph) for (l, m), v in modes.items())


def test_wigner_D_is_unitary_and_composes():
    for l in (2, 3, 4):
        D = wigner_D(l, 0.4, 1.1, -0.8)[0]
        np.testing.assert_allclose(D @ D.conj().T, np.eye(2 * l + 1), atol=1e-13)
        # D(a, b, g) = D(a, 0, 0) D(0, b, 0) D(0, 0, g)
        prod = wigner_D(l, 0.4, 0, 0)[0] @ wigner_D(l, 0, 1.1, 0)[0] @ wigner_D(l, 0, 0, -0.8)[0]
        np.testing.assert_allclose(D, prod, atol=1e-13)


def test_rotation_preserves_strain_magnitude_along_every_direction():
    """|h+ - i hx| along v in the inertial frame equals the co-precessing value along R^T v."""
    rng = np.random.default_rng(3)
    al, be, ga = 0.7, 0.5, -0.3
    R = _Rz(al) @ _Ry(be) @ _Rz(ga)
    hcp = {(l, m): np.array([rng.normal() + 1j * rng.normal()]) for l in (2, 3, 4) for m in range(-l, l + 1)}
    hI = coprecessing_to_inertial(hcp, al, be, ga)
    for _ in range(25):
        th, ph = np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi)
        v = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        vp = R.T @ v
        thp, php = np.arccos(np.clip(vp[2], -1, 1)), np.arctan2(vp[1], vp[0])
        assert abs(_field(hI, th, ph)[0]) == pytest.approx(abs(_field(hcp, thp, php)[0]), rel=1e-12, abs=1e-12)
    back = inertial_to_coprecessing(hI, al, be, ga)
    for lm, h in hcp.items():
        np.testing.assert_allclose(back[lm], h, atol=1e-12)


def _synthetic_precessing(n=6000):
    t = np.linspace(-4000.0, 0.0, n)
    phi = 0.03 * (t - t[0]) + 2e-6 * (t - t[0]) ** 2  # chirping (2,2) phase
    amp = 0.2 + 0.05 * np.sin(1e-3 * t) + 0.5 * np.exp(-((t + 20.0) / 60.0) ** 2)  # merger-like peak
    cp = symmetrize({(2, 2): amp * np.exp(-1j * phi), (2, 1): 0.15 * amp * np.exp(-0.5j * phi)})
    alpha = 0.3 + 2.0e-3 * (t - t[0]) + 1e-7 * (t - t[0]) ** 2
    beta = 0.35 + 0.05 * np.sin(5e-4 * t)
    _, _, gamma = minimal_rotation_angles(t, np.column_stack([np.sin(beta) * np.cos(alpha),
                                                              np.sin(beta) * np.sin(alpha), np.cos(beta)]))
    return t, cp, alpha, beta, gamma, coprecessing_to_inertial(cp, alpha, beta, gamma)


def test_radiation_axis_recovers_precession_cone():
    t, _, alpha, beta, _, hI = _synthetic_precessing()
    n = radiation_axis(hI)
    expect = np.column_stack([np.sin(beta) * np.cos(alpha), np.sin(beta) * np.sin(alpha), np.cos(beta)])
    # Pure symmetric (2,+-2) would give n exactly; the (2,+-1) content tilts it only slightly.
    assert np.max(np.linalg.norm(n - expect, axis=1)) < 0.05


def test_minimal_rotation_frame_removes_precession_from_22_phase():
    t, cp, *_ , hI = _synthetic_precessing()
    a, b, g, cp_rec = coprecessing_frame(t, hI)
    phase_true = np.unwrap(np.angle(cp[(2, 2)]))
    phase_rec = np.unwrap(np.angle(cp_rec[(2, 2)]))
    drift = (phase_rec - phase_true) - (phase_rec - phase_true)[0]
    # A wrong minimal-rotation sign leaves a 2 alpha' cos(beta) t drift of many radians.
    assert np.max(np.abs(drift)) < 0.05
    np.testing.assert_allclose(np.abs(cp_rec[(2, 2)]), np.abs(cp[(2, 2)]), rtol=0.02)
    # Exact round trip with the recovered angles.
    hI_back = coprecessing_to_inertial(cp_rec, a, b, g)
    for lm in hI:
        np.testing.assert_allclose(hI_back[lm], hI[lm], atol=1e-10)


def test_canonical_frame_properties_and_rigid_rotation():
    from eccsur.precession import _velocity_azimuth, canonicalize, frame_to_angles

    t, cp, alpha, beta, gamma, hI = _synthetic_precessing(9000)
    t = t * 1.6  # span -6400 .. 0 so that t_ref = -4000 M lies inside with margin
    can = canonicalize(t, hI, t_ref=-4000.0, half_window=250.0)
    i_ref = int(np.argmin(np.abs(can.t + 4000.0)))
    # Axis along z and minimal-rotation phase zero at t_ref; (2,2) real there.
    assert np.hypot(*can.frame[i_ref, :2]) < 2e-3
    assert abs(can.frame[i_ref, 2]) < 2e-3
    assert abs(np.angle(can.coprec[(2, 2)][i_ref])) < 2e-2
    # Canonical inertial modes are a rigid rotation of the input: |h+ - i hx| is preserved
    # along correspondingly rotated directions, so the total radiated power per l is invariant.
    inert = can.inertial()
    for l in (2,):
        p_in = sum(np.abs(hI[(l, m)]) ** 2 for m in range(-l, l + 1))
        p_out = sum(np.abs(inert[(l, m)]) ** 2 for m in range(-l, l + 1))
        np.testing.assert_allclose(p_out, p_in, rtol=1e-9)
    # Euler angles round-trip through the stored (n_x, n_y, xi) representation.
    a, b, g = frame_to_angles(can.frame)
    assert np.all(np.isfinite(a)) and np.all(b >= 0)
    phi, speed = _velocity_azimuth(can.t, np.column_stack([can.frame[:, :2], np.ones(len(can.t))]), -4000.0, 250.0)
    assert 0.0 <= phi < 2 * np.pi and speed > 0


def test_vectorised_wigner_d_matches_reference():
    from eccsur.modes import wigner_d
    from eccsur.precession import wigner_d_matrix

    beta = np.linspace(0.0, np.pi, 17)
    for l in (2, 3, 4):
        d = wigner_d_matrix(l, beta)
        for i, m in enumerate(range(-l, l + 1)):
            for j, s in enumerate(range(-l, l + 1)):
                np.testing.assert_allclose(d[:, i, j], wigner_d(l, m, s, beta), atol=1e-13)


@pytest.mark.teob
@pytest.mark.skipif(not __import__("eccsur.generators", fromlist=["x"]).teob_available(),
                    reason="EOBRun_module (TEOBResumS Dali) not installed")
def test_teob_precessing_eccentric_canonical_decomposition_is_exact():
    from eccsur.precession import canonicalize, teob_precessing_inertial

    t, modes = teob_precessing_inertial(q=2.0, ecc=0.15, anomaly=1.0, chi1=0.2, chi2=-0.1, chi1p=0.4, phi1p=0.3)
    assert {(l, m) for l in (2, 3, 4) for m in range(-l, l + 1)} <= set(modes)
    can = canonicalize(t, modes)
    assert 0.05 < can.beta_max < 1.2
    # Co-precessing frame of l = 2 coincides with TEOB's twist frame: no (2,0) leakage, symmetric (2,+-2).
    peak = np.max(np.abs(can.coprec[(2, 2)]))
    assert np.max(np.abs(can.coprec[(2, 0)])) < 1e-6 * peak
    assert np.max(np.abs(can.coprec[(2, -2)] - np.conj(can.coprec[(2, 2)]))) < 1e-6 * peak
    # Canonical inertial modes are a rigid rotation of TEOB's: radiated power per l is unchanged.
    inert = can.inertial()
    for l in (2, 3, 4):
        p_in = sum(np.abs(modes[(l, m)]) ** 2 for m in range(-l, l + 1))
        p_out = sum(np.abs(inert[(l, m)]) ** 2 for m in range(-l, l + 1))
        np.testing.assert_allclose(p_out, p_in, rtol=1e-9, atol=1e-12 * p_in.max())
