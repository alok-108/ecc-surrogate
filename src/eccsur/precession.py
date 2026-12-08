"""Precessing eccentric binaries: frame rotations, co-precessing decomposition and surrogate.

Strategy (the one used by NR surrogates such as NRSur7dq4, here applied to eccentric EOB):

1. Rotate the inertial multipoles ``h^I_{lm}(t)`` into the *co-precessing* frame whose z axis
   follows the dominant eigenvector of the angular-momentum tensor
   ``<L_(a L_b)> = sum_l h_l^dagger L_(a L_b) h_l`` (O'Shaughnessy et al. 2011, Boyle, Owen &
   Pfeiffer 2011), with the third Euler angle fixed by the minimal-rotation condition
   ``gamma' = -alpha' cos(beta)``. In that frame the radiation looks like an aligned-spin,
   eccentric binary: smooth amplitudes, a monotonic (2,2) phase and eccentricity bumps.
2. Surrogate the co-precessing modes with the existing :class:`eccsur.Surrogate` machinery
   (the ``peters_pn`` GR manifold, Rippa-LOO scale tuning) and the three Euler angles with an
   SVD + polyharmonic RBF model on the same features.
3. Rotate back to the inertial frame.

The eccentricity label is measured on the co-precessing (2,2) phase, where precession-induced
modulations are absent (as recommended for ``gw_eccentricity`` on precessing systems).

Conventions
-----------
``h_+ - i h_x = sum_{lm} h_{lm} {}_{-2}Y_{lm}`` (as in :mod:`eccsur.modes`). A rotation with
z-y-z Euler angles ``(alpha, beta, gamma)`` carries the co-precessing frame onto the inertial
one, so that the co-precessing z axis points along
``n = (sin beta cos alpha, sin beta sin alpha, cos beta)`` in inertial coordinates, and

    h^I_{lm} = sum_{m'} D^l_{m m'}(alpha, beta, gamma) h^cp_{lm'},
    D^l_{m m'} = exp(-i m alpha) d^l_{m m'}(beta) exp(-i m' gamma),

with ``d`` from :func:`eccsur.modes.wigner_d`. This placement of (no) conjugates is fixed by the
geometric identity tested in ``tests/test_precession.py``: the strain magnitude
``|h_+ - i h_x|`` seen along any direction ``v`` equals the co-precessing one seen along
``R^T v`` with ``R = R_z(alpha) R_y(beta) R_z(gamma)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from .modes import wigner_d

# --------------------------------------------------------------------- rotations


def _ms(l: int) -> np.ndarray:
    return np.arange(-l, l + 1)


def wigner_D(l: int, alpha, beta, gamma) -> np.ndarray:
    """Wigner matrices ``D^l_{m m'} = e^{-i m alpha} d^l_{m m'}(beta) e^{-i m' gamma}``.

    Angles may be scalars or arrays of shape ``(T,)``; the result has shape ``(T, 2l+1, 2l+1)``
    with rows/columns ordered ``m = -l .. l``.
    """
    alpha = np.atleast_1d(np.asarray(alpha, dtype=float))
    beta = np.atleast_1d(np.asarray(beta, dtype=float))
    gamma = np.atleast_1d(np.asarray(gamma, dtype=float))
    T = max(len(alpha), len(beta), len(gamma))
    alpha, beta, gamma = (np.broadcast_to(a, (T,)) for a in (alpha, beta, gamma))
    ms = _ms(l)
    d = wigner_d_matrix(l, beta)
    return np.exp(-1j * ms[None, :, None] * alpha[:, None, None]) * d * np.exp(-1j * ms[None, None, :] * gamma[:, None, None])


_D_TABLES: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _d_table(l: int):
    """Coefficients of ``d^l_{m m'}`` as a linear map on monomials ``cos^a(b/2) sin^b(b/2)``."""
    if l not in _D_TABLES:
        from math import factorial

        n = 2 * l + 1
        terms: dict[tuple[int, int], int] = {}
        rows, cols, vals = [], [], []
        for i, m in enumerate(range(-l, l + 1)):
            for j, s in enumerate(range(-l, l + 1)):
                norm = np.sqrt(factorial(l + m) * factorial(l - m) * factorial(l + s) * factorial(l - s))
                for k in range(max(0, m - s), min(l + m, l - s) + 1):
                    den = factorial(k) * factorial(l + m - k) * factorial(l - s - k) * factorial(s - m + k)
                    key = (2 * l + m - s - 2 * k, 2 * k + s - m)
                    col = terms.setdefault(key, len(terms))
                    rows.append(i * n + j)
                    cols.append(col)
                    vals.append(norm * (-1.0) ** k / den)
        A = np.zeros((n * n, len(terms)))
        np.add.at(A, (np.array(rows), np.array(cols)), np.array(vals))
        pw = np.array(list(terms.keys()))
        _D_TABLES[l] = (A, pw[:, 0], pw[:, 1])
    return _D_TABLES[l]


def wigner_d_matrix(l: int, beta) -> np.ndarray:
    """All ``d^l_{m m'}(beta)`` at once, shape ``(T, 2l+1, 2l+1)``; same values as :func:`eccsur.modes.wigner_d`."""
    beta = np.atleast_1d(np.asarray(beta, dtype=float))
    A, cp, sp = _d_table(l)
    c, s = np.cos(0.5 * beta), np.sin(0.5 * beta)
    cpow = np.ones((2 * l + 1, len(beta)))
    spow = np.ones((2 * l + 1, len(beta)))
    for p in range(1, 2 * l + 1):
        cpow[p] = cpow[p - 1] * c
        spow[p] = spow[p - 1] * s
    mono = cpow[cp] * spow[sp]  # (terms, T); cp + sp = 2l, so at most 2l + 1 distinct terms
    n = 2 * l + 1
    return np.ascontiguousarray((mono.T @ A.T).reshape(len(beta), n, n))


def _rotate_l(l: int, hv: np.ndarray, alpha, beta, gamma, inverse: bool) -> np.ndarray:
    """``D h`` (or ``D^dagger h``) for one ``l`` without forming the complex ``D`` tensor."""
    T = hv.shape[0]
    alpha, beta, gamma = (np.broadcast_to(np.atleast_1d(np.asarray(a, float)), (T,)) for a in (alpha, beta, gamma))
    d = wigner_d_matrix(l, beta)
    ea, eg = _phase_powers(l, alpha), _phase_powers(l, gamma)  # e^{-i m angle}, m = -l..l
    if not inverse:  # h^I_m = e^{-i m a} sum_m' d_{m m'} e^{-i m' g} h_m'
        g = hv * eg
        y = np.matmul(d, g.real[..., None])[..., 0] + 1j * np.matmul(d, g.imag[..., None])[..., 0]
        return y * ea
    g = hv * np.conj(ea)  # h^cp_m' = e^{i m' g} sum_m d_{m m'} e^{i m a} h_m
    dT = np.swapaxes(d, 1, 2)
    y = np.matmul(dT, g.real[..., None])[..., 0] + 1j * np.matmul(dT, g.imag[..., None])[..., 0]
    return y * np.conj(eg)


def _phase_powers(l: int, angle: np.ndarray) -> np.ndarray:
    """``exp(-i m angle)`` for ``m = -l..l`` as ``(T, 2l+1)`` from one complex exponential."""
    e1 = np.exp(-1j * angle)
    out = np.empty((len(angle), 2 * l + 1), dtype=np.complex128)
    out[:, l] = 1.0
    for m in range(1, l + 1):
        out[:, l + m] = out[:, l + m - 1] * e1
        out[:, l - m] = np.conj(out[:, l + m])
    return out


def _stack_l(modes: dict[tuple[int, int], np.ndarray], l: int, T: int) -> np.ndarray:
    out = np.zeros((T, 2 * l + 1), dtype=np.complex128)
    for i, m in enumerate(_ms(l)):
        if (l, int(m)) in modes:
            out[:, i] = modes[(l, int(m))]
    return out


def _ells(modes) -> list[int]:
    return sorted({l for l, _ in modes})


def coprecessing_to_inertial(modes: dict[tuple[int, int], np.ndarray], alpha, beta, gamma,
                             ells=None) -> dict[tuple[int, int], np.ndarray]:
    """Rotate co-precessing multipoles (any ``m``, missing ones treated as zero) to the inertial frame.

    ``h^I_{lm} = sum_{m'} D^l_{m m'} h^cp_{lm'}``. Returns every ``m = -l..l``.
    """
    T = len(next(iter(modes.values())))
    out: dict[tuple[int, int], np.ndarray] = {}
    for l in (ells or _ells(modes)):
        hi = _rotate_l(l, _stack_l(modes, l, T), alpha, beta, gamma, inverse=False)
        for i, m in enumerate(_ms(l)):
            out[(l, int(m))] = hi[:, i]
    return out


def inertial_to_coprecessing(modes: dict[tuple[int, int], np.ndarray], alpha, beta, gamma,
                             ells=None) -> dict[tuple[int, int], np.ndarray]:
    """Inverse of :func:`coprecessing_to_inertial` (``D`` is unitary)."""
    T = len(next(iter(modes.values())))
    out: dict[tuple[int, int], np.ndarray] = {}
    for l in (ells or _ells(modes)):
        hc = _rotate_l(l, _stack_l(modes, l, T), alpha, beta, gamma, inverse=True)
        for i, m in enumerate(_ms(l)):
            out[(l, int(m))] = hc[:, i]
    return out


# ------------------------------------------------------------- frame extraction


def _L_matrices(l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ms = _ms(l).astype(float)
    n = 2 * l + 1
    Lp = np.zeros((n, n))
    for i in range(n - 1):  # L+ |m> = sqrt(l(l+1) - m(m+1)) |m+1>
        m = ms[i]
        Lp[i + 1, i] = np.sqrt(l * (l + 1) - m * (m + 1))
    Lm = Lp.T
    Lx = 0.5 * (Lp + Lm)
    Ly = -0.5j * (Lp - Lm)
    Lz = np.diag(ms)
    return Lx.astype(complex), Ly, Lz.astype(complex)


def ll_tensor(modes: dict[tuple[int, int], np.ndarray], ells=(2,)) -> np.ndarray:
    """Time series of the symmetric tensor ``Re <h| L_(a L_b) |h>``, shape ``(T, 3, 3)``."""
    T = len(next(iter(modes.values())))
    M = np.zeros((T, 3, 3))
    for l in ells:
        hv = _stack_l(modes, l, T)
        Ls = _L_matrices(l)
        for a in range(3):
            for b in range(a, 3):
                op = 0.5 * (Ls[a] @ Ls[b] + Ls[b] @ Ls[a])
                val = np.real(np.einsum("ti,ij,tj->t", np.conj(hv), op, hv))
                M[:, a, b] = val
                M[:, b, a] = val
    return M


def radiation_axis(modes: dict[tuple[int, int], np.ndarray], ells=(2,)) -> np.ndarray:
    """Unit dominant eigenvector of :func:`ll_tensor`, sign-continuous, starting with ``n_z > 0``."""
    M = ll_tensor(modes, ells)
    _, vecs = np.linalg.eigh(M)
    n = vecs[:, :, -1]
    if n[0, 2] < 0:
        n[0] = -n[0]
    for i in range(1, len(n)):
        if np.dot(n[i], n[i - 1]) < 0:
            n[i] = -n[i]
    return n


def minimal_rotation_xi(t: np.ndarray, n: np.ndarray, t0: float | None = None) -> np.ndarray:
    """``xi = alpha + gamma`` of the minimal-rotation frame with axis ``n(t)``, zero at ``t0``.

    The condition ``gamma' = -alpha' cos(beta)`` gives
    ``xi' = alpha' (1 - cos beta) = (n_x n_y' - n_y n_x') / (1 + n_z)``, which is regular at
    ``beta = 0`` (where ``alpha`` alone is undefined) and needs no unwrapping.
    """
    t = np.asarray(t, dtype=float)
    dn = CubicSpline(t, n, axis=0).derivative()(t)
    rate = (n[:, 0] * dn[:, 1] - n[:, 1] * dn[:, 0]) / (1.0 + n[:, 2])
    xi = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
    if t0 is not None:
        xi = xi - float(CubicSpline(t, xi)(t0))
    return xi


def angles_from_axis(n: np.ndarray, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Euler angles ``(alpha, beta, gamma = xi - alpha)`` from the frame axis and ``xi``."""
    alpha = np.arctan2(n[:, 1], n[:, 0])
    beta = np.arccos(np.clip(n[:, 2], -1.0, 1.0))
    return alpha, beta, xi - alpha


def minimal_rotation_angles(t: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Euler angles of the minimal-rotation frame with axis ``n(t)`` and ``alpha + gamma = 0`` at ``t[0]``."""
    return angles_from_axis(n, minimal_rotation_xi(t, n))


def coprecessing_frame(t: np.ndarray, modes: dict[tuple[int, int], np.ndarray], ells=(2,)):
    """``(alpha, beta, gamma, coprecessing_modes)`` for inertial ``modes`` sampled on ``t``."""
    n = radiation_axis(modes, ells)
    alpha, beta, gamma = minimal_rotation_angles(np.asarray(t, float), n)
    return alpha, beta, gamma, inertial_to_coprecessing(modes, alpha, beta, gamma)


def symmetrize(modes: dict[tuple[int, int], np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
    """Complete positive-``m`` co-precessing modes with ``h_{l,-m} = (-1)^l conj(h_{lm})``."""
    out = dict(modes)
    for (l, m), h in modes.items():
        if m > 0:
            out[(l, -m)] = ((-1) ** l) * np.conj(h)
    return out


def rotation_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """``R_z(alpha) R_y(beta) R_z(gamma)``."""
    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    c, s = np.cos(beta), np.sin(beta)
    ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return rz(alpha) @ ry @ rz(gamma)


def euler_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """z-y-z Euler angles of a rotation matrix (``alpha + gamma`` is kept when ``beta = 0``)."""
    beta = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    if np.sin(beta) < 1e-12:
        return float(np.arctan2(R[1, 0], R[0, 0])), beta, 0.0
    return float(np.arctan2(R[1, 2], R[0, 2])), beta, float(np.arctan2(R[2, 1], -R[2, 0]))


def rotate_modes(modes: dict[tuple[int, int], np.ndarray], R: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """Multipoles of the same radiation after a constant frame change: ``h -> D(R) h``."""
    return coprecessing_to_inertial(modes, *euler_from_matrix(R))


# ------------------------------------------------------------ TEOB precessing

ALL_MODES_L4 = tuple((l, m) for l in (2, 3, 4) for m in range(1, l + 1))


def _parse_teob_key(key: str) -> tuple[int, int]:
    from .modes import k_to_mode

    if not key.startswith("-") and len(key) == 2 and key.endswith("0"):
        return int(key[0]), 0  # m = 0 twisted modes are keyed "l0"
    l, m = k_to_mode(int(key.lstrip("-")))
    return (l, -m) if key.startswith("-") else (l, m)


def teob_precessing_inertial(q: float, ecc: float, anomaly: float = np.pi, chi1: float = 0.0,
                             chi2: float = 0.0, chi1p: float = 0.0, phi1p: float = 0.0,
                             chi2p: float = 0.0, phi2p: float = 0.0, f0: float = 0.004,
                             dt: float = 1.0) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Inertial-frame multipoles (every ``m`` for ``l <= 4``, TEOB ``h/nu`` units) of TEOBResumS-Dalí.

    ``chi1``/``chi2`` are the spin components along the initial orbital angular momentum
    (``z``) and ``(chi1p, phi1p)`` the in-plane magnitude and azimuth of the primary's spin
    (from the initial line of separation) at the starting frequency ``f0``. TEOB evolves the
    PN spin dynamics and twists its co-precessing eccentric modes (Gamba, Chiaramello & Neogi
    2024, arXiv:2404.15408). All ``l <= 4`` co-precessing modes are requested so the inertial
    output contains every ``m`` and can be rotated exactly.
    """
    try:
        import EOBRun_module
    except ImportError as exc:
        from .generators import TEOB_INSTALL_HINT

        raise ImportError(TEOB_INSTALL_HINT) from exc
    from .modes import mode_to_k

    c1x, c1y = chi1p * np.cos(phi1p), chi1p * np.sin(phi1p)
    c2x, c2y = chi2p * np.cos(phi2p), chi2p * np.sin(phi2p)
    pars = {
        "M": 1.0, "q": float(q), "chi1x": float(c1x), "chi1y": float(c1y), "chi1z": float(chi1),
        "chi2x": float(c2x), "chi2y": float(c2y), "chi2z": float(chi2), "chi1": float(chi1), "chi2": float(chi2),
        "LambdaAl2": 0.0, "LambdaBl2": 0.0, "ecc": float(ecc), "anomaly": float(anomaly), "ecc_freq": 3,
        "domain": 0, "use_geometric_units": "yes", "initial_frequency": float(f0),
        "interp_uniform_grid": "yes", "dt_interp": float(dt), "dt": float(dt),
        "use_mode_lm": [mode_to_k(l, m) for l, m in ALL_MODES_L4],
        "arg_out": "yes", "output_hpc": "no", "spin_flx": "EOB", "spin_interp_domain": 0,
    }
    t, _hp, _hc, hlm, _dyn = EOBRun_module.EOBRunPy(pars)
    t = np.asarray(t, dtype=float)
    modes: dict[tuple[int, int], np.ndarray] = {}
    for key, (A, P) in hlm.items():
        lm = _parse_teob_key(key)
        modes[lm] = np.asarray(A, dtype=float) * np.exp(-1j * np.nan_to_num(np.asarray(P, dtype=float)))
    if not any(m < 0 for _, m in modes):  # TEOB took the aligned-spin path (no in-plane spin)
        modes = symmetrize(modes)
        for l in (2, 3, 4):
            modes.setdefault((l, 0), np.zeros_like(t, dtype=np.complex128))
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], {lm: h[keep] for lm, h in modes.items()}


def _velocity_azimuth(t: np.ndarray, n: np.ndarray, t0: float, half_window: float) -> tuple[float, float]:
    """Azimuth of J at ``t0`` from the local precession velocity of ``n`` (``n(t0) = z``).

    For simple precession ``dn/dt = Omega J x n``, so at ``n = z`` the velocity is
    ``Omega sin(theta_JL) (sin phi_J, -cos phi_J, 0)``. A quadratic fit over
    ``[t0 - half_window, t0 + half_window]`` averages out eccentric nutation.
    """
    sel = np.abs(t - t0) <= half_window
    tt = t[sel] - t0
    vx = np.polyfit(tt, n[sel, 0], 2)[1]
    vy = np.polyfit(tt, n[sel, 1], 2)[1]
    return float(np.mod(np.arctan2(vx, -vy), 2.0 * np.pi)), float(np.hypot(vx, vy))


@dataclass
class CanonicalPrecessing:
    """A precessing waveform in its canonical source frame at ``t_ref`` (times from the cp peak)."""

    t: np.ndarray
    coprec: dict[tuple[int, int], np.ndarray]  # co-precessing modes, every m, (2,2) phase 0 at t_ref
    frame: np.ndarray  # (L, 3): n_x, n_y, xi of the minimal-rotation frame, all zero at t_ref
    phi_j: float  # azimuth of J from the line of separation at t_ref
    precession_speed: float
    beta_max: float
    extra: dict = field(default_factory=dict)

    def angles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return frame_to_angles(self.frame)

    def inertial(self) -> dict[tuple[int, int], np.ndarray]:
        return coprecessing_to_inertial(self.coprec, *self.angles())


def frame_to_angles(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Euler angles from stored ``(n_x, n_y, xi)`` columns (``n_z = +sqrt(1 - n_x^2 - n_y^2)``)."""
    nx, ny, xi = frame[..., 0], frame[..., 1], frame[..., 2]
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    alpha = np.arctan2(ny, nx)
    return alpha, np.arctan2(np.hypot(nx, ny), nz), xi - alpha


def canonicalize(t: np.ndarray, modes: dict[tuple[int, int], np.ndarray], t_ref: float = -4000.0,
                 half_window: float = 250.0) -> CanonicalPrecessing:
    """Rotate inertial ``modes`` into the canonical frame at ``t_ref`` M before the co-precessing peak.

    Canonical frame: at ``t_ref`` the co-precessing axis (~ L) is ``z`` and the co-precessing
    (2,2) phase is zero (line of separation along ``x``). Spins measured relative to this frame
    make the merger a smooth function of the parameters, as in NRSur7dq4's ``t_ref = -100 M``.
    """
    from .generators import _refine_peak

    t = np.asarray(t, dtype=float)
    n = radiation_axis(modes)
    xi = minimal_rotation_xi(t, n)
    alpha, beta, gamma = angles_from_axis(n, xi)
    cp = inertial_to_coprecessing(modes, alpha, beta, gamma)
    tt = t - _refine_peak(t, np.abs(cp[(2, 2)]))
    if tt[0] > t_ref - half_window:
        raise ValueError(f"waveform starts at {tt[0]:.0f} M, after t_ref - window = {t_ref - half_window:.0f} M")
    phi22 = -np.unwrap(np.angle(cp[(2, 2)]))
    phi_c = float(CubicSpline(tt, phi22)(t_ref))
    n_ref = CubicSpline(tt, n, axis=0)(t_ref)
    n_ref /= np.linalg.norm(n_ref)
    xi_ref = float(CubicSpline(tt, xi)(t_ref))
    a_r, b_r, g_r = angles_from_axis(n_ref[None, :], np.array([xi_ref]))
    R0 = rotation_matrix(float(a_r[0]), float(b_r[0]), float(g_r[0]) + 0.5 * phi_c)
    inertial = rotate_modes(modes, R0.T)
    n_c = n @ R0  # rows: R0^T n
    xi_c = minimal_rotation_xi(tt, n_c, t0=t_ref)
    cp_c = inertial_to_coprecessing(inertial, *angles_from_axis(n_c, xi_c))
    phi_j, speed = _velocity_azimuth(tt, n_c, t_ref, half_window)
    frame = np.column_stack([n_c[:, 0], n_c[:, 1], xi_c])
    return CanonicalPrecessing(tt, cp_c, frame, phi_j, speed, float(np.max(np.arccos(np.clip(n_c[:, 2], -1, 1)))))


# ------------------------------------------------------------ training data

PREC_NAMES = ("q", "chi1", "chi2", "chi1p", "phiJ", "ecc", "anomaly")
PREC_9D_NAMES = ("q", "chi1", "chi2", "chi1p", "phiJ", "chi2p", "phi12", "ecc", "anomaly")
TRAIN_MODES = ((2, 2), (2, 1), (3, 3), (4, 4))


def precessing_space(q=(1.0, 3.0), chi=(-0.4, 0.4), chi1p=(0.0, 0.5), ecc=(0.0, 0.2)):
    """Label space of the 7-D single-spin precessing surrogate at ``t_ref``."""
    from .sampling import ParamSpace

    return ParamSpace({"q": q, "chi1": chi, "chi2": chi, "chi1p": chi1p, "phiJ": (0.0, 2.0 * np.pi),
                       "ecc": ecc, "anomaly": (0.0, 2.0 * np.pi)},
                      periodic=("phiJ",), polar=("ecc", "anomaly"))


def precessing_space_9d(
    q=(1.0, 4.0),
    chi=(-0.6, 0.6),
    chi1p=(0.0, 0.6),
    chi2p=(0.0, 0.6),
    ecc=(0.0, 0.25),
):
    """Label space of the 9-D two-spin precessing surrogate at ``t_ref``."""
    from .sampling import ParamSpace

    return ParamSpace(
        {
            "q": q,
            "chi1": chi,
            "chi2": chi,
            "chi1p": chi1p,
            "phiJ": (0.0, 2.0 * np.pi),
            "chi2p": chi2p,
            "phi12": (0.0, 2.0 * np.pi),
            "ecc": ecc,
            "anomaly": (0.0, 2.0 * np.pi),
        },
        periodic=("phiJ", "phi12"),
        polar=("ecc", "anomaly"),
    )


def _canonical_from_resampled(amp, phase, hm, m_of):
    """Undo ``Waveform.resample``'s peak phase shift so the (2,2) phase is zero at ``t[0] = t_ref``."""
    p0 = phase[..., :1]
    out = {(2, 2): amp * np.exp(-1j * (phase - p0))}
    for lm, h in hm.items():
        out[lm] = h * np.exp(0.5j * m_of(lm) * p0)
    return out


def _prec_one(args):
    """Generate, canonicalise, label and resample one precessing waveform (worker)."""
    from .eccentricity import measure
    from .generators import Waveform, teob_dali

    gen, t_grid, t_ref, keep_truth, dt = args
    t0 = __import__("time").perf_counter()
    try:
        t, modes = teob_precessing_inertial(dt=dt, **gen)
        sec = __import__("time").perf_counter() - t0
        can = canonicalize(t, modes, t_ref)
        phase = -np.unwrap(np.angle(can.coprec[(2, 2)]))
        # Canonical frame: cp (2,2) is real at t_ref, so remove the unwrap's 2 pi k offset there;
        # otherwise odd-m modes would flip sign when the resample shift is undone.
        phase -= 2.0 * np.pi * np.round(float(CubicSpline(can.t, phase)(t_ref)) / (2.0 * np.pi))
        if gen["ecc"] == 0.0:
            e_ref, l_ref = 0.0, 0.0
        else:
            circ = teob_dali(q=gen["q"], ecc=0.0, chi1=gen["chi1"], chi2=gen["chi2"], f0=gen["f0"])
            e_arr, l_arr = measure(can.t, phase, t_ref, "residual_frequency",
                                   circ.t - circ.t_ref, circ.phase, t_max=-50.0)
            e_ref, l_ref = float(e_arr[0]), float(l_arr[0])
        hm = {lm: can.coprec[lm] for lm in can.coprec if lm != (2, 2)} if keep_truth else \
             {lm: can.coprec[lm] for lm in TRAIN_MODES if lm != (2, 2)}
        wf = Waveform(can.t, np.abs(can.coprec[(2, 2)]), phase, 0.0, higher_modes=hm).resample(t_grid)
        frame = CubicSpline(can.t, can.frame, axis=0)(t_grid)
        if gen.get("_two_spin"):
            phi12 = float(np.mod(gen["phi2p"] - gen["phi1p"], 2.0 * np.pi))
            label = [gen["q"], gen["chi1"], gen["chi2"], gen["chi1p"], can.phi_j,
                     gen["chi2p"], phi12, e_ref, l_ref]
        else:
            label = [gen["q"], gen["chi1"], gen["chi2"], gen["chi1p"], can.phi_j, e_ref, l_ref]
        return {"label": label, "amp": wf.amp, "phase": wf.phase, "hm": wf.higher_modes, "frame": frame,
                "beta_max": can.beta_max, "speed": can.precession_speed, "seconds": sec, "gen": gen}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "gen": gen}


@dataclass
class PrecessingSet:
    """Co-precessing training data (``cp``: a :class:`WaveformSet`) plus frame series and optional truth."""

    cp: "object"  # WaveformSet, positive-m TRAIN_MODES only
    frame: np.ndarray  # (N, L, 3)
    truth: dict[tuple[int, int], np.ndarray] | None = None  # canonical inertial modes (N, L), every m
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.cp)

    def save(self, path) -> None:
        import json
        from pathlib import Path

        path = Path(path)
        self.cp.save(path.with_suffix(".cp.npz"))
        extra = {}
        if self.truth:
            for (l, m), arr in self.truth.items():
                extra[f"truth_{l}_{m}"] = arr
        np.savez_compressed(path, frame=self.frame, meta=json.dumps(self.meta, default=float), **extra)

    @classmethod
    def load(cls, path) -> "PrecessingSet":
        import json
        from pathlib import Path

        from .dataset import WaveformSet

        path = Path(path)
        cp = WaveformSet.load(path.with_suffix(".cp.npz"))
        with np.load(path, allow_pickle=False) as z:
            truth = {}
            for k in z.files:
                if k.startswith("truth_"):
                    _, l, m = k.split("_")
                    truth[(int(l), int(m))] = z[k]
            return cls(cp, z["frame"], truth or None, json.loads(str(z["meta"])))


def generate_precessing_set(X_gen: np.ndarray, t_grid: np.ndarray, *, f0: float = 0.004,
                            t_ref: float = -4000.0, ecc_max: float = 0.2, space=None,
                            n_jobs: int = 1, keep_truth: bool = False, dt: float = 1.0,
                            two_spin: bool = False, verbose: bool = True) -> PrecessingSet:
    """Generator rows -> labelled :class:`PrecessingSet` (7-D single-spin or 9-D two-spin).

    - ``two_spin=False`` (default): rows ``(q, chi1, chi2, chi1p, phi1p, ecc0, anomaly0)``.
    - ``two_spin=True``: rows ``(q, chi1, chi2, chi1p, phi1p, chi2p, phi12, ecc0, anomaly0)``
      with ``phi2p = phi1p + phi12``.
    """
    from concurrent.futures import ProcessPoolExecutor

    from .dataset import WaveformSet

    if two_spin:
        space = space or precessing_space_9d(ecc=(0.0, ecc_max))
        keys = ("q", "chi1", "chi2", "chi1p", "phi1p", "chi2p", "phi12", "ecc", "anomaly")
        ecc_col = 7
        jobs = []
        for row in np.atleast_2d(X_gen):
            d = dict(zip(keys, map(float, row)))
            d["phi2p"] = d["phi1p"] + d.pop("phi12")
            d["f0"] = f0
            d["_two_spin"] = True
            jobs.append((d, t_grid, t_ref, keep_truth, dt))
    else:
        space = space or precessing_space(ecc=(0.0, ecc_max))
        keys = ("q", "chi1", "chi2", "chi1p", "phi1p", "ecc", "anomaly")
        ecc_col = 5
        jobs = [({**dict(zip(keys, map(float, row))), "f0": f0}, t_grid, t_ref, keep_truth, dt) for row in np.atleast_2d(X_gen)]

    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            res = list(pool.map(_prec_one, jobs, chunksize=max(1, len(jobs) // (8 * n_jobs))))
    else:
        res = [_prec_one(j) for j in jobs]
    ok = [r for r in res if "error" not in r and r["label"][ecc_col] <= ecc_max]
    failed = [r for r in res if "error" in r]
    n_out = sum(1 for r in res if "error" not in r and r["label"][ecc_col] > ecc_max)
    if not ok:
        raise RuntimeError("no usable precessing waveforms" + (f"; first error {failed[0]['error']}" if failed else ""))
    if verbose:
        print(f"  precessing set: {len(ok)} kept, {len(failed)} failed, {n_out} above ecc_max; "
              f"median TEOB call {np.median([r['seconds'] for r in ok]):.2f} s", flush=True)
    labels = np.array([r["label"] for r in ok])
    hm_train = {lm: np.array([r["hm"][lm] for r in ok]) for lm in TRAIN_MODES if lm != (2, 2)}
    meta = {"backend": "teob_precessing", "f0": f0, "reference": {"t_ref": t_ref, "method": "residual_frequency"},
            "failed": [{"gen": r["gen"], "error": r["error"]} for r in failed], "n_out_of_box": n_out,
            "gen_params": [list(r["gen"].values()) for r in ok],
            "beta_max": [r["beta_max"] for r in ok], "gen_seconds_median": float(np.median([r["seconds"] for r in ok]))}
    cp = WaveformSet(space, labels, np.asarray(t_grid, float), np.array([r["amp"] for r in ok]),
                     np.array([r["phase"] for r in ok]), {"backend": "teob_precessing"}, higher_modes=hm_train)
    truth = None
    if keep_truth:
        truth = {}
        for i, r in enumerate(ok):
            cp_all = _canonical_from_resampled(r["amp"], r["phase"], r["hm"], lambda lm: lm[1])
            inert = coprecessing_to_inertial(cp_all, *frame_to_angles(r["frame"]))
            for lm, h in inert.items():
                truth.setdefault(lm, np.zeros((len(ok), len(t_grid)), dtype=np.complex128))[i] = h
    return PrecessingSet(cp, np.array([r["frame"] for r in ok]), truth, meta)


# ------------------------------------------------------------------ surrogate


class PrecessingSurrogate:
    """Co-precessing eccentric multipoles (``eccsur.Surrogate``) + minimal-rotation frame model.

    Evaluates canonical-frame inertial multipoles ``h_{lm}`` (every ``m``, ``l <= 4``) of a
    single-spin precessing eccentric binary labelled at ``t_ref`` by
    ``(q, chi1, chi2, chi1p, phiJ, ecc, anomaly)``.
    """

    def __init__(self, cp_sur, frame_bases, frame_coeffs, meta=None):
        from scipy.interpolate import RBFInterpolator

        self.cp = cp_sur
        self.frame_bases = list(frame_bases)
        self.frame_coeffs = np.asarray(frame_coeffs, float)
        self.meta = dict(meta or {})
        self._rbf = RBFInterpolator(self._frame_features(self.cp.X_train), self.frame_coeffs,
                                    **self.cp.rbf_options)

    @property
    def space(self):
        return self.cp.space

    @property
    def t(self) -> np.ndarray:
        return self.cp.t

    def _features(self, X):
        return self.cp._features(X)

    def _frame_features(self, X):
        """Interpolation coordinates of the frame model.

        The frame has its own tuned length scales: the co-precessing modes barely depend on
        ``chi1p`` and ``phiJ``, so their tuned scales nearly collapse exactly the directions
        along which the precession axis varies most. Checkpoints without ``frame_features``
        (pre-3.0.0 development builds) fall back to the co-precessing coordinates.
        """
        opts = self.meta.get("frame_features")
        if not opts:
            return self.cp._features(X)
        return self.space.features(X, feature_map=opts.get("feature_map"), scales=opts.get("scales"))

    @classmethod
    def fit(cls, train: PrecessingSet, frame_rtol: float = 1e-7, tune_points: int = 800,
            frame_feature_map: str | None = "peters_pn", tune_frame: bool = True, **kw):
        from .reduced_basis import SVDBasis
        from .surrogate import Surrogate, tune_scales

        cp_sur = Surrogate.fit(train.cp, feature_map="peters_pn", tune_scales=True,
                               tune_points=tune_points, hm_rtol=kw.pop("hm_rtol", 1e-4), **kw)
        bases, blocks = [], []
        for k in range(3):
            b = SVDBasis.fit(train.frame[:, :, k], frame_rtol)
            bases.append(b)
            blocks.append(b.project(train.frame[:, :, k]))
        coeffs = np.hstack(blocks)
        space = train.cp.space
        scales, tune_info = None, None
        if tune_frame:
            F = space.features(train.cp.params, feature_map=frame_feature_map)
            scales, tune_info = tune_scales(F, space.feature_groups(None, feature_map=frame_feature_map),
                                            coeffs, np.ones(coeffs.shape[1]),
                                            cp_sur.rbf_options.get("kernel", "quintic"), max_points=tune_points)
            scales = scales.tolist()
        meta = {"frame_ranks": [b.rank for b in bases], "n_train": len(train),
                "frame_features": {"feature_map": frame_feature_map, "scales": scales, "tune": tune_info},
                "train_meta": {k: v for k, v in train.meta.items() if k not in ("failed", "gen_params")}}
        return cls(cp_sur, bases, coeffs, meta)

    def frame(self, X) -> np.ndarray:
        X = self.cp._as_matrix(X)
        c = self._rbf(self._frame_features(X))
        out, col = [], 0
        for b in self.frame_bases:
            out.append(b.reconstruct(c[:, col: col + b.rank]))
            col += b.rank
        return np.stack(out, axis=-1)

    def coprecessing_modes(self, X) -> dict[tuple[int, int], np.ndarray]:
        amp, phase, hm = self.cp._eval_all(X)
        return symmetrize(_canonical_from_resampled(amp, phase, hm or {}, lambda lm: lm[1]))

    def inertial_modes(self, X) -> dict[tuple[int, int], np.ndarray]:
        """Canonical-frame inertial multipoles ``{(l, m): (n, L)}`` (TEOB ``h/nu`` units)."""
        cp = self.coprecessing_modes(X)
        fr = self.frame(X)
        out: dict[tuple[int, int], np.ndarray] = {}
        for i in range(fr.shape[0]):
            one = coprecessing_to_inertial({lm: h[i] for lm, h in cp.items()}, *frame_to_angles(fr[i]))
            for lm, h in one.items():
                out.setdefault(lm, np.zeros((fr.shape[0], len(self.t)), dtype=np.complex128))[i] = h
        return out

    def strain(self, inclination: float, phi_ref: float = 0.0, **params) -> np.ndarray:
        """Complex ``h_+ - i h_x`` along ``(inclination, phi_ref)`` of the canonical source frame."""
        from .modes import spin_weighted_ylm

        modes = self.inertial_modes([params])
        return sum(h[0] * spin_weighted_ylm(-2, l, m, inclination, phi_ref) for (l, m), h in modes.items())

    def save(self, path) -> None:
        import json
        from pathlib import Path

        header, arrays = self.cp._state("cp_")
        for k, b in enumerate(self.frame_bases):
            arrays[f"frame{k}_mean"], arrays[f"frame{k}_vectors"], arrays[f"frame{k}_sv"] = b.mean, b.vectors, b.singular_values
        arrays["frame_coeffs"] = self.frame_coeffs
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, header=json.dumps({"cp": header, "meta": self.meta}, default=float), **arrays)

    @classmethod
    def load(cls, path) -> "PrecessingSurrogate":
        import json

        from .reduced_basis import SVDBasis
        from .surrogate import Surrogate, read_checkpoint

        def reader(z):
            h = json.loads(str(z["header"]))
            cp = Surrogate._from_state(h["cp"], z, "cp_")
            bases = [SVDBasis(z[f"frame{k}_mean"], z[f"frame{k}_vectors"], z[f"frame{k}_sv"]) for k in range(3)]
            return cls(cp, bases, z["frame_coeffs"], h["meta"])

        return read_checkpoint(path, reader)


STRAIN_ORIENTATIONS = ((0.0, 0.0), (np.pi / 3, 0.0), (np.pi / 2, 0.0), (np.pi / 2, np.pi / 4), (2 * np.pi / 3, 1.0))


def _strain(modes, i, inc, phi):
    from .modes import spin_weighted_ylm

    return sum(h[i] * spin_weighted_ylm(-2, l, m, inc, phi) for (l, m), h in modes.items())


def validate_precessing(psur: PrecessingSurrogate, test: PrecessingSet, total_mass: float = 60.0) -> dict:
    """Strain mismatches of the surrogate and of the 4-mode representation floor against TEOB truth."""
    import time

    from .metrics import mismatch_real_psd, mismatch_white

    if test.truth is None:
        raise ValueError("validation needs a test set generated with keep_truth=True")
    t0 = time.perf_counter()
    sur_modes = psur.inertial_modes(test.cp.params)
    eval_s = (time.perf_counter() - t0) / len(test)
    dt = float(test.cp.t[1] - test.cp.t[0])
    # Representation floor: exact co-precessing (2,2),(2,1),(3,3),(4,4) + exact frame, symmetrised.
    floor_modes = {}
    for i in range(len(test)):
        hm = {lm: test.cp.higher_modes[lm][i] for lm in test.cp.higher_modes}
        cp4 = symmetrize(_canonical_from_resampled(test.cp.amp[i], test.cp.phase[i], hm, lambda lm: lm[1]))
        one = coprecessing_to_inertial(cp4, *frame_to_angles(test.frame[i]), ells=(2, 3, 4))
        for lm, h in one.items():
            floor_modes.setdefault(lm, np.zeros((len(test), len(test.cp.t)), dtype=np.complex128))[i] = h
    rows = []
    for i in range(len(test)):
        row = {"params": dict(zip(test.cp.space.names, map(float, test.cp.params[i])))}
        for j, (inc, phi) in enumerate(STRAIN_ORIENTATIONS):
            h_true = _strain(test.truth, i, inc, phi)
            h_sur = _strain(sur_modes, i, inc, phi)
            h_flr = _strain(floor_modes, i, inc, phi)
            row[f"white_o{j}"] = mismatch_white(h_true, h_sur)
            row[f"floor_white_o{j}"] = mismatch_white(h_true, h_flr)
            row[f"aligo_hp_o{j}"] = mismatch_real_psd(h_true.real, h_sur.real, dt, total_mass)
        row["white_max_orient"] = max(row[f"white_o{j}"] for j in range(len(STRAIN_ORIENTATIONS)))
        row["aligo_max_orient"] = max(row[f"aligo_hp_o{j}"] for j in range(len(STRAIN_ORIENTATIONS)))
        row["floor_max_orient"] = max(row[f"floor_white_o{j}"] for j in range(len(STRAIN_ORIENTATIONS)))
        rows.append(row)

    def stats(key):
        v = np.array([r[key] for r in rows])
        return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}

    keys = [k for k in rows[0] if k != "params"]
    return {"n_test": len(test), "eval_seconds_batch": eval_s, "summary": {k: stats(k) for k in keys},
            "orientations": [list(map(float, o)) for o in STRAIN_ORIENTATIONS], "rows": rows}
