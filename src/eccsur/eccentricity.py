"""Waveform-based eccentricity and mean anomaly (standardised definition).

This follows the definition of Shaikh et al. (2023), "Defining eccentricity for gravitational
wave astronomy", as implemented in the ``gw_eccentricity`` package. Here it is re-implemented
in a few dozen lines, because that package needs lalsuite and cannot be installed on every
machine.

1. Locate pericentre and apocentre passages as local maxima and minima of omega22 (method
   ``frequency``), or of omega22 - omega22_circ (``residual_frequency``). The residual
   version needs the quasi-circular counterpart but also works for small eccentricities,
   where the chirp hides the extrema of omega22 itself.
2. Interpolate omega22 through the pericentres, giving omega_p(t), and through the
   apocentres, giving omega_a(t).
3. e_omega22 = (sqrt(omega_p) - sqrt(omega_a)) / (sqrt(omega_p) + sqrt(omega_a)).
4. e_gw = cos(Psi/3) - sqrt(3) sin(Psi/3), with Psi = arctan2(1 - e_omega22^2, 2 e_omega22).
   This transformation gives the correct Newtonian limit.
5. Mean anomaly: l_gw(t) = 2 pi (t - t_p,i) / (t_p,i+1 - t_p,i) between consecutive pericentres.

Times are in M; ``phase`` follows the package convention h22 = amp * exp(-1j * phase).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.signal import find_peaks


class EccentricityError(RuntimeError):
    """Raised when there are not enough pericentres/apocentres around the requested time."""


def omega22(t: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """(2,2) angular frequency d(phase)/dt."""
    return CubicSpline(t, phase).derivative()(t)


def _refined_extrema(t: np.ndarray, y: np.ndarray, maxima: bool, rel_prominence: float) -> np.ndarray:
    s = y if maxima else -y
    span = float(np.ptp(s)) or 1.0
    idx, _ = find_peaks(s, prominence=rel_prominence * span)
    idx = idx[(idx > 0) & (idx < len(t) - 1)]
    times = []
    for i in idx:  # parabola through three samples gives a sub-sample extremum time
        c2, c1, _ = np.polyfit(t[i - 1 : i + 2] - t[i], s[i - 1 : i + 2], 2)
        dt = -c1 / (2 * c2) if c2 < 0 else 0.0
        times.append(t[i] + float(np.clip(dt, t[i - 1] - t[i], t[i + 1] - t[i])))
    return np.asarray(times)


def _through(tk: np.ndarray, yk: np.ndarray):
    k = min(3, len(tk) - 1)
    return make_interp_spline(tk, yk, k=k)


def find_extrema(t, phase, method="frequency", circ_t=None, circ_phase=None,
                 t_max=-50.0, rel_prominence=1e-3):
    """Pericentre and apocentre times (in M), using only data before ``t_max``."""
    t = np.asarray(t, dtype=float)
    w = omega22(t, phase)
    if method == "frequency":
        y = w
    elif method == "residual_frequency":
        if circ_t is None or circ_phase is None:
            raise ValueError("residual_frequency needs the quasi-circular waveform")
        w_circ = CubicSpline(circ_t, CubicSpline(circ_t, circ_phase).derivative()(circ_t))
        if t[0] < circ_t[0]:
            t, w = t[t >= circ_t[0]], w[t >= circ_t[0]]
        y = w - w_circ(t)
    else:
        raise ValueError(f"unknown method {method!r}")
    keep = t < t_max
    t, y = t[keep], y[keep]
    return _refined_extrema(t, y, True, rel_prominence), _refined_extrema(t, y, False, rel_prominence)


def measure(t, phase, t_eval, method="frequency", circ_t=None, circ_phase=None,
            t_max=-50.0, rel_prominence=1e-3):
    """e_gw and mean anomaly (in [0, 2 pi)) at the time(s) ``t_eval``.

    Raises EccentricityError if ``t_eval`` is not bracketed by at least two pericentres and
    two apocentres.
    """
    t = np.asarray(t, dtype=float)
    t_eval = np.atleast_1d(np.asarray(t_eval, dtype=float))
    t_p, t_a = find_extrema(t, phase, method, circ_t, circ_phase, t_max, rel_prominence)
    if len(t_p) < 2 or len(t_a) < 2:
        raise EccentricityError(f"found {len(t_p)} pericentres and {len(t_a)} apocentres; need 2 of each")
    lo, hi = max(t_p[0], t_a[0]), min(t_p[-1], t_a[-1])
    if np.any(t_eval < lo) or np.any(t_eval > hi):
        raise EccentricityError(
            f"t_eval outside the range where eccentricity is defined [{lo:.1f}, {hi:.1f}] M"
        )
    w = CubicSpline(t, omega22(t, phase))
    w_p = _through(t_p, w(t_p))(t_eval)
    w_a = _through(t_a, w(t_a))(t_eval)
    e_w = (np.sqrt(w_p) - np.sqrt(w_a)) / (np.sqrt(w_p) + np.sqrt(w_a))
    if np.any(e_w < 0):
        # omega at "pericentres" below omega at "apocentres": the extrema are not tracking the
        # orbit (eccentricity too small for this method / data). Refuse rather than mislabel.
        raise EccentricityError(f"negative e_omega22 ({e_w.min():.2e}); extrema are unreliable here")
    psi = np.arctan2(1.0 - e_w**2, 2.0 * e_w)
    e_gw = np.cos(psi / 3.0) - np.sqrt(3.0) * np.sin(psi / 3.0)

    i = np.clip(np.searchsorted(t_p, t_eval, side="right") - 1, 0, len(t_p) - 2)
    ell = 2.0 * np.pi * (t_eval - t_p[i]) / (t_p[i + 1] - t_p[i])
    return e_gw, np.mod(ell, 2.0 * np.pi)
