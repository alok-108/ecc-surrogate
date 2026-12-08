"""Drop-in PyCBC waveform plugin entry points and pure-NumPy array helpers.

Registers ``eccsur_seobnr``, ``eccsur_teob``, and ``eccsur_teob_e040`` under
``pycbc.waveform.td`` and ``pycbc.waveform.fd`` entry points (configured in
``pyproject.toml``) so ``pycbc.waveform.get_td_waveform`` and ``get_fd_waveform`` find
them automatically on ``pip install ecc-surrogate``. Works without PyCBC when calling the
underlying ``generate_pycbc_td_arrays`` / ``generate_pycbc_fd_arrays`` functions directly.
"""

from __future__ import annotations

from functools import partial

import numpy as np
from scipy.interpolate import CubicSpline

from .bilby_plugin import (
    _STRAIN_PREFACTOR,
    _cached_window,
    _resolve_surrogate,
    _teob_nu_factor,
)
from .generators import MTSUN_SI
from .hybrid import e_at_tref_from_fref, hybridize_early_inspiral
from .metrics import _next_pow2


def generate_pycbc_td_arrays(
    *,
    surrogate: str | object = "seobnr-v3",
    mass1: float,
    mass2: float,
    spin1z: float = 0.0,
    spin2z: float = 0.0,
    eccentricity: float = 0.0,
    mean_anomaly: float = 0.0,
    distance: float = 1.0,
    inclination: float = 0.0,
    coa_phase: float = 0.0,
    delta_t: float = 1.0 / 4096.0,
    f_lower: float = 20.0,
    f_ref: float | None = None,
    hybridize: bool = True,
    taper_fraction: float = 0.04,
    end_taper_m: float = 10.0,
    mode_array=None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Evaluate physical ``(hp, hc, delta_t, epoch_seconds)`` following PyCBC TD conventions.

    Coalescence sits at ``t = 0`` (``epoch < 0`` marks the start of the time series relative
    to peak merger amplitude). Set ``f_ref`` (Hz) to interpret ``eccentricity`` and
    ``mean_anomaly`` at ``f_ref`` rather than at ``t_ref = -4000 M``.
    """
    sur = _resolve_surrogate(surrogate, allow_precessing=False)
    m1, m2 = float(mass1), float(mass2)
    s1, s2 = float(spin1z), float(spin2z)
    if m1 <= 0.0 or m2 <= 0.0 or float(distance) <= 0.0:
        raise ValueError("mass1, mass2, and distance must be positive")
    if m2 > m1:
        m1, m2 = m2, m1
        s1, s2 = s2, s1
    m_tot = m1 + m2
    q = m1 / m2

    ecc_val = float(eccentricity)
    anom_val = float(mean_anomaly)
    if f_ref is not None and float(f_ref) > 0.0 and "ecc" in sur.space.names:
        mapped = e_at_tref_from_fref(
            sur, q=q, chi1=s1, chi2=s2, ecc_fref=ecc_val, anomaly_fref=anom_val,
            total_mass_msun=m_tot, f_ref_hz=float(f_ref),
        )
        if mapped is None:
            raise ValueError(
                f"mapped eccentricity at t_ref from e={ecc_val} at f_ref={f_ref} Hz falls outside "
                f"the surrogate box {sur.space.bounds}"
            )
        ecc_val, anom_val = mapped

    full = {"q": q, "chi1": s1, "chi2": s2, "ecc": ecc_val, "anomaly": anom_val}
    for k, v in sur.space.fixed.items():
        if k in full and abs(full[k] - float(v)) > 1e-9:
            raise ValueError(f"parameter {k}={full[k]} violates fixed surrogate value {v}")
    free = {k: full[k] for k in sur.space.names}
    wf = sur(**free)
    if hybridize:
        wf = hybridize_early_inspiral(wf, m_tot, float(f_lower))

    if mode_array is not None:
        from .modes import parse_modes, synthesize_polarizations

        wanted = set(parse_modes(mode_array))
        hp_g, hc_g = synthesize_polarizations(
            {lm: arr for lm, arr in wf.all_modes().items() if lm in wanted},
            float(inclination),
            float(coa_phase),
        )
    else:
        hp_g, hc_g = wf.polarizations(float(inclination), float(coa_phase))

    w = _cached_window(len(wf.t), float(wf.t[1] - wf.t[0]), float(taper_fraction), float(end_taper_m))
    hp_g, hc_g = hp_g * w, hc_g * w
    scale = _STRAIN_PREFACTOR * m_tot * _teob_nu_factor(sur, q) / float(distance)
    t_s = wf.t * (m_tot * MTSUN_SI)
    dt = float(delta_t)
    t_grid = np.arange(float(t_s[0]), float(t_s[-1]) + 0.5 * dt, dt)
    t_grid = t_grid[(t_grid >= t_s[0]) & (t_grid <= t_s[-1])]
    vals = scale * CubicSpline(t_s, np.column_stack((hp_g, hc_g)), axis=0)(t_grid)
    return vals[:, 0], vals[:, 1], dt, float(t_grid[0])


def generate_pycbc_fd_arrays(
    *,
    delta_f: float | None = None,
    f_lower: float = 20.0,
    f_final: float | None = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Evaluate physical ``(freqs, hp_f, hc_f, delta_f, epoch_seconds)`` via FFT of conditioned TD."""
    dt = float(kwargs.pop("delta_t", 1.0 / 4096.0))
    hp, hc, dt, epoch = generate_pycbc_td_arrays(delta_t=dt, f_lower=f_lower, **kwargs)
    if delta_f is not None and float(delta_f) > 0.0:
        n_req = int(round(1.0 / (float(delta_f) * dt)))
        if n_req < len(hp):
            raise ValueError(f"1/(delta_f * delta_t)={n_req} is shorter than waveform length {len(hp)}")
        n = n_req
    else:
        n = _next_pow2(max(len(hp), 4096))
    buf_p = np.zeros(n, dtype=float)
    buf_c = np.zeros(n, dtype=float)
    # Place peak near index (n + epoch/dt) % n so phase shifts align cleanly at epoch.
    k0 = int(np.clip(round((-epoch) / dt), 0, len(hp)))
    pre = hp[:k0]
    post = hp[k0:]
    if len(post) > 0:
        buf_p[: len(post)] = post
        buf_c[: len(post)] = hc[k0:]
    if len(pre) > 0:
        buf_p[-len(pre) :] = pre
        buf_c[-len(pre) :] = hc[:k0]
    hp_f = np.fft.rfft(buf_p) * dt
    hc_f = np.fft.rfft(buf_c) * dt
    df = 1.0 / (n * dt)
    freqs = np.fft.rfftfreq(n, dt)
    keep = freqs >= float(f_lower)
    if f_final is not None and float(f_final) > 0.0:
        keep &= freqs <= float(f_final)
    return freqs, np.where(keep, hp_f, 0.0), np.where(keep, hc_f, 0.0), df, 0.0


def _to_pycbc_td(surrogate_name: str, **kwargs):
    try:
        from pycbc.types import TimeSeries
    except ImportError as exc:
        raise ImportError("PyCBC TimeSeries wrapper requires `pip install PyCBC`") from exc

    hp, hc, dt, epoch = generate_pycbc_td_arrays(surrogate=kwargs.pop("surrogate", surrogate_name), **kwargs)
    return TimeSeries(hp, delta_t=dt, epoch=epoch), TimeSeries(hc, delta_t=dt, epoch=epoch)


def _to_pycbc_fd(surrogate_name: str, **kwargs):
    try:
        from pycbc.types import FrequencySeries
    except ImportError as exc:
        raise ImportError("PyCBC FrequencySeries wrapper requires `pip install PyCBC`") from exc

    _f, hp_f, hc_f, df, epoch = generate_pycbc_fd_arrays(surrogate=kwargs.pop("surrogate", surrogate_name), **kwargs)
    return FrequencySeries(hp_f, delta_f=df, epoch=epoch), FrequencySeries(hc_f, delta_f=df, epoch=epoch)


pycbc_td_seobnr = partial(_to_pycbc_td, "seobnr-v3")
pycbc_td_teob = partial(_to_pycbc_td, "teob-v2")
pycbc_td_teob_e040 = partial(_to_pycbc_td, "teob-e040-v3")

pycbc_fd_seobnr = partial(_to_pycbc_fd, "seobnr-v3")
pycbc_fd_teob = partial(_to_pycbc_fd, "teob-v2")
pycbc_fd_teob_e040 = partial(_to_pycbc_fd, "teob-e040-v3")
