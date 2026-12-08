"""Early-inspiral Peters/1.5PN hybrid stitcher and physical reference-frequency mapping.

Finite-duration eccentric surrogates (typically covering [-4000, +50] M) span ~1.2 s at
M_tot = 60 Msun, clipping binaries below ~45-50 Msun when integrating from f_low = 20 Hz.
This module provides:

1. ``e_at_tref_from_fref``: converts a physical LVK reference frequency specification
   ``(ecc_fref, reference_frequency_hz)`` at total mass ``M`` into the surrogate's
   standardized ``(e_gw, l_gw)`` at ``t_ref = -4000 M``, using exact in-window frequency
   matching when ``f_ref`` lies inside the surrogate span and Peters (1964) quadrupole
   evolution otherwise.
2. ``hybridize_early_inspiral``: attaches a smooth 1.5PN + Peters (1964) eccentric
   inspiral for ``t < t_start`` down to any ``f_low_hz`` (e.g. 20 Hz for M = 15-40 Msun
   or 5-10 Hz for CE/ET), C^1-blended across the first few orbital cycles with no merger
   modification and exact preservation of the t = 0 coalescence peak.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from .eccentricity import EccentricityError, evolve_ecc_peters, measure as measure_eccentricity, omega22
from .generators import MTSUN_SI, Waveform, _eccentric_anomaly
from .modes import from_coorbital, to_coorbital


def estimate_f22_at_time(wf: Waveform, total_mass_msun: float, t_eval_m: float | None = None) -> float:
    """Instantaneous orbit-averaged (2,2) GW frequency in Hz near ``t_eval_m`` (default earliest stable cycle)."""
    t = wf.t
    w = omega22(t, wf.phase)
    dt_m = float(t[1] - t[0])
    # Average over ~1 orbital cycle to remove periastron bursts when estimating secular frequency.
    anchor = float(t[0] + min(250.0, 0.15 * (t[-1] - t[0]))) if t_eval_m is None else float(t_eval_m)
    w_est = float(np.interp(anchor, t, w))
    w_est = max(w_est, 2.0 * np.pi * 1e-4)
    t_orb = 4.0 * np.pi / w_est
    half_win = max(5.0 * dt_m, min(0.5 * t_orb, 0.25 * (t[-1] - t[0])))
    mask = (t >= anchor - half_win) & (t <= anchor + half_win)
    w_avg = float(np.mean(w[mask])) if np.any(mask) else w_est
    return max(w_avg, 1e-6) / (2.0 * np.pi * float(total_mass_msun) * MTSUN_SI)


def e_at_tref_from_fref(
    sur,
    *,
    q: float,
    chi1: float,
    chi2: float,
    ecc_fref: float,
    anomaly_fref: float,
    total_mass_msun: float,
    f_ref_hz: float,
    extra_fixed: dict | None = None,
) -> tuple[float, float] | None:
    """Map ``(ecc_fref, anomaly_fref)`` defined at ``f_ref_hz`` (Hz) to ``sur`` box coords.

    Uses a 2-step fixed-point solve: starts from the circular surrogate anchor at ``t_ref``,
    evolves eccentricity with Peters (1964) to/from ``f_ref_hz``, evaluates the surrogate, and
    refines ``f22(t_ref)`` if ``f_ref_hz`` falls inside the waveform frequency span.
    Returns ``None`` if the mapped point leaves the surrogate box.
    """
    ecc_fref = float(ecc_fref)
    anom = float(np.mod(anomaly_fref, 2.0 * np.pi))
    if ecc_fref < 0.0 or ecc_fref >= 1.0:
        return None

    e_lo, e_hi = sur.space.bounds["ecc"]
    fixed = {**sur.space.fixed, **(extra_fixed or {})}

    def _call_params(e_val: float, l_val: float) -> dict:
        cand = {"q": float(q), "chi1": float(chi1), "chi2": float(chi2), "ecc": float(e_val), "anomaly": float(l_val)}
        cand.update({k: v for k, v in fixed.items() if k in sur.space.fixed})
        return {k: cand[k] for k in sur.space.names}

    # Seed secular frequency at t_ref with circular surrogate (or minimum eccentricity).
    p_circ = _call_params(e_lo, 0.0)
    if not bool(sur.space.contains(np.array([[p_circ[k] for k in sur.space.names]]))[0]):
        return None
    wf_ref = sur(**p_circ)
    t_ref_m = float(wf_ref.t[0])
    f_anchor = estimate_f22_at_time(wf_ref, total_mass_msun, t_ref_m + 150.0)

    if ecc_fref == 0.0:
        e_est = 0.0
    else:
        e_est = evolve_ecc_peters(ecc_fref, float(f_ref_hz), f_anchor)
        # If mapped eccentricity lands inside box, perform 1 refinement with the eccentric waveform.
        if e_lo <= e_est <= e_hi:
            wf_e = sur(**_call_params(e_est, anom))
            f_anchor_e = estimate_f22_at_time(wf_e, total_mass_msun, t_ref_m + 150.0)
            e_est = evolve_ecc_peters(ecc_fref, float(f_ref_hz), f_anchor_e)

    if e_est < e_lo - 1e-12 or e_est > e_hi + 1e-12:
        return None
    e_est = float(np.clip(e_est, e_lo, e_hi))
    return e_est, anom


def _pn_rhs(nu: float, chi_eff: float, chi1: float, chi2: float):
    beta_so = (113.0 / 12.0) * chi_eff - (19.0 / 6.0) * nu * (chi1 + chi2)
    c1 = -(743.0 / 336.0 + 11.0 / 4.0 * nu)
    c15 = 4.0 * np.pi - beta_so

    def rhs(_t, y):
        x, e, _l, _phi_orb = y
        x = max(float(x), 1e-8)
        e = float(np.clip(e, 0.0, 0.96))
        e2 = e * e
        f_e = (1.0 + (73.0 / 24.0) * e2 + (37.0 / 96.0) * e2 * e2) / ((1.0 - e2) ** 3.5)
        pn_corr = float(np.clip(1.0 + c1 * x + c15 * (x ** 1.5), 0.35, 1.8))
        dxdt = (64.0 / 5.0) * nu * (x ** 5) * f_e * pn_corr
        dedt = -(304.0 / 15.0) * nu * (x ** 4) * e * (1.0 + (121.0 / 304.0) * e2) / ((1.0 - e2) ** 2.5)
        omega_orb = x ** 1.5
        return [dxdt, dedt, omega_orb, omega_orb]

    return rhs


def hybridize_early_inspiral(
    wf: Waveform,
    total_mass_msun: float,
    f_low_hz: float,
    *,
    blend_m: float = 400.0,
    safety_factor: float = 0.88,
    max_duration_m: float = 200_000.0,
) -> Waveform:
    """Extend a finite-window eccentric ``Waveform`` back to ``safety_factor * f_low_hz``.

    Preserves the surrogate waveform verbatim for ``t >= wf.t[0] + blend_m`` (including merger,
    ringdown, and ``t = 0`` peak alignment) and attaches a smooth Peters + 1.5PN eccentric
    inspiral for ``t < wf.t[0]`` with C^1 cosine blending over ``[t_0, t_0 + blend_m]``.
    """
    t_sur = wf.t
    dt = float(t_sur[1] - t_sur[0])
    m_tot = float(total_mass_msun)
    if m_tot <= 0.0 or f_low_hz <= 0.0:
        raise ValueError("total_mass_msun and f_low_hz must be positive")

    f_target_hz = float(safety_factor) * float(f_low_hz)
    f_start_hz = estimate_f22_at_time(wf, m_tot, float(t_sur[0]) + min(200.0, 0.1 * (t_sur[-1] - t_sur[0])))
    if f_start_hz <= f_target_hz:
        return wf

    q = float(wf.params.get("q", 1.0))
    chi1 = float(wf.params.get("chi1", 0.0))
    chi2 = float(wf.params.get("chi2", 0.0))
    nu = q / ((1.0 + q) ** 2)
    chi_eff = (q * chi1 + chi2) / (1.0 + q)

    # Matching anchor near start of surrogate, shifted slightly inward for clean finite-diff omega/amp.
    blend_m = min(float(blend_m), 0.35 * float(t_sur[-1] - t_sur[0]))
    t_match = float(t_sur[0]) + 0.5 * blend_m
    idx_m = int(np.searchsorted(t_sur, t_match))
    idx_m = int(np.clip(idx_m, 2, len(t_sur) - 3))
    t_match = float(t_sur[idx_m])

    w22_sur = omega22(t_sur, wf.phase)
    try:
        e_arr, l_arr = measure_eccentricity(t_sur, wf.phase, t_match, method="frequency")
        e0 = float(np.clip(e_arr[0], 0.0, 0.8))
        l0 = float(l_arr[0])
        f_match_hz = estimate_f22_at_time(wf, m_tot, t_match)
        omega_orb0 = float(np.pi * f_match_hz * m_tot * MTSUN_SI)
    except EccentricityError:
        e0 = float(np.clip(wf.params.get("ecc", 0.0), 0.0, 0.8))
        l0 = float(wf.params.get("anomaly", 0.0))
        omega_orb0 = float(0.5 * max(float(w22_sur[idx_m]), 1e-4))

    x0 = omega_orb0 ** (2.0 / 3.0)
    x_target = (np.pi * f_target_hz * m_tot * MTSUN_SI) ** (2.0 / 3.0)
    if x_target >= x0:
        return wf

    phi22_match = float(wf.phase[idx_m])
    amp22_match = float(wf.amp[idx_m])

    rhs = _pn_rhs(nu, chi_eff, chi1, chi2)

    def hit_flow(_t, y):
        return y[0] - x_target

    hit_flow.terminal = True
    hit_flow.direction = -1

    def hit_emax(_t, y):
        return 0.94 - y[1]

    hit_emax.terminal = True
    hit_emax.direction = -1

    t_span_back = (t_match, t_match - float(max_duration_m))
    sol = solve_ivp(
        rhs, t_span_back, [x0, e0, l0, 0.5 * phi22_match],
        method="DOP853", rtol=1e-9, atol=1e-11, dense_output=True, events=[hit_flow, hit_emax],
    )
    if len(sol.t) < 2:
        return wf

    t_back_end = float(sol.t[-1])
    # Build uniform grid ending at t_sur[0] - dt seamlessly on the exact dt spacing of sur.
    n_pre = max(1, int(np.ceil((t_sur[0] - t_back_end) / dt)))
    t_pre = t_sur[0] - dt * np.arange(n_pre, 0, -1, dtype=float)
    # Also evaluate through the blend window [t_sur[0], t_sur[0] + blend_m] for C^1 stitching.
    blend_mask = (t_sur >= t_sur[0]) & (t_sur <= t_sur[0] + blend_m)
    t_pn_full = np.concatenate([t_pre, t_sur[blend_mask]])
    # Clip queries inside ODE domain [sol.t[-1], t_match].
    t_q = np.clip(t_pn_full, min(sol.t[-1], t_match), max(sol.t[-1], t_match))
    y_q = sol.sol(t_q)
    x_q = np.maximum(y_q[0], 1e-8)
    e_q = np.clip(y_q[1], 0.0, 0.94)
    l_q = y_q[2]
    phi_orb_q = y_q[3]

    # Leading-order Keplerian pericentre burst modulation on orbital phase & amplitude.
    u_q = _eccentric_anomaly(l_q, e_q)
    denom = np.maximum(1.0 - e_q * np.cos(u_q), 0.05)
    # Match overall amplitude scale & phase offset strictly at t_match so C^0 & C^1 agree.
    u0 = _eccentric_anomaly(np.array([l0]), np.array([e0]))[0]
    amp_raw_match = x0 / max(1.0 - e0 * np.cos(u0), 0.05)
    amp_scale = amp22_match / max(amp_raw_match, 1e-12)
    amp_pn = amp_scale * (x_q / denom)

    # First-order eccentric phase modulation delta_phi ~ 2 e sin(l) relative to t_match.
    phase_pn = 2.0 * (phi_orb_q + e_q * np.sin(l_q) - e0 * np.sin(l0))
    # Enforce exact phase value & frequency continuity at idx_m inside the blend window.
    i_b = int(np.searchsorted(t_pn_full, t_match))
    i_b = int(np.clip(i_b, 0, len(t_pn_full) - 1))
    dphi0 = phi22_match - float(phase_pn[i_b])
    phase_pn = phase_pn + dphi0

    # Smooth cosine blend over [t_sur[0], t_sur[0] + blend_m]: 0 -> full PN, 1 -> full surrogate.
    n_b = int(np.count_nonzero(blend_mask))
    s = np.linspace(0.0, 1.0, max(n_b, 2))[:n_b]
    alpha = 0.5 * (1.0 - np.cos(np.pi * s))
    amp_blend = (1.0 - alpha) * amp_pn[n_pre:] + alpha * wf.amp[blend_mask]
    # Unwrap difference in blend window to prevent 2pi jumps.
    dp_diff = phase_pn[n_pre:] - wf.phase[blend_mask]
    dp_diff -= 2.0 * np.pi * np.round(dp_diff[min(i_b - n_pre, len(dp_diff) - 1)] / (2.0 * np.pi))
    phase_blend = wf.phase[blend_mask] + (1.0 - alpha) * dp_diff

    t_out = np.concatenate([t_pre, t_sur])
    amp_out = np.concatenate([amp_pn[:n_pre], amp_blend, wf.amp[~blend_mask]])
    phase_out = np.concatenate([phase_pn[:n_pre], phase_blend, wf.phase[~blend_mask]])

    hm_out: dict[tuple[int, int], np.ndarray] | None = None
    if wf.higher_modes:
        hm_out = {}
        amp_ratio = np.clip(amp_pn[:n_pre] / max(float(wf.amp[0]), 1e-12), 0.0, 2.0)
        for (l, m), h_lm in wf.higher_modes.items():
            h_co = to_coorbital(h_lm, wf.phase, m)
            # Slow co-orbital amplitude scales cleanly as (A_22(t)/A_22(t_0))^(m/2) during early inspiral.
            scale_hm = (amp_ratio ** (0.5 * m))
            h_co_pre = h_co[0] * scale_hm
            h_co_full = np.concatenate([h_co_pre, h_co])
            # Smooth fade across first blend_m cycles is unnecessary since h_co(t_0) matches identically.
            hm_out[(l, m)] = from_coorbital(h_co_full, phase_out, m)

    return Waveform(t_out, amp_out, phase_out, 0.0, dict(wf.params), higher_modes=hm_out)
