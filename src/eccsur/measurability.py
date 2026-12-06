"""Residual eccentricity measurability: Fisher matrices, distinguishability, and spin bias.

Uses the sub-millisecond surrogate to answer:
  1. What is the 1-sigma uncertainty ``sigma_e`` and 3-sigma minimum measurable residual
     eccentricity ``e_min(M_tot, SNR, detector)`` across aLIGO, LIGO A+ (LIGO-India),
     Cosmic Explorer, and Einstein Telescope (ET-D)?
  2. How much do higher multipoles ``(2,1), (3,3), (4,4)`` break parameter degeneracies
     and tighten ``sigma_e`` for unequal-mass, inclined binaries?
  3. At what residual eccentricity does fitting with a quasi-circular waveform bias
     recovered effective spin ``Delta chi_eff`` beyond 1-sigma statistical uncertainty
     (Cutler & Vallisneri 2007, PRD 76, 104018)?

All Fisher derivatives are computed on a single fixed physical time/frequency grid so
mass derivatives ``dh / dM_tot`` contain zero frequency-grid-shift artefacts, and the
eccentricity sector uses Cartesian ``(e_x, e_y) = (e cos l, e sin l)`` coordinates, which
remain smooth and non-singular all the way down to the quasi-circular limit ``e = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .eccentricity import evolve_ecc_peters
from .generators import MTSUN_SI
from .metrics import DETECTORS, _next_pow2, get_psd, start_frequency_hz
from .modes import spin_weighted_ylm, synthesize_polarizations
from .surrogate import Surrogate


def _tukey_taper(n: int, frac: float = 0.04) -> np.ndarray:
    """Symmetric cosine taper over the first and last ``frac/2`` of samples.

    Kept for backward compatibility only. Do NOT use it on surrogate waveforms: the window
    ends ~50 M after the peak, so a symmetric taper of a few per cent eats into the merger
    (peak amplitude x0.68 for frac = 0.04 on a 4050 M window). Use :func:`analysis_window`.
    """
    w = np.ones(n, dtype=float)
    m = max(2, int(round(0.5 * frac * n)))
    if 2 * m >= n:
        return np.hanning(n)
    k = np.arange(m, dtype=float)
    ramp = 0.5 * (1.0 - np.cos(np.pi * k / m))
    w[:m] = ramp
    w[-m:] = ramp[::-1]
    return w


def analysis_window(n: int, dt_m: float, start_frac: float = 0.04, end_m: float = 10.0) -> np.ndarray:
    """Asymmetric cosine window for surrogate waveforms that end shortly after merger.

    - The start (abrupt beginning of the modelled inspiral) is tapered over the first
      ``start_frac`` of the samples, to suppress spectral leakage.
    - The end is tapered only over the last ``end_m`` (in units of M, with sample spacing
      ``dt_m`` in M). On the default -4000 M to +50 M window that ramp covers +40 M to
      +50 M, where the (2,2) ringdown is already below ~2% of its peak, so the merger and
      early ringdown are untouched.
    """
    w = np.ones(n, dtype=float)
    m_start = max(2, int(round(start_frac * n)))
    m_end = max(2, int(round(end_m / dt_m)))
    if m_start + m_end >= n:
        return np.hanning(n)
    k = np.arange(m_start, dtype=float)
    w[:m_start] = 0.5 * (1.0 - np.cos(np.pi * k / m_start))
    k = np.arange(m_end, dtype=float)
    w[-m_end:] = (0.5 * (1.0 - np.cos(np.pi * k / m_end)))[::-1]
    return w


def chirp_mass(total_mass: float, q: float) -> float:
    """Chirp mass ``M_c = M * nu^(3/5)`` for ``q = m1 / m2 >= 1``."""
    nu = q / (1.0 + q) ** 2
    return float(total_mass * (nu ** 0.6))


def _fixed_grid_strain(
    sur: Surrogate,
    params: dict,
    total_mass: float,
    t_phys: np.ndarray,
    window: np.ndarray,
    n_fft: int,
    *,
    m_scale: float,
    inclination: float | None = None,
    phi_ref: float = 0.0,
    use_modes: tuple[tuple[int, int], ...] | None = None,
    phase_deriv: bool = False,
) -> np.ndarray:
    """Evaluate surrogate waveform resampled onto a fixed physical time grid, then rFFT/FFT.

    If ``inclination is None`` returns the real part of the (2,2) strain ``Re(h22 * e^{2i phi_ref})``
    (equivalent to a face-on detector). If ``inclination`` is a float, synthesises the real
    ``h_+(inclination, phi_ref)`` polarisation over ``use_modes`` (defaults to ``sur.modes``).
    When ``phase_deriv=True``, returns the exact analytic derivative ``d h_tilde / d phi_ref``.
    """
    wf = sur(**params)
    t_m_query = t_phys / (total_mass * MTSUN_SI)
    # Guard floating-point rounding at boundaries.
    t_m_query = np.clip(t_m_query, wf.t[0], wf.t[-1])

    amp22 = CubicSpline(wf.t, wf.amp)(t_m_query)
    phi22 = CubicSpline(wf.t, wf.phase)(t_m_query)
    h22 = amp22 * np.exp(-1j * phi22)

    if inclination is None:
        # Face-on single-(2,2) real strain h_+ = Re(h22 * exp(i * 2 * phi_ref))
        # (matches Y_{-2,22}(0, phi) = sqrt(5/(4pi)) exp(2 i phi)).
        pref = np.sqrt(5.0 / (4.0 * np.pi))
        rot = np.exp(2j * phi_ref)
        if phase_deriv:
            h_t = (2j * pref * rot * h22).real
        else:
            h_t = (pref * rot * h22).real
    else:
        modes_wanted = sur.modes if use_modes is None else tuple(use_modes)
        mode_dict: dict[tuple[int, int], np.ndarray] = {(2, 2): h22}
        if wf.higher_modes:
            for lm in modes_wanted:
                if lm == (2, 2) or lm not in wf.higher_modes:
                    continue
                _, m = lm
                h_co = wf.higher_modes[lm] * np.exp(1j * (0.5 * m) * wf.phase)
                re = CubicSpline(wf.t, h_co.real)(t_m_query)
                im = CubicSpline(wf.t, h_co.imag)(t_m_query)
                mode_dict[lm] = (re + 1j * im) * np.exp(-1j * (0.5 * m) * phi22)
        if not phase_deriv:
            hp, _ = synthesize_polarizations(mode_dict, inclination, phi_ref)
            h_t = hp
        else:
            # Analytic derivative of h_+ = Re sum_{l,m} [Y_{lm} h_{lm} + (-1)^l Y_{l,-m} h_{lm}^*]
            # with respect to phi_ref (Y_{lm} ~ exp(i m phi_ref)).
            dstrain = np.zeros_like(h22, dtype=np.complex128)
            for (l, m), h_lm in mode_dict.items():
                ylm = spin_weighted_ylm(-2, l, m, inclination, phi_ref)
                ylm_neg = spin_weighted_ylm(-2, l, -m, inclination, phi_ref)
                dstrain = dstrain + (1j * m) * ylm * h_lm + (-1j * m) * ((-1) ** l) * ylm_neg * np.conj(h_lm)
            h_t = dstrain.real

    dt_s = float(t_phys[1] - t_phys[0])
    # Physical amplitude scales linearly with total_mass at fixed luminosity distance.
    h_t = (total_mass / m_scale) * h_t * window
    return np.fft.rfft(h_t, n=n_fft) * dt_s


def inner_product(a_fd: np.ndarray, b_fd: np.ndarray, inv_psd: np.ndarray, df: float) -> float:
    """Noise-weighted inner product ``<a | b> = 4 Re sum_f a(f) b*(f) / S_n(f) df``."""
    return float(4.0 * df * np.real(np.sum(a_fd * np.conj(b_fd) * inv_psd)))


def _resolve_detector(psd, f_low: float | None):
    if isinstance(psd, str):
        key = psd.lower().replace("-", "_").replace("+", "plus")
        if key not in DETECTORS:
            raise ValueError(f"unknown detector {psd!r}; choose from {sorted(DETECTORS)}")
        fn, default_flow, label = DETECTORS[key]
        return fn, (default_flow if f_low is None else float(f_low)), key, label
    return get_psd(psd), (20.0 if f_low is None else float(f_low)), "custom", "Custom PSD"


def _polar_to_exey(ecc: float, anomaly: float) -> tuple[float, float]:
    return float(ecc * np.cos(anomaly)), float(ecc * np.sin(anomaly))


def _exey_to_polar(ex: float, ey: float) -> tuple[float, float]:
    e = float(np.hypot(ex, ey))
    ell = float(np.mod(np.arctan2(ey, ex), 2.0 * np.pi))
    return e, ell


@dataclass
class FisherResult:
    """Outputs of a Fisher Information Matrix calculation for residual eccentricity."""

    detector: str
    detector_label: str
    total_mass: float
    snr: float
    f_low_hz: float
    f_start_hz: float
    params: dict
    names: list[str]
    fisher: np.ndarray
    covariance: np.ndarray
    sigma: dict[str, float]
    correlations: dict[str, float]
    condition_number: float
    sigma_e: float
    e_min_3sigma: float
    e_min_3sigma_20hz: float | None
    e_min_3sigma_10hz: float | None
    modes: tuple[tuple[int, int], ...]
    inclination: float | None
    # False when 3 sigma_e exceeds the surrogate's e_max: the Fisher estimate then lies outside
    # the modelled range and only says "not measurable below e_max at this mass/SNR".
    e_min_within_model: bool = True

    def to_dict(self) -> dict:
        return {
            "detector": self.detector,
            "detector_label": self.detector_label,
            "total_mass": self.total_mass,
            "snr": self.snr,
            "f_low_hz": self.f_low_hz,
            "f_start_hz": self.f_start_hz,
            "params": {k: float(v) for k, v in self.params.items()},
            "names": list(self.names),
            "sigma": {k: float(v) for k, v in self.sigma.items()},
            "correlations": {k: float(v) for k, v in self.correlations.items()},
            "condition_number": float(self.condition_number),
            "sigma_e": float(self.sigma_e),
            "e_min_3sigma": float(self.e_min_3sigma),
            "e_min_3sigma_20hz": None if self.e_min_3sigma_20hz is None else float(self.e_min_3sigma_20hz),
            "e_min_3sigma_10hz": None if self.e_min_3sigma_10hz is None else float(self.e_min_3sigma_10hz),
            "modes": [[int(l), int(m)] for l, m in self.modes],
            "inclination": None if self.inclination is None else float(self.inclination),
            "e_min_within_model": bool(self.e_min_within_model),
        }


def _invert_fisher(gamma: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale-normalised inversion of a symmetric positive-definite Fisher matrix."""
    diag = np.sqrt(np.maximum(np.diag(gamma), 1e-300))
    normed = gamma / np.outer(diag, diag)
    normed = 0.5 * (normed + normed.T)
    eigvals = np.linalg.eigvalsh(normed)
    cond = float(np.max(np.abs(eigvals)) / max(np.min(np.abs(eigvals)), 1e-300))
    inv_normed = np.linalg.pinv(normed, rcond=1e-12)
    cov = inv_normed / np.outer(diag, diag)
    return 0.5 * (cov + cov.T), cond


def _make_grid(sur: Surrogate, total_mass: float, dm_margin: float = 0.01):
    """Fixed physical time grid staying strictly inside the surrogate window at M +/- dm_margin*M."""
    dt_m = float(sur.t[1] - sur.t[0])
    dt_s = dt_m * total_mass * MTSUN_SI
    m_min = total_mass * (1.0 - dm_margin)
    t_lo = sur.t[0] * m_min * MTSUN_SI
    t_hi = sur.t[-1] * m_min * MTSUN_SI
    n_samp = int(np.floor((t_hi - t_lo) / dt_s)) + 1
    t_phys = t_lo + dt_s * np.arange(n_samp, dtype=float)
    n_fft = _next_pow2(2 * n_samp)
    freqs = np.fft.rfftfreq(n_fft, dt_s)
    df = float(freqs[1] - freqs[0])
    # Physical grid at M_min: sample spacing dt_m * (M / M_min) in units of M_min.
    window = analysis_window(n_samp, dt_m * total_mass / m_min, start_frac=0.04, end_m=10.0)
    return t_phys, window, n_fft, freqs, df


def _step_for(name: str, val: float, lo: float, hi: float) -> float:
    span = hi - lo
    if name in ("q", "chi1", "chi2"):
        return min(1e-3, 0.02 * span)
    return min(2e-3, 0.02 * span)


def _eval_with_step(
    sur: Surrogate,
    base_params: dict,
    name: str,
    step: float,
    total_mass: float,
    t_phys: np.ndarray,
    window: np.ndarray,
    n_fft: int,
    *,
    inclination: float | None,
    phi_ref: float,
    use_modes: tuple[tuple[int, int], ...] | None,
) -> np.ndarray:
    """Central difference (falling back to one-sided at box boundary) for an intrinsic parameter."""
    lo, hi = sur.space.bounds[name]
    v = float(base_params[name])
    can_plus = v + step <= hi + 1e-12
    can_minus = v - step >= lo - 1e-12
    kw = dict(m_scale=total_mass, inclination=inclination, phi_ref=phi_ref, use_modes=use_modes)
    if can_plus and can_minus:
        p_hi = {**base_params, name: min(v + step, hi)}
        p_lo = {**base_params, name: max(v - step, lo)}
        h_hi = _fixed_grid_strain(sur, p_hi, total_mass, t_phys, window, n_fft, **kw)
        h_lo = _fixed_grid_strain(sur, p_lo, total_mass, t_phys, window, n_fft, **kw)
        return (h_hi - h_lo) / (p_hi[name] - p_lo[name])
    if can_plus:
        p1 = {**base_params, name: min(v + step, hi)}
        p2 = {**base_params, name: min(v + 2.0 * step, hi)}
        h0 = _fixed_grid_strain(sur, base_params, total_mass, t_phys, window, n_fft, **kw)
        h1 = _fixed_grid_strain(sur, p1, total_mass, t_phys, window, n_fft, **kw)
        if p2[name] > p1[name] + 1e-12:
            h2 = _fixed_grid_strain(sur, p2, total_mass, t_phys, window, n_fft, **kw)
            h_step = p1[name] - v
            return (-3.0 * h0 + 4.0 * h1 - h2) / (2.0 * h_step)
        return (h1 - h0) / (p1[name] - v)
    p1 = {**base_params, name: max(v - step, lo)}
    p2 = {**base_params, name: max(v - 2.0 * step, lo)}
    h0 = _fixed_grid_strain(sur, base_params, total_mass, t_phys, window, n_fft, **kw)
    h1 = _fixed_grid_strain(sur, p1, total_mass, t_phys, window, n_fft, **kw)
    if p2[name] < p1[name] - 1e-12:
        h2 = _fixed_grid_strain(sur, p2, total_mass, t_phys, window, n_fft, **kw)
        h_step = v - p1[name]
        return (3.0 * h0 - 4.0 * h1 + h2) / (2.0 * h_step)
    return (h0 - h1) / (v - p1[name])


def fisher_analysis(
    sur: Surrogate,
    params: dict,
    total_mass: float,
    *,
    snr: float = 20.0,
    psd="aligo",
    f_low: float | None = None,
    f_high: float | None = None,
    inclination: float | None = None,
    phi_ref: float = 0.0,
    use_modes: tuple[tuple[int, int], ...] | None = None,
    de: float = 2e-3,
    include_extrinsic: bool = True,
) -> FisherResult:
    """Compute the Fisher matrix and marginalised eccentricity uncertainty around ``params``.

    ``params`` supplies values for all free parameters of ``sur.space`` (e.g. ``q, chi1, chi2,
    ecc, anomaly``). Eccentricity is differentiated in Cartesian ``(e_x, e_y)`` coordinates so
    the Fisher matrix stays smooth and invertible even at ``ecc = 0`` (the quasi-circular null
    limit).
    """
    psd_fn, f_lo, det_key, det_label = _resolve_detector(psd, f_low)
    base = {**sur.space.fixed, **params}
    free_in = {k: float(base[k]) for k in sur.space.names}
    active_modes = ((2, 2),) if inclination is None else (sur.modes if use_modes is None else tuple(use_modes))

    t_phys, window, n_fft, freqs, df = _make_grid(sur, total_mass)
    band = freqs >= f_lo
    if f_high is not None:
        band &= freqs <= float(f_high)
    inv_psd = np.zeros_like(freqs)
    inv_psd[band] = 1.0 / psd_fn(freqs[band])

    kw = dict(m_scale=total_mass, inclination=inclination, phi_ref=phi_ref, use_modes=active_modes)
    h0 = _fixed_grid_strain(sur, free_in, total_mass, t_phys, window, n_fft, **kw)
    raw_snr = float(np.sqrt(inner_product(h0, h0, inv_psd, df)))
    if raw_snr <= 0.0:
        raise ValueError("waveform has zero SNR in the detector band; check total_mass and f_low")
    scale = float(snr) / raw_snr

    names: list[str] = []
    derivs: list[np.ndarray] = []

    # 1. Total mass M_tot (central difference on fixed physical grid).
    dm = 1e-3 * total_mass
    hp_m = _fixed_grid_strain(sur, free_in, total_mass + dm, t_phys, window, n_fft, **kw)
    hm_m = _fixed_grid_strain(sur, free_in, total_mass - dm, t_phys, window, n_fft, **kw)
    names.append("M_tot")
    derivs.append(scale * (hp_m - hm_m) / (2.0 * dm))

    # 2. Non-eccentric free intrinsic parameters (q, chi1, chi2).
    for name in sur.space.names:
        if name in ("ecc", "anomaly"):
            continue
        step = _step_for(name, free_in[name], *sur.space.bounds[name])
        names.append(name)
        derivs.append(scale * _eval_with_step(
            sur, free_in, name, step, total_mass, t_phys, window, n_fft,
            inclination=inclination, phi_ref=phi_ref, use_modes=active_modes,
        ))

    # 3. Eccentricity sector.
    has_polar = "ecc" in sur.space.names and "anomaly" in sur.space.names and sur.space.polar is not None
    if has_polar:
        e0 = free_in["ecc"]
        l0 = free_in["anomaly"]
        ex0, ey0 = _polar_to_exey(e0, l0)
        e_max = sur.space.bounds["ecc"][1]
        step_e = min(de, 0.05 * e_max)
        for cname, dex, dey in (("e_x", step_e, 0.0), ("e_y", 0.0, step_e)):
            ep, lp = _exey_to_polar(ex0 + dex, ey0 + dey)
            em, lm = _exey_to_polar(ex0 - dex, ey0 - dey)
            if ep <= e_max - 1e-12 and em <= e_max - 1e-12:
                hp_e = _fixed_grid_strain(sur, {**free_in, "ecc": ep, "anomaly": lp}, total_mass, t_phys, window, n_fft, **kw)
                hm_e = _fixed_grid_strain(sur, {**free_in, "ecc": em, "anomaly": lm}, total_mass, t_phys, window, n_fft, **kw)
                dh = (hp_e - hm_e) / (2.0 * step_e)
            elif em <= e_max - 1e-12:
                hm_e = _fixed_grid_strain(sur, {**free_in, "ecc": em, "anomaly": lm}, total_mass, t_phys, window, n_fft, **kw)
                dh = (h0 - hm_e) / step_e
            else:
                hp_e = _fixed_grid_strain(sur, {**free_in, "ecc": ep, "anomaly": lp}, total_mass, t_phys, window, n_fft, **kw)
                dh = (hp_e - h0) / step_e
            names.append(cname)
            derivs.append(scale * dh)
    elif "ecc" in sur.space.names:
        step_e = min(de, 0.05 * sur.space.bounds["ecc"][1])
        names.append("ecc")
        derivs.append(scale * _eval_with_step(
            sur, free_in, "ecc", step_e, total_mass, t_phys, window, n_fft,
            inclination=inclination, phi_ref=phi_ref, use_modes=active_modes,
        ))

    # 4. Analytic extrinsic derivatives: t_c, phi_ref, ln_A.
    if include_extrinsic:
        h0_s = scale * h0
        names.append("t_c")
        derivs.append((-2j * np.pi * freqs) * h0_s)
        dphi = scale * _fixed_grid_strain(
            sur, free_in, total_mass, t_phys, window, n_fft, phase_deriv=True, **kw
        )
        names.append("phi_ref")
        derivs.append(dphi)
        names.append("ln_A")
        derivs.append(h0_s)

    p = len(names)
    gamma = np.zeros((p, p), dtype=float)
    for i in range(p):
        for j in range(i, p):
            val = inner_product(derivs[i], derivs[j], inv_psd, df)
            gamma[i, j] = gamma[j, i] = val

    cov, cond = _invert_fisher(gamma)
    sigma = {name: float(np.sqrt(max(cov[i, i], 0.0))) for i, name in enumerate(names)}

    # Derived uncertainties for M_chirp, chi_eff, chi_a, and radial eccentricity sigma_e.
    q_val = float(base["q"])
    nu = q_val / (1.0 + q_val) ** 2
    dnu_dq = (1.0 - q_val) / (1.0 + q_val) ** 3
    if "q" in names:
        g_mc = np.zeros(p)
        g_mc[names.index("M_tot")] = nu**0.6
        g_mc[names.index("q")] = total_mass * 0.6 * (nu ** (-0.4)) * dnu_dq
        sigma["M_chirp"] = float(np.sqrt(max(g_mc @ cov @ g_mc, 0.0)))

    g_chieff = None
    if {"chi1", "chi2"} <= set(names):
        g_chieff = np.zeros(p)
        g_chieff[names.index("chi1")] = q_val / (1.0 + q_val)
        g_chieff[names.index("chi2")] = 1.0 / (1.0 + q_val)
        if "q" in names:
            g_chieff[names.index("q")] = (base["chi1"] - base["chi2"]) / (1.0 + q_val) ** 2
        sigma["chi_eff"] = float(np.sqrt(max(g_chieff @ cov @ g_chieff, 0.0)))

        g_chia = np.zeros(p)
        g_chia[names.index("chi1")] = 0.5
        g_chia[names.index("chi2")] = -0.5
        sigma["chi_a"] = float(np.sqrt(max(g_chia @ cov @ g_chia, 0.0)))

    correlations: dict[str, float] = {}
    if has_polar:
        ix, iy = names.index("e_x"), names.index("e_y")
        cov_ee = cov[np.ix_([ix, iy], [ix, iy])]
        if free_in["ecc"] > 1e-6:
            u = np.array([np.cos(free_in["anomaly"]), np.sin(free_in["anomaly"])])
            sigma_e = float(np.sqrt(max(u @ cov_ee @ u, 0.0)))
            g_e = np.zeros(p)
            g_e[ix], g_e[iy] = u[0], u[1]
        else:
            # Circular null limit: RMS radial uncertainty across anomaly (isotropic Rayleigh scale).
            sigma_e = float(np.sqrt(max(0.5 * np.trace(cov_ee), 0.0)))
            g_e = np.zeros(p)
            g_e[ix] = 1.0
        sigma["e_ref"] = sigma_e
        sig_ge = float(np.sqrt(max(g_e @ cov @ g_e, 0.0)))
        if g_chieff is not None and sigma["chi_eff"] > 0 and sig_ge > 0:
            correlations["e_chi_eff"] = float((g_e @ cov @ g_chieff) / (sig_ge * sigma["chi_eff"]))
        if "M_tot" in names and sigma["M_tot"] > 0 and sig_ge > 0:
            g_m = np.zeros(p)
            g_m[names.index("M_tot")] = 1.0
            correlations["e_M_tot"] = float((g_e @ cov @ g_m) / (sig_ge * sigma["M_tot"]))
    elif "ecc" in names:
        ie = names.index("ecc")
        sigma_e = sigma["ecc"]
        sigma["e_ref"] = sigma_e
        if g_chieff is not None and sigma["chi_eff"] > 0 and sigma_e > 0:
            g_e = np.zeros(p)
            g_e[ie] = 1.0
            correlations["e_chi_eff"] = float((g_e @ cov @ g_chieff) / (sigma_e * sigma["chi_eff"]))
    else:
        sigma_e = float("nan")

    # Map 3-sigma threshold from t_ref (at f_start_hz) to standard 20 Hz and 10 Hz reference frequencies.
    wf0 = sur(**free_in)
    f_start = start_frequency_hz(wf0.phase, wf0.t, total_mass)
    e_min_3 = 3.0 * sigma_e
    e_min_20 = e_min_10 = None
    if np.isfinite(e_min_3) and 0.0 < e_min_3 < 0.9:
        try:
            e_min_20 = evolve_ecc_peters(e_min_3, f_start, 20.0)
        except ValueError:
            e_min_20 = None
        try:
            e_min_10 = evolve_ecc_peters(e_min_3, f_start, 10.0)
        except ValueError:
            e_min_10 = None

    return FisherResult(
        detector=det_key,
        detector_label=det_label,
        total_mass=float(total_mass),
        snr=float(snr),
        f_low_hz=float(f_lo),
        f_start_hz=float(f_start),
        params=base,
        names=names,
        fisher=gamma,
        covariance=cov,
        sigma=sigma,
        correlations=correlations,
        condition_number=cond,
        sigma_e=float(sigma_e),
        e_min_3sigma=float(e_min_3),
        e_min_3sigma_20hz=e_min_20,
        e_min_3sigma_10hz=e_min_10,
        modes=active_modes,
        inclination=inclination,
        e_min_within_model=bool(np.isfinite(e_min_3) and "ecc" in sur.space.bounds
                                and e_min_3 <= sur.space.bounds["ecc"][1]),
    )


def distinguishability_threshold(
    sur: Surrogate,
    base_params: dict,
    total_mass: float,
    *,
    snr: float = 20.0,
    psd="aligo",
    f_low: float | None = None,
    f_high: float | None = None,
    inclination: float | None = None,
    phi_ref: float = 0.0,
    anomaly: float = 0.0,
    threshold_delta_snr: float = 3.0,
) -> dict:
    """Lindblom/Baird mismatch distinguishability threshold: ``SNR * sqrt(2 * M(h(e), h(0))) = thr``.

    Returns the unmarginalised mismatch-based eccentricity threshold (ignoring parameter
    degeneracies), useful as a lower bound against the full marginalised Fisher ``e_min_3sigma``.
    """
    from .metrics import mismatch_psd, mismatch_real_psd

    psd_fn, f_lo, det_key, _ = _resolve_detector(psd, f_low)
    free_circ = {k: float(base_params.get(k, sur.space.fixed.get(k, 0.0))) for k in sur.space.names}
    free_circ["ecc"] = 0.0
    if "anomaly" in free_circ:
        free_circ["anomaly"] = float(anomaly)
    wf0 = sur(**free_circ)
    dt = float(sur.t[1] - sur.t[0])

    def mm(e: float) -> float:
        p = {**free_circ, "ecc": float(e)}
        wf = sur(**p)
        if inclination is None:
            return mismatch_psd(wf0.h22, wf.h22, dt, total_mass, f_low=f_lo, f_high=f_high, psd=psd_fn)
        hp0, _ = wf0.polarizations(inclination, phi_ref)
        hp1, _ = wf.polarizations(inclination, phi_ref)
        return mismatch_real_psd(hp0, hp1, dt, total_mass, f_low=f_lo, f_high=f_high, psd=psd_fn)

    target_mm = (threshold_delta_snr / float(snr)) ** 2 / 2.0
    e_hi = sur.space.bounds["ecc"][1]
    mm_hi = mm(e_hi)
    if mm_hi < target_mm:
        e_thr = float("nan")
    else:
        e_thr = float(brentq(lambda e: mm(e) - target_mm, 0.0, e_hi, xtol=1e-5))
    return {
        "detector": det_key,
        "total_mass": float(total_mass),
        "snr": float(snr),
        "threshold_delta_snr": float(threshold_delta_snr),
        "target_mismatch": float(target_mm),
        "e_distinguishable": e_thr,
        "mismatch_at_emax": float(mm_hi),
    }


def cutler_vallisneri_bias(
    sur: Surrogate,
    base_params: dict,
    ecc_values,
    total_mass: float,
    *,
    snr: float = 20.0,
    psd="aligo",
    f_low: float | None = None,
    f_high: float | None = None,
    inclination: float | None = None,
    phi_ref: float = 0.0,
    anomaly: float = 0.0,
    use_modes: tuple[tuple[int, int], ...] | None = None,
) -> dict:
    """Cutler-Vallisneri (2007) systematic bias from fitting eccentric signals with circular templates.

    For each residual eccentricity ``e_res`` in ``ecc_values``, aligns the true eccentric signal
    ``h(e_res)`` in time/phase/amplitude to the quasi-circular waveform ``h(0)`` and projects
    ``delta_h = h_aligned(e_res) - h(0)`` onto the quasi-circular Fisher matrix ``Gamma_circ``:

        Delta theta^i_sys = (Gamma_circ^-1)^{ij} <d_j h_circ | delta_h>.

    Note that ``Delta theta_sys`` is independent of SNR, while statistical error scales as ``1/SNR``.
    """
    psd_fn, f_lo, det_key, det_label = _resolve_detector(psd, f_low)
    base = {**sur.space.fixed, **base_params, "ecc": 0.0}
    if "anomaly" in sur.space.names:
        base["anomaly"] = float(anomaly)
    free_circ = {k: float(base[k]) for k in sur.space.names}
    active_modes = ((2, 2),) if inclination is None else (sur.modes if use_modes is None else tuple(use_modes))

    t_phys, window, n_fft, freqs, df = _make_grid(sur, total_mass)
    band = freqs >= f_lo
    if f_high is not None:
        band &= freqs <= float(f_high)
    inv_psd = np.zeros_like(freqs)
    inv_psd[band] = 1.0 / psd_fn(freqs[band])

    kw = dict(m_scale=total_mass, inclination=inclination, phi_ref=phi_ref, use_modes=active_modes)
    h0 = _fixed_grid_strain(sur, free_circ, total_mass, t_phys, window, n_fft, **kw)
    raw_snr = float(np.sqrt(inner_product(h0, h0, inv_psd, df)))
    scale = float(snr) / raw_snr
    h0_s = scale * h0

    # Build quasi-circular Fisher matrix (all parameters EXCEPT eccentricity).
    names: list[str] = ["M_tot"]
    dm = 1e-3 * total_mass
    hp_m = _fixed_grid_strain(sur, free_circ, total_mass + dm, t_phys, window, n_fft, **kw)
    hm_m = _fixed_grid_strain(sur, free_circ, total_mass - dm, t_phys, window, n_fft, **kw)
    derivs: list[np.ndarray] = [scale * (hp_m - hm_m) / (2.0 * dm)]

    for name in sur.space.names:
        if name in ("ecc", "anomaly"):
            continue
        step = _step_for(name, free_circ[name], *sur.space.bounds[name])
        names.append(name)
        derivs.append(scale * _eval_with_step(
            sur, free_circ, name, step, total_mass, t_phys, window, n_fft,
            inclination=inclination, phi_ref=phi_ref, use_modes=active_modes,
        ))

    names.extend(["t_c", "phi_ref", "ln_A"])
    derivs.append((-2j * np.pi * freqs) * h0_s)
    derivs.append(scale * _fixed_grid_strain(sur, free_circ, total_mass, t_phys, window, n_fft, phase_deriv=True, **kw))
    derivs.append(h0_s)

    p = len(names)
    gamma = np.zeros((p, p), dtype=float)
    for i in range(p):
        for j in range(i, p):
            val = inner_product(derivs[i], derivs[j], inv_psd, df)
            gamma[i, j] = gamma[j, i] = val
    cov, cond = _invert_fisher(gamma)

    q_val = float(base["q"])
    nu = q_val / (1.0 + q_val) ** 2
    dnu_dq = (1.0 - q_val) / (1.0 + q_val) ** 3
    mc0 = chirp_mass(total_mass, q_val)
    has_spins = {"chi1", "chi2"} <= set(names)
    sigma_chieff = float("nan")
    if has_spins:
        g_ce = np.zeros(p)
        g_ce[names.index("chi1")] = q_val / (1.0 + q_val)
        g_ce[names.index("chi2")] = 1.0 / (1.0 + q_val)
        if "q" in names:
            g_ce[names.index("q")] = (base["chi1"] - base["chi2"]) / (1.0 + q_val) ** 2
        sigma_chieff = float(np.sqrt(max(g_ce @ cov @ g_ce, 0.0)))
    sigma_mc = float("nan")
    if "q" in names:
        g_mc = np.zeros(p)
        g_mc[names.index("M_tot")] = nu**0.6
        g_mc[names.index("q")] = total_mass * 0.6 * (nu ** (-0.4)) * dnu_dq
        sigma_mc = float(np.sqrt(max(g_mc @ cov @ g_mc, 0.0)))

    # Precompute full-FFT lag alignment helper for aligning h(e) to h0 before linear CV projection.
    dt_s = float(t_phys[1] - t_phys[0])
    rows = []
    for e_val in np.atleast_1d(ecc_values):
        e_val = float(e_val)
        h_e = scale * _fixed_grid_strain(
            sur, {**free_circ, "ecc": e_val}, total_mass, t_phys, window, n_fft, **kw
        )
        # Align optimal time shift between h_e and h0_s to keep linear expansion valid.
        corr = np.fft.irfft(h_e * np.conj(h0_s) * inv_psd, n=n_fft)
        lag = int(np.argmax(corr))
        if lag > n_fft // 2:
            lag -= n_fft
        dt_shift = -lag * dt_s
        h_e_aligned = h_e * np.exp(-2j * np.pi * freqs * dt_shift)
        # Match overall amplitude projection <h0|h_e>/<h0|h0> so mismatch is purely dephasing.
        overlap_num = inner_product(h_e_aligned, h0_s, inv_psd, df)
        norm_e = float(np.sqrt(inner_product(h_e_aligned, h_e_aligned, inv_psd, df)))
        mismatch = float(max(0.0, 1.0 - overlap_num / (norm_e * snr)))
        dh = h_e_aligned - h0_s

        proj = np.array([inner_product(d, dh, inv_psd, df) for d in derivs], dtype=float)
        delta = cov @ proj
        d_map = dict(zip(names, map(float, delta)))

        d_mc = d_map["M_tot"] * (nu**0.6) + d_map.get("q", 0.0) * total_mass * 0.6 * (nu ** (-0.4)) * dnu_dq
        row = {
            "e_ref": e_val,
            "mismatch_vs_circ": mismatch,
            "delta_M_tot": d_map["M_tot"],
            "delta_M_chirp": float(d_mc),
            "delta_M_chirp_rel": float(d_mc / mc0),
            "delta_q": d_map.get("q", 0.0),
        }
        if has_spins:
            d_ce = (
                q_val * d_map["chi1"] + d_map["chi2"]
                + d_map.get("q", 0.0) * (base["chi1"] - base["chi2"]) / (1.0 + q_val)
            ) / (1.0 + q_val)
            row["delta_chi_eff"] = float(d_ce)
            row["bias_ratio_chi_eff"] = float(abs(d_ce) / sigma_chieff) if sigma_chieff > 0 else float("nan")
        if np.isfinite(sigma_mc) and sigma_mc > 0:
            row["bias_ratio_M_chirp"] = float(abs(d_mc) / sigma_mc)
        rows.append(row)

    return {
        "detector": det_key,
        "detector_label": det_label,
        "total_mass": float(total_mass),
        "snr": float(snr),
        "f_low_hz": float(f_lo),
        "condition_number": float(cond),
        "sigma_chi_eff": float(sigma_chieff),
        "sigma_M_chirp": float(sigma_mc),
        "rows": rows,
    }


def plot_measurability_summary(
    mass_sweep: dict[str, list[dict]],
    bias_report: dict | None,
    path: str | Path,
    *,
    hm_comparison: list[dict] | None = None,
) -> None:
    """Publication-style figure summarising residual eccentricity measurability and spin bias."""
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError('plotting needs matplotlib: pip install "ecc-surrogate[plot]"') from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = 3 if hm_comparison else (2 if bias_report else 1)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.4))
    if ncols == 1:
        axes = [axes]

    colors = {"aligo": "#2c3e50", "aplus": "#1f77b4", "ce": "#e67e22", "et_d": "#27ae60"}
    ax0 = axes[0]
    for det, rows in mass_sweep.items():
        ms = [r["total_mass"] for r in rows]
        emin = [r["e_min_3sigma"] for r in rows]
        label = rows[0].get("detector_label", det) if rows else det
        ax0.semilogy(ms, emin, "o-", lw=1.8, color=colors.get(det, None), label=label)
    ax0.set_xlabel(r"Total mass $M_{\mathrm{tot}}\;[M_\odot]$")
    ax0.set_ylabel(r"$3\sigma$ minimum measurable $e_{\mathrm{ref}}$")
    ax0.set_title("Residual eccentricity threshold")
    ax0.grid(True, which="both", alpha=0.3)
    ax0.legend(fontsize=8, frameon=False)

    idx = 1
    if bias_report is not None:
        ax = axes[idx]
        idx += 1
        es = [r["e_ref"] for r in bias_report["rows"]]
        if "delta_chi_eff" in bias_report["rows"][0]:
            dce = [abs(r["delta_chi_eff"]) for r in bias_report["rows"]]
            ax.plot(es, dce, "o-", lw=1.8, color="#c0392b", label=r"$|\Delta \chi_{\mathrm{eff, sys}}|$")
            sig = bias_report["sigma_chi_eff"]
            snr0 = bias_report["snr"]
            ax.axhline(sig, ls="--", color="#2980b9", lw=1.3, label=rf"$1\sigma$ stat (SNR={snr0:g})")
            ax.axhline(sig * (snr0 / 50.0), ls=":", color="#27ae60", lw=1.3, label=r"$1\sigma$ stat (SNR=50)")
            ax.set_ylabel(r"Effective spin bias $|\Delta\chi_{\mathrm{eff}}|$")
            ax.set_title("Circular-template spin bias")
        else:
            dmc = [abs(r["delta_M_chirp_rel"]) for r in bias_report["rows"]]
            ax.plot(es, dmc, "o-", lw=1.8, color="#c0392b", label=r"$|\Delta \mathcal{M}_c| / \mathcal{M}_c$")
            ax.set_ylabel(r"Relative chirp-mass bias $|\Delta\mathcal{M}_c|/\mathcal{M}_c$")
            ax.set_title("Circular-template mass bias")
        ax.set_xlabel(r"Injected residual eccentricity $e_{\mathrm{ref}}$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=False)

    if hm_comparison:
        ax = axes[idx]
        iotas = [r["inclination_deg"] for r in hm_comparison]
        ax.plot(iotas, [r["sigma_e_22"] for r in hm_comparison], "s--", color="#7f8c8d", label="(2,2) only")
        ax.plot(iotas, [r["sigma_e_hm"] for r in hm_comparison], "o-", color="#8e44ad", label="(2,2)+(2,1)+(3,3)+(4,4)")
        ax.set_xlabel(r"Inclination $\iota$ [deg]")
        ax.set_ylabel(r"Marginalised $\sigma_e$")
        ax.set_title("Higher-mode degeneracy breaking")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
