"""Accuracy measures for comparing a surrogate waveform with the model it emulates."""

from __future__ import annotations

import numpy as np

from .generators import MTSUN_SI


def _next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def _taper_start(h: np.ndarray, n: int) -> np.ndarray:
    """Half-Hann window over the first ``n`` samples to soften the abrupt start."""
    if n <= 1:
        return h
    w = np.ones(len(h))
    w[:n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / n))
    return h * w


def l2_error(h_true: np.ndarray, h_model: np.ndarray) -> float:
    """0.5 * ||h_true - h_model||^2 / ||h_true||^2, with no time or phase optimisation."""
    return 0.5 * float(np.sum(np.abs(h_true - h_model) ** 2) / np.sum(np.abs(h_true) ** 2))


def mismatch_white(h1: np.ndarray, h2: np.ndarray) -> float:
    """1 - overlap in white noise, maximised over a time shift (whole samples) and a phase."""
    n = _next_pow2(2 * len(h1))
    corr = np.fft.ifft(np.fft.fft(h1, n) * np.conj(np.fft.fft(h2, n)))
    norm = np.sqrt(np.sum(np.abs(h1) ** 2) * np.sum(np.abs(h2) ** 2))
    return float(1.0 - np.max(np.abs(corr)) / norm)


def aligo_psd_analytic(f: np.ndarray) -> np.ndarray:
    """Analytic fit to the Advanced LIGO zero-detuned high-power design PSD (1/Hz).

    S(f) = 1e-49 [x^-4.14 - 5 x^-2 + 111 (1 - x^2 + x^4/2) / (1 + x^2/2)], x = f / 215 Hz.
    """
    x = np.asarray(f, dtype=float) / 215.0
    return 1e-49 * (x**-4.14 - 5.0 * x**-2 + 111.0 * (1 - x**2 + 0.5 * x**4) / (1 + 0.5 * x**2))


# Official broadband ASD reference tables (log-log interpolated) sampled from public LVK / ET / CE
# curves distributed with Bilby (LIGO-T1500293 for A+, ET-0000A-18 for ET-D, LIGO-P1600143 for CE).
_APLUS_F = np.array([
    5.0, 5.7671, 6.6519, 7.6724, 8.8495, 10.2072, 11.7731, 13.5794, 15.6627, 18.0656,
    20.8372, 24.0341, 27.7213, 31.9743, 36.8798, 42.5378, 49.0639, 56.5913, 65.2734, 75.2876,
    86.8381, 100.1607, 115.5273, 133.2513, 153.6946, 177.2742, 204.4714, 235.8411, 272.0236, 313.7571,
    361.8934, 417.4146, 481.4538, 555.3179, 640.5141, 738.781, 852.1239, 982.8557, 1133.6442, 1307.5665,
    1508.1718, 1739.5537, 2006.4339, 2314.2585, 2669.3092, 3078.8314, 3551.182, 4096.0,
])
_APLUS_ASD = np.array([
    1.9995e-20, 4.0153e-21, 9.3350e-22, 2.8965e-22, 1.9287e-22, 1.8035e-22, 5.3534e-23, 3.2298e-23,
    2.1668e-23, 1.5329e-23, 1.1221e-23, 8.4367e-24, 6.5001e-24, 5.1333e-24, 4.1608e-24, 3.4652e-24,
    2.9645e-24, 2.6010e-24, 2.3337e-24, 2.1343e-24, 1.9827e-24, 1.8651e-24, 1.7721e-24, 1.6976e-24,
    1.6383e-24, 1.5926e-24, 1.5600e-24, 1.5411e-24, 1.5373e-24, 1.5506e-24, 1.5836e-24, 1.6396e-24,
    1.7229e-24, 1.8351e-24, 1.9827e-24, 2.1694e-24, 2.4001e-24, 2.6802e-24, 3.0153e-24, 3.4128e-24,
    3.8808e-24, 4.4287e-24, 5.0677e-24, 5.8107e-24, 6.6727e-24, 7.6714e-24, 8.8268e-24, 1.0163e-23,
])

_ETD_F = np.array([
    2.0, 2.3523, 2.7665, 3.2538, 3.8269, 4.5009, 5.2936, 6.226, 7.3225, 8.6122,
    10.129, 11.913, 14.0112, 16.479, 19.3813, 22.7949, 26.8097, 31.5315, 37.0851, 43.6167,
    51.2987, 60.3338, 70.9601, 83.458, 98.1571, 115.4452, 135.778, 159.6921, 187.818, 220.8976,
    259.8034, 305.5615, 359.3789, 422.6748, 497.1188, 584.6743, 687.6506, 808.7637, 951.208, 1118.7404,
    1315.7796, 1547.5225, 1820.0814, 2140.6449, 2517.668, 2961.0947, 3482.6202, 4096.0,
])
_ETD_ASD = np.array([
    1.0818e-22, 5.6653e-23, 3.0163e-23, 1.6339e-23, 9.0322e-24, 5.1005e-24, 2.9427e-24, 1.7679e-24,
    1.2679e-24, 1.1590e-24, 1.1610e-24, 1.1723e-24, 1.1504e-24, 1.0779e-24, 9.6299e-25, 8.4616e-25,
    8.4371e-25, 9.2299e-25, 8.5428e-25, 7.0122e-25, 5.8318e-25, 5.0746e-25, 4.5799e-25, 4.2294e-25,
    3.9603e-25, 3.7426e-25, 3.5632e-25, 3.4174e-25, 3.3048e-25, 3.2281e-25, 3.1923e-25, 3.2046e-25,
    3.2741e-25, 3.5889e-25, 3.6267e-25, 3.9340e-25, 4.3455e-25, 4.8748e-25, 5.5371e-25, 6.3504e-25,
    7.3361e-25, 8.5198e-25, 9.9333e-25, 1.1616e-24, 1.3610e-24, 1.5966e-24, 1.8747e-24, 2.2028e-24,
])

_CE_F = _APLUS_F
_CE_ASD = np.array([
    1.1680e-22, 2.3125e-23, 5.5283e-24, 1.8297e-24, 1.0199e-24, 6.9304e-25, 4.6585e-25, 3.2921e-25,
    2.5788e-25, 2.1998e-25, 1.9865e-25, 1.8584e-25, 1.7762e-25, 1.7201e-25, 1.6801e-25, 1.6506e-25,
    1.6286e-25, 1.6123e-25, 1.6006e-25, 1.5930e-25, 1.5891e-25, 1.5890e-25, 1.5931e-25, 1.6019e-25,
    1.6165e-25, 1.6379e-25, 1.6681e-25, 1.7118e-25, 1.7636e-25, 1.8349e-25, 1.9270e-25, 2.0443e-25,
    2.1922e-25, 2.3763e-25, 2.6035e-25, 2.8815e-25, 3.2193e-25, 3.6279e-25, 4.1211e-25, 4.7173e-25,
    5.4413e-25, 6.3302e-25, 7.4432e-25, 8.8896e-25, 1.0928e-24, 1.4492e-24, 2.8993e-24, 1.6227e-24,
])


def _interp_psd(f: np.ndarray, f_ref: np.ndarray, asd_ref: np.ndarray) -> np.ndarray:
    f_arr = np.asarray(f, dtype=float)
    f_clip = np.clip(f_arr, f_ref[0], f_ref[-1])
    asd = np.exp(np.interp(np.log(f_clip), np.log(f_ref), np.log(asd_ref)))
    return asd**2


def aplus_psd(f: np.ndarray) -> np.ndarray:
    """LIGO A+ / LIGO-India O5 design PSD (1/Hz), from LIGO-T1500293."""
    return _interp_psd(f, _APLUS_F, _APLUS_ASD)


def et_d_psd(f: np.ndarray) -> np.ndarray:
    """Einstein Telescope ET-D xylophone PSD (1/Hz), from ET-0000A-18 (Hild et al. 2011)."""
    return _interp_psd(f, _ETD_F, _ETD_ASD)


def ce_psd(f: np.ndarray) -> np.ndarray:
    """Cosmic Explorer 40 km design PSD (1/Hz), from LIGO-P1600143."""
    return _interp_psd(f, _CE_F, _CE_ASD)


DETECTORS: dict[str, tuple] = {
    "aligo": (aligo_psd_analytic, 20.0, "aLIGO Design"),
    "aplus": (aplus_psd, 10.0, "LIGO A+ / LIGO-India"),
    "ce": (ce_psd, 5.0, "Cosmic Explorer (40 km)"),
    "et_d": (et_d_psd, 5.0, "Einstein Telescope (ET-D)"),
}


def get_psd(psd):
    """Resolve a detector name ('aligo', 'aplus', 'ce', 'et_d') or callable into a PSD function."""
    if callable(psd):
        return psd
    key = str(psd).lower().replace("-", "_").replace("+", "plus")
    if key not in DETECTORS:
        raise ValueError(f"unknown detector {psd!r}; choose from {sorted(DETECTORS)}")
    return DETECTORS[key][0]


def start_frequency_hz(phase: np.ndarray, t: np.ndarray, total_mass: float, n_avg: int = 50) -> float:
    """Mean (2,2) GW frequency over the first ``n_avg`` samples, in Hz at ``total_mass`` Msun."""
    n_avg = min(n_avg, len(t) - 1)
    mf = abs(phase[n_avg] - phase[0]) / (t[n_avg] - t[0]) / (2.0 * np.pi)
    return float(mf / (total_mass * MTSUN_SI))


def mismatch_psd(h1: np.ndarray, h2: np.ndarray, dt: float, total_mass: float,
                 f_low: float = 20.0, f_high: float | None = None,
                 psd=aligo_psd_analytic, taper: int | None = None) -> float:
    """1 - overlap weighted by a detector PSD, maximised over time shift and phase.

    ``h1``, ``h2`` are complex (2,2) modes sampled every ``dt`` (units of M). They are
    scaled to ``total_mass`` (solar masses). Both get the same start taper, by default
    the first 2% of samples.
    """
    if taper is None:
        taper = max(1, len(h1) // 50)
    h1, h2 = _taper_start(h1, taper), _taper_start(h2, taper)
    dt_s = dt * total_mass * MTSUN_SI
    n = _next_pow2(2 * len(h1))
    a, b = np.fft.fft(h1, n), np.fft.fft(h2, n)
    f = np.abs(np.fft.fftfreq(n, dt_s))
    band = f >= f_low
    if f_high is not None:
        band &= f <= f_high
    psd_fn = get_psd(psd)
    w = np.zeros(n)
    w[band] = 1.0 / psd_fn(f[band])
    corr = np.fft.ifft(a * np.conj(b) * w) * n
    norm = np.sqrt(np.sum(np.abs(a) ** 2 * w) * np.sum(np.abs(b) ** 2 * w))
    return float(1.0 - np.max(np.abs(corr)) / norm)


def mismatch_real_psd(h1: np.ndarray, h2: np.ndarray, dt: float, total_mass: float,
                      f_low: float = 20.0, f_high: float | None = None,
                      psd=aligo_psd_analytic, taper: int | None = None) -> float:
    """1 - overlap for real detector strains ``h1, h2``, maximised over time shift only.

    Useful for multi-mode polarisations ``h_+(iota, phi_0)`` where an arbitrary global
    phase shift is unphysical.
    """
    if taper is None:
        taper = max(1, len(h1) // 50)
    h1 = _taper_start(np.asarray(h1, dtype=float), taper)
    h2 = _taper_start(np.asarray(h2, dtype=float), taper)
    dt_s = dt * total_mass * MTSUN_SI
    n = _next_pow2(2 * len(h1))
    a, b = np.fft.rfft(h1, n), np.fft.rfft(h2, n)
    f = np.fft.rfftfreq(n, dt_s)
    band = f >= f_low
    if f_high is not None:
        band &= f <= f_high
    psd_fn = get_psd(psd)
    w = np.zeros(len(f))
    w[band] = 1.0 / psd_fn(f[band])
    # irfft of a * conj(b) * w computes Re sum_k a_k b_k^* w_k exp(+i 2pi k lag / n).
    # Account for positive+negative frequency folding: factor 2 on interior bins (0 < k < n/2).
    fold = np.full(len(f), 2.0)
    fold[0] = 1.0
    if n % 2 == 0:
        fold[-1] = 1.0
    wf = w * fold
    # Cross-correlation via full FFT (real-valued -> irfft matches Re(ifft)).
    # For real signals, Re[sum_{k=0}^{n-1} A_k B_k^* W_k e^{i 2pi k lag / n}] = n * irfft(a * conj(b) * w, n)
    # when W is symmetric and DC/Nyquist are excluded (f_low > 0).
    corr = np.fft.irfft(a * np.conj(b) * w, n) * n
    norm = np.sqrt(np.sum(np.abs(a) ** 2 * wf) * np.sum(np.abs(b) ** 2 * wf))
    if norm == 0.0:
        return 0.0
    return float(1.0 - np.max(corr) / norm)
