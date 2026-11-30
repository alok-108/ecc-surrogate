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
    Fine for development. For results you plan to quote, load the official PSD file.
    """
    x = np.asarray(f, dtype=float) / 215.0
    return 1e-49 * (x**-4.14 - 5.0 * x**-2 + 111.0 * (1 - x**2 + 0.5 * x**4) / (1 + 0.5 * x**2))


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
    w = np.zeros(n)
    w[band] = 1.0 / psd(f[band])
    corr = np.fft.ifft(a * np.conj(b) * w) * n
    norm = np.sqrt(np.sum(np.abs(a) ** 2 * w) * np.sum(np.abs(b) ** 2 * w))
    return float(1.0 - np.max(np.abs(corr)) / norm)
