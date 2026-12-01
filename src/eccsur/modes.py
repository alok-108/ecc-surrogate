"""Spin-weighted spherical harmonics, TEOBResumS mode indices, and co-orbital decomposition.

Conventions match TEOBResumS (v1.1.2-Dali, ``C/src/TEOBResumSWaveform.c`` and
``C/src/SpecialFuns.c``) and ``LALSimSphHarmMode.c``:

- Individual multipoles use ``h_{lm}(t) = A_{lm}(t) exp(-i phi_{lm}(t))``.
- For non-precessing (aligned-spin) planar binaries, equatorial reflection symmetry gives
  ``h_{l,-m}(t) = (-1)^l conj(h_{lm}(t))``.
- Polarizations follow ``h_+ - i h_x = sum_{l, m} {}_{-2}Y_{lm}(iota, phi_ref) h_{lm}(t)``.
- Co-orbital higher modes remove the rapid orbital winding via
  ``h^{co}_{lm}(t) = h_{lm}(t) exp(+i (m / 2) phi_{22}(t))``,
  which varies on the slow secular/radial timescale and passes smoothly through zero
  for odd-``m`` modes when ``q = 1, chi1 = chi2`` (no phase discontinuity).
"""

from __future__ import annotations

from math import factorial
from typing import Iterable

import numpy as np

DEFAULT_MODES: tuple[tuple[int, int], ...] = ((2, 2),)
STANDARD_HIGHER_MODES: tuple[tuple[int, int], ...] = ((2, 2), (2, 1), (3, 3), (4, 4))


def mode_to_k(l: int, m: int) -> int:
    """Linear TEOBResumS mode index ``k`` for ``(l, m)`` with ``2 <= l <= 8``, ``1 <= m <= l``.

    Matches ``KINDEX[l][m]`` in ``TEOBResumS.c``: (2,1)->0, (2,2)->1, (3,1)->2, (3,2)->3,
    (3,3)->4, (4,4)->8, etc.
    """
    l, m = int(l), int(m)
    if not (2 <= l <= 8 and 1 <= m <= l):
        raise ValueError(f"unsupported mode ({l}, {m}); need 2 <= l <= 8 and 1 <= m <= l")
    return l * (l - 1) // 2 + m - 2


def k_to_mode(k: int) -> tuple[int, int]:
    """Inverse of :func:`mode_to_k` for ``0 <= k < 35``."""
    k = int(k)
    if not 0 <= k < 35:
        raise ValueError(f"mode index k={k} out of range [0, 34]")
    for l in range(2, 9):
        start = l * (l - 1) // 2 - 1
        if k < start + l:
            return l, k - start + 1
    raise ValueError(f"mode index k={k} out of range")


def mode_key(l: int, m: int) -> str:
    return f"{int(l)}{int(m)}"


def parse_modes(modes: str | Iterable[tuple[int, int]] | None) -> tuple[tuple[int, int], ...]:
    """Normalise a mode specification into a tuple of ``(l, m)`` pairs with ``(2, 2)`` first."""
    if modes is None:
        return DEFAULT_MODES
    raw: list[tuple[int, int]] = []
    if isinstance(modes, str):
        tokens = [tok for tok in modes.replace(";", ",").replace(" ", ",").split(",") if tok]
        for tok in tokens:
            if ":" in tok:
                ls, ms = tok.split(":", 1)
                raw.append((int(ls), int(ms)))
            elif len(tok) == 2 and tok.isdigit():
                raw.append((int(tok[0]), int(tok[1])))
            else:
                raise ValueError(f"cannot parse mode {tok!r}; use e.g. '22,21,33,44'")
    else:
        for item in modes:
            if isinstance(item, str):
                raw.extend(parse_modes(item))
            else:
                l, m = item
                raw.append((int(l), int(m)))

    out: list[tuple[int, int]] = [(2, 2)]
    for l, m in raw:
        mode_to_k(l, m)  # validate bounds
        if (l, m) not in out:
            out.append((l, m))
    return tuple(out)


def wigner_d(l: int, m: int, s: int, theta: float | np.ndarray) -> np.ndarray:
    """Wigner small-d matrix ``d^l_{m, s}(theta)`` following Ajith et al. (2007) Eq. (II.8)."""
    if l < 0 or abs(m) > l or abs(s) > l:
        raise ValueError(f"invalid Wigner-d indices (l={l}, m={m}, s={s})")
    theta_arr = np.asarray(theta, dtype=float)
    ct = np.cos(0.5 * theta_arr)
    st = np.sin(0.5 * theta_arr)
    norm = np.sqrt(factorial(l + m) * factorial(l - m) * factorial(l + s) * factorial(l - s))
    k_lo = max(0, m - s)
    k_hi = min(l + m, l - s)
    total = np.zeros_like(theta_arr, dtype=float)
    for k in range(k_lo, k_hi + 1):
        denom = factorial(k) * factorial(l + m - k) * factorial(l - s - k) * factorial(s - m + k)
        c_pow = 2 * l + m - s - 2 * k
        s_pow = 2 * k + s - m
        term = ((-1.0) ** k / denom) * (ct**c_pow) * (st**s_pow)
        total = total + term
    return norm * total


def spin_weighted_ylm(
    s: int,
    l: int,
    m: int,
    inclination: float | np.ndarray,
    phi: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Spin-weighted spherical harmonic ``{}_s Y_{lm}(inclination, phi)``.

    Matches ``spinsphericalharm`` in TEOBResumS ``C/src/SpecialFuns.c`` (Ajith et al. 2007,
    arXiv:0709.0093, Eq. II.7).
    """
    pref = ((-1.0) ** (-s)) * np.sqrt((2.0 * l + 1.0) / (4.0 * np.pi))
    d = wigner_d(l, m, -s, inclination)
    phi_arr = np.asarray(phi, dtype=float)
    return pref * d * np.exp(1j * m * phi_arr)


def to_coorbital(h_lm: np.ndarray, phase22: np.ndarray, m: int) -> np.ndarray:
    """Transform ``h_{lm}`` into the co-orbital frame using the (2,2) phase ``phi_{22}``."""
    return np.asarray(h_lm, dtype=np.complex128) * np.exp(1j * (0.5 * m) * phase22)


def from_coorbital(h_co: np.ndarray, phase22: np.ndarray, m: int) -> np.ndarray:
    """Inverse of :func:`to_coorbital`."""
    return np.asarray(h_co, dtype=np.complex128) * np.exp(-1j * (0.5 * m) * phase22)


def synthesize_polarizations(
    modes_dict: dict[tuple[int, int], np.ndarray],
    inclination: float,
    phi_ref: float = 0.0,
    include_negative_m: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesise ``(h_plus, h_cross)`` from positive-``m`` multipoles of an aligned-spin binary.

    Uses ``h_+ - i h_x = sum_{l, m > 0} [ {}_{-2}Y_{lm}(iota, phi_ref) h_{lm}
    + (-1)^l {}_{-2}Y_{l,-m}(iota, phi_ref) h_{lm}^* ]``.
    Note: TEOBResumS ``EOBRunPy`` passes ``phi = pi/2 - coalescence_angle`` into its
    internal ``compute_hpc`` sum (matching LAL convention).
    """
    if not modes_dict:
        raise ValueError("modes_dict must contain at least one mode")
    sample = next(iter(modes_dict.values()))
    strain = np.zeros_like(sample, dtype=np.complex128)
    for (l, m), h_lm in modes_dict.items():
        if m <= 0:
            raise ValueError(f"expected positive-m mode, got ({l}, {m})")
        ylm = spin_weighted_ylm(-2, l, m, inclination, phi_ref)
        strain = strain + ylm * h_lm
        if include_negative_m:
            ylm_neg = spin_weighted_ylm(-2, l, -m, inclination, phi_ref)
            strain = strain + ((-1) ** l) * ylm_neg * np.conj(h_lm)
    return strain.real, -strain.imag
