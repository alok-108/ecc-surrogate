"""Waveform generators for the (2,2) mode of eccentric, aligned-spin binary black holes.

Two backends share one interface. Each returns a :class:`Waveform` with
``h22 = amp * exp(-1j * phase)`` in geometric units (total mass M = 1, time in M,
frequency as M*f).

``teob``
    TEOBResumS-Dalí through its Python module ``EOBRun_module``. This is the model
    the surrogate is meant to emulate. Build it from a ``*-Dali`` tag of
    https://github.com/teobresums/teobresums. The PyPI ``teobresums`` package is the
    quasi-circular GIOTTO branch and its wrapper does not read ``ecc`` or ``anomaly``.
    Building needs a C compiler and GSL, so run it on Linux, Colab or CI.

``toy``
    A leading-order eccentric inspiral in pure NumPy: Keplerian orbit, Peters (1964)
    orbit-averaged radiation reaction, Newtonian quadrupole (2,2) mode. It has no
    merger, no spins and no conservative PN corrections. Use it only to develop and
    test the surrogate pipeline on any machine; its numbers say nothing about physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from .modes import from_coorbital, mode_to_k, parse_modes, synthesize_polarizations, to_coorbital

MTSUN_SI = 4.925490947641267e-06  # G * Msun / c^3 in seconds

TEOB_INSTALL_HINT = (
    "EOBRun_module (TEOBResumS-Dali) is not importable. Build it from a Dali tag, e.g.\n"
    "  sudo apt-get install -y libgsl-dev\n"
    "  git clone --depth 1 --branch v1.1.2-Dali https://github.com/teobresums/teobresums.git\n"
    "  cd teobresums/Python && pip install .\n"
    "Do not use `pip install teobresums`: that is the quasi-circular GIOTTO branch."
)


@dataclass
class Waveform:
    """A single waveform: (2,2) mode ``h22 = amp * exp(-1j * phase)`` plus optional higher modes."""

    t: np.ndarray
    amp: np.ndarray
    phase: np.ndarray
    t_ref: float = 0.0  # alignment time: amplitude peak (teob) or end of inspiral (toy)
    params: dict = field(default_factory=dict)
    dyn: dict | None = None  # optional orbital variables on the same grid (toy: e, mean_anomaly)
    higher_modes: dict[tuple[int, int], np.ndarray] | None = None  # (l, m) -> complex h_{lm}(t)

    @property
    def h22(self) -> np.ndarray:
        return self.amp * np.exp(-1j * self.phase)

    @property
    def modes(self) -> tuple[tuple[int, int], ...]:
        if not self.higher_modes:
            return ((2, 2),)
        return ((2, 2),) + tuple(self.higher_modes.keys())

    def mode(self, l: int, m: int) -> np.ndarray:
        if (l, m) == (2, 2):
            return self.h22
        if self.higher_modes and (l, m) in self.higher_modes:
            return self.higher_modes[(l, m)]
        raise KeyError(f"mode ({l}, {m}) not present; available: {self.modes}")

    def all_modes(self) -> dict[tuple[int, int], np.ndarray]:
        out: dict[tuple[int, int], np.ndarray] = {(2, 2): self.h22}
        if self.higher_modes:
            out.update(self.higher_modes)
        return out

    def polarizations(self, inclination: float, phi_ref: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Synthesise ``(h_plus, h_cross)`` from all stored modes at ``(inclination, phi_ref)``."""
        return synthesize_polarizations(self.all_modes(), inclination, phi_ref)

    def resample(self, t_grid: np.ndarray) -> "Waveform":
        """Shift so ``t_ref`` sits at t = 0, set phase(0) = 0, interpolate onto ``t_grid``.

        Higher modes are interpolated in the co-orbital frame ``h_{lm} exp(+i (m/2) phi_22)``
        and rotated back with the shifted ``phi_22``, preserving exact relative mode phases
        and remaining smooth through zero amplitude (e.g. odd-m modes at equal mass/spin).
        """
        t_grid = np.asarray(t_grid, dtype=float)
        tt = self.t - self.t_ref
        if t_grid[0] < tt[0] - 1e-9 or t_grid[-1] > tt[-1] + 1e-9:
            raise ValueError(
                f"time grid [{t_grid[0]:.1f}, {t_grid[-1]:.1f}] M is outside the waveform "
                f"span [{tt[0]:.1f}, {tt[-1]:.1f}] M; lower f0 or shorten the window"
            )
        amp = CubicSpline(tt, self.amp)(t_grid)
        phase_spline = CubicSpline(tt, self.phase)
        phase = phase_spline(t_grid) - phase_spline(0.0)
        hm_out: dict[tuple[int, int], np.ndarray] | None = None
        if self.higher_modes:
            hm_out = {}
            for (l, m), h_lm in self.higher_modes.items():
                h_co = to_coorbital(h_lm, self.phase, m)
                re = CubicSpline(tt, h_co.real)(t_grid)
                im = CubicSpline(tt, h_co.imag)(t_grid)
                hm_out[(l, m)] = from_coorbital(re + 1j * im, phase, m)
        return Waveform(t_grid.copy(), amp, phase, 0.0, dict(self.params), higher_modes=hm_out)


# --------------------------------------------------------------------------- toy


def _eccentric_anomaly(mean_anomaly: np.ndarray, e: np.ndarray, iters: int = 30) -> np.ndarray:
    """Solve Kepler's equation l = u - e sin u for u (vectorised Newton iteration)."""
    u = mean_anomaly + e * np.sin(mean_anomaly)
    for _ in range(iters):
        u = u - (u - e * np.sin(u) - mean_anomaly) / (1.0 - e * np.cos(u))
    return u


def toy_newtonian(
    q: float,
    ecc: float,
    anomaly: float = np.pi,
    chi1: float = 0.0,
    chi2: float = 0.0,
    f0: float = 0.004,
    dt: float = 0.5,
    a_end: float = 6.0,
    modes=None,
) -> Waveform:
    """Leading-order eccentric inspiral (development backend, not physics).

    Parameters
    ----------
    q : mass ratio m1/m2 >= 1.
    ecc : eccentricity at the start of the evolution.
    anomaly : mean anomaly at the start (TEOBResumS uses a true anomaly instead).
    f0 : starting orbit-averaged (2,2) GW frequency, M*f = n/pi (n = Kepler mean motion).
    dt : output sampling in M.
    a_end : the evolution stops when the semi-major axis reaches this value (in M).
    """
    if chi1 != 0.0 or chi2 != 0.0:
        raise ValueError("the toy backend has no spins; fix chi1 = chi2 = 0")
    if q < 1.0:
        raise ValueError("q must be >= 1")
    if not 0.0 <= ecc < 0.8:
        raise ValueError("toy backend supports 0 <= ecc < 0.8")

    nu = q / (1.0 + q) ** 2
    a0 = (np.pi * f0) ** (-2.0 / 3.0)
    if a0 <= a_end:
        raise ValueError(f"f0={f0} starts inside a_end={a_end} M; lower f0")

    def rhs(_t, y):
        a, e, _l = y
        e2 = e * e
        da = -(64.0 / 5.0) * nu / a**3 * (1 + 73 / 24 * e2 + 37 / 96 * e2 * e2) / (1 - e2) ** 3.5
        de = -(304.0 / 15.0) * nu * e / a**4 * (1 + 121 / 304 * e2) / (1 - e2) ** 2.5
        return [da, de, a**-1.5]

    def reached_end(_t, y):
        return y[0] - a_end

    reached_end.terminal = True
    reached_end.direction = -1

    t_max = 2.0 * (5.0 / 256.0) * a0**4 / nu  # well above the circular Peters time
    sol = solve_ivp(
        rhs, (0.0, t_max), [a0, ecc, anomaly], method="DOP853",
        rtol=1e-11, atol=1e-12, dense_output=True, events=reached_end,
    )
    if sol.status != 1:
        raise RuntimeError(f"toy evolution did not reach a_end ({sol.message})")
    t_end = float(sol.t_events[0][0])

    t = np.linspace(0.0, t_end, int(np.ceil(t_end / dt)) + 1)
    a, e, mean_anom = sol.sol(t)
    e = np.clip(e, 0.0, None)

    u = _eccentric_anomaly(mean_anom, e)
    one_m = 1.0 - e * np.cos(u)
    n = a**-1.5
    r = a * one_m
    rdot = a * e * np.sin(u) * n / one_m
    true_anom = 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(u / 2), np.sqrt(1 - e) * np.cos(u / 2))
    orb_phase = mean_anom + np.angle(np.exp(1j * (true_anom - mean_anom)))  # continuous
    orb_freq = n * np.sqrt(1 - e * e) / one_m**2

    # Newtonian (2,2) mode for a planar orbit:
    # h22 = -4 sqrt(pi/5) nu e^{-2i Phi} [1/r + r^2 Phidot^2 - rdot^2 + 2i r rdot Phidot]
    c = 1.0 / r + (r * orb_freq) ** 2 - rdot**2 + 2j * r * rdot * orb_freq
    amp = 4.0 * np.sqrt(np.pi / 5.0) * nu * np.abs(c)
    phase = 2.0 * orb_phase - np.unwrap(np.angle(c))

    mode_list = parse_modes(modes)
    hm: dict[tuple[int, int], np.ndarray] | None = None
    if len(mode_list) > 1:
        # Synthetic eccentric higher modes for pipeline development/testing only (not PN-accurate):
        # odd-m modes carry the antisymmetric mass-ratio factor delta = (q - 1)/(q + 1) so they
        # vanish smoothly at q = 1, exercising co-orbital zero-crossing interpolation.
        delta = (q - 1.0) / (q + 1.0)
        v = r ** (-0.5)
        hm = {}
        for l, m in mode_list:
            if (l, m) == (2, 2):
                continue
            c_lm = 1.0 / r + (r * orb_freq) ** 2 - rdot**2 + 1j * m * r * rdot * orb_freq
            if (l, m) == (2, 1):
                scale = -1j * (4.0 / 3.0) * np.sqrt(np.pi / 5.0) * nu * delta * v
            elif (l, m) == (3, 3):
                scale = -3.0 * np.sqrt(15.0 * np.pi / 14.0) * nu * delta * v
            elif (l, m) == (4, 4):
                scale = -4.0 * np.sqrt(np.pi / 7.0) * nu * (1.0 - 3.0 * nu) * (v**2)
            else:
                sym = delta if (m % 2 == 1) else (1.0 - 2.0 * nu)
                scale = -2.0 * nu * sym * (v ** max(1, l - 2))
            hm[(l, m)] = scale * c_lm * np.exp(-1j * m * orb_phase)

    params = dict(q=q, ecc=ecc, anomaly=anomaly, chi1=chi1, chi2=chi2, f0=f0)
    dyn = {"e": e, "mean_anomaly": mean_anom, "a": a}
    return Waveform(t, amp, phase, t_ref=t_end, params=params, dyn=dyn, higher_modes=hm)


# -------------------------------------------------------------------------- teob


def teob_available() -> bool:
    try:
        import EOBRun_module  # noqa: F401
    except ImportError:
        return False
    return True


def _refine_peak(t: np.ndarray, amp: np.ndarray, half_width: int = 4) -> float:
    """Sub-sample time of the amplitude maximum (root of a local cubic spline's derivative).

    Alignment errors become phase noise across the training set, so the peak is located from
    9 samples instead of a 3-point parabola.
    """
    i = int(np.argmax(amp))
    lo, hi = max(0, i - half_width), min(len(t), i + half_width + 1)
    if hi - lo < 4:
        return float(t[i])
    spline = CubicSpline(t[lo:hi], amp[lo:hi])
    roots = spline.derivative().roots(extrapolate=False)
    if len(roots) == 0:
        return float(t[i])
    return float(roots[np.argmax(spline(roots))])


def teob_dali(
    q: float,
    ecc: float,
    anomaly: float = np.pi,
    chi1: float = 0.0,
    chi2: float = 0.0,
    f0: float = 0.004,
    ecc_freq: int = 3,
    extra_pars: dict | None = None,
    modes=None,
) -> Waveform:
    """Multipoles from TEOBResumS-Dalí in geometric units, aligned at the (2,2) amplitude peak.

    Parameters follow the TEOBResumS Python interface (Dali branch): ``anomaly`` is the
    true anomaly at the start (TEOBResumS default pi), ``f0`` is the starting M*f_GW, and
    ``ecc_freq`` says where ``f0`` is measured: 0 periastron, 1 average, 2 apastron,
    3 orbit-averaged (the TEOBResumS default). ``modes`` selects which ``(l, m)`` multipoles
    to compute in a single EOB evolution (always including ``(2, 2)``).
    """
    try:
        import EOBRun_module
    except ImportError as exc:
        raise ImportError(TEOB_INSTALL_HINT) from exc

    mode_list = parse_modes(modes)
    use_mode_lm = [mode_to_k(l, m) for l, m in mode_list]

    pars = {
        "M": 1.0,
        "q": float(q),
        "chi1": float(chi1),
        "chi2": float(chi2),
        "LambdaAl2": 0.0,
        "LambdaBl2": 0.0,
        "ecc": float(ecc),
        "anomaly": float(anomaly),
        "ecc_freq": int(ecc_freq),
        "domain": 0,
        "use_geometric_units": "yes",
        "initial_frequency": float(f0),
        "interp_uniform_grid": "no",
        "use_mode_lm": use_mode_lm,  # k=1 is (2,2); see eccsur.modes.mode_to_k
        "arg_out": "yes",
    }
    if extra_pars:
        pars.update(extra_pars)

    t, _hp, _hc, hlm, _dyn = EOBRun_module.EOBRunPy(pars)
    t = np.asarray(t, dtype=float)
    amp = np.asarray(hlm["1"][0], dtype=float)
    phase = np.asarray(hlm["1"][1], dtype=float)

    keep = np.concatenate([[True], np.diff(t) > 0])  # splines need strictly increasing t
    t, amp, phase = t[keep], amp[keep], phase[keep]

    hm: dict[tuple[int, int], np.ndarray] | None = None
    if len(mode_list) > 1:
        hm = {}
        for l, m in mode_list:
            if (l, m) == (2, 2):
                continue
            k_str = str(mode_to_k(l, m))
            a_lm = np.asarray(hlm[k_str][0], dtype=float)[keep]
            p_lm = np.asarray(hlm[k_str][1], dtype=float)[keep]
            # Odd-m modes vanish identically at equal mass/spin; guard against NaN phase at amp==0.
            hm[(l, m)] = np.where(a_lm == 0.0, 0.0 + 0.0j, a_lm * np.exp(-1j * np.nan_to_num(p_lm)))

    params = dict(q=q, ecc=ecc, anomaly=anomaly, chi1=chi1, chi2=chi2, f0=f0, ecc_freq=ecc_freq)
    return Waveform(t, amp, phase, t_ref=_refine_peak(t, amp), params=params, higher_modes=hm)


def count_amplitude_bumps(wf: Waveform, frac: float = 0.5) -> int:
    """Local maxima of |h22| in the first ``frac`` of the waveform.

    A quasi-circular inspiral has a monotonic amplitude (about 0 bumps); an eccentric one
    has one bump per periastron passage.
    """
    a = wf.amp[: max(3, int(frac * len(wf.amp)))]
    return int(np.sum((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:])))


def check_eccentric_support(f0: float = 0.004) -> None:
    """Fail loudly if the installed TEOBResumS ignores eccentricity (GIOTTO build)."""
    circ = teob_dali(q=1.0, ecc=0.0, f0=f0)
    ecc = teob_dali(q=1.0, ecc=0.2, f0=f0)
    if count_amplitude_bumps(ecc) <= count_amplitude_bumps(circ) + 3:
        raise RuntimeError(
            "TEOBResumS returned no eccentric modulation for ecc=0.2. This looks like the "
            "quasi-circular GIOTTO build.\n" + TEOB_INSTALL_HINT
        )


# ----------------------------------------------------------------------- seobnr


SEOBNR_INSTALL_HINT = (
    "pyseobnr (SEOBNRv5EHM) is not importable. It needs lalsuite, so use Linux/macOS, e.g.\n"
    "  micromamba create -n eob -c conda-forge python=3.11 pyseobnr\n"
    "or `pip install pyseobnr` where lalsuite wheels exist."
)


def seobnr_available() -> bool:
    try:
        import pyseobnr  # noqa: F401
    except ImportError:
        return False
    return True


def _parse_seobnr_key(k) -> tuple[int, int]:
    if isinstance(k, tuple):
        return int(k[0]), int(k[1])
    ls, ms = str(k).split(",")
    return int(ls), int(ms)


def standardize_modes(t: np.ndarray, modes: dict[tuple[int, int], np.ndarray], nu: float = 1.0,
                      params: dict | None = None, phase0_center: float | None = None) -> Waveform:
    """Build a :class:`Waveform` from complex inertial multipoles of any sign convention.

    Divides every mode by ``nu`` (TEOB ``h_lm / nu`` geometric convention), conjugates all
    modes if ``h22`` rotates as ``A exp(+i phi)`` so that ``h22 = amp exp(-i phase)`` with
    increasing ``phase``, drops non-increasing time samples and aligns at the (2,2) peak.

    ``phase0_center`` fixes the 2 pi branch of the unwrapped (2,2) phase: its first sample is
    placed in ``[phase0_center - pi, phase0_center + pi)``. The branch matters because odd-m
    modes enter the co-orbital frame through ``exp(i m phase / 2)``: a model whose initial
    ``arg h22`` sits near the branch cut would otherwise hand neighbouring training points
    odd modes of opposite sign.
    """
    t = np.asarray(t, dtype=float)
    keep = np.concatenate([[True], np.diff(t) > 0])
    t = t[keep]
    h22 = np.asarray(modes[(2, 2)], dtype=np.complex128)[keep] / nu
    conj = np.unwrap(np.angle(h22))[-1] > np.unwrap(np.angle(h22))[0]
    if conj:
        h22 = np.conj(h22)
    amp = np.abs(h22)
    phase = -np.unwrap(np.angle(h22))
    if phase0_center is not None:
        phase -= 2.0 * np.pi * np.floor((phase[0] - phase0_center + np.pi) / (2.0 * np.pi))
    hm: dict[tuple[int, int], np.ndarray] | None = None
    others = [lm for lm in modes if lm != (2, 2)]
    if others:
        hm = {}
        for lm in others:
            h = np.asarray(modes[lm], dtype=np.complex128)[keep] / nu
            hm[lm] = np.conj(h) if conj else h
    return Waveform(t, amp, phase, t_ref=_refine_peak(t, amp), params=dict(params or {}), higher_modes=hm)


def seobnrv5ehm(
    q: float,
    ecc: float,
    anomaly: float = np.pi,
    chi1: float = 0.0,
    chi2: float = 0.0,
    f0: float = 0.004,
    modes=None,
    settings: dict | None = None,
) -> Waveform:
    """Multipoles from SEOBNRv5EHM (``pyseobnr``) in the same conventions as :func:`teob_dali`.

    ``f0`` is the starting (2,2) frequency ``M f_GW`` (orbital ``omega_start = pi f0``);
    ``ecc`` and ``anomaly`` are SEOBNRv5EHM's initial eccentricity and relativistic anomaly
    there. These inputs only seed the waveform: like the TEOB backend, training sets are
    relabelled by the standardised ``(e_gw, l_gw)`` measured at a fixed time before merger
    (``generate_set(..., reference=...)``), so both models share one label definition.

    Output follows the TEOB geometric convention ``h_lm / nu``, ``h22 = amp exp(-i phase)``
    with increasing ``phase``, aligned at the (2,2) peak, so the Bilby plugin's physical
    scaling ``(G M nu / c^2 D_L) h`` applies unchanged.
    """
    try:
        from pyseobnr.generate_waveform import generate_modes_opt
    except ImportError as exc:
        raise ImportError(SEOBNR_INSTALL_HINT) from exc

    mode_list = parse_modes(modes)
    kwargs = {"eccentricity": float(ecc), "rel_anomaly": float(anomaly), "approximant": "SEOBNRv5EHM"}
    if settings:
        kwargs["settings"] = dict(settings)
    t, raw = generate_modes_opt(
        float(q), [0.0, 0.0, float(chi1)], [0.0, 0.0, float(chi2)], float(np.pi * f0), **kwargs
    )
    parsed = {_parse_seobnr_key(k): v for k, v in raw.items()}
    missing = [lm for lm in mode_list if lm not in parsed]
    if missing:
        raise KeyError(f"SEOBNRv5EHM did not return modes {missing}; available {sorted(parsed)}")
    nu = float(q) / (1.0 + float(q)) ** 2
    params = dict(q=q, ecc=ecc, anomaly=anomaly, chi1=chi1, chi2=chi2, f0=f0)
    # SEOBNRv5EHM starts every waveform with arg h22 ~ +-pi (orbital phase fixed by its initial
    # conditions), i.e. on the branch cut: centre the branch on pi so odd modes keep one sign.
    return standardize_modes(t, {lm: parsed[lm] for lm in mode_list}, nu, params, phase0_center=np.pi)


GENERATORS = {"toy": toy_newtonian, "teob": teob_dali, "seobnr": seobnrv5ehm}


def generate(backend: str, **params) -> Waveform:
    try:
        fn = GENERATORS[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}; choose from {sorted(GENERATORS)}") from None
    return fn(**params)
