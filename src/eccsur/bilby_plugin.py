"""Drop-in Bilby time-domain and frequency-domain source-model adapters for ``eccsur``.

Allows any :class:`~eccsur.surrogate.Surrogate` (2,2-only or multi-mode) to be plugged
directly into ``bilby.gw.WaveformGenerator`` — including standard
``GravitationalWaveTransient`` and ``RelativeBinningGravitationalWaveTransient`` — without
requiring Bilby as a mandatory dependency of ``eccsur``.

Physical strain scaling
-----------------------
The surrogate produces dimensionless geometric multipoles ``(r / M) h_{lm}(t / M)`` where
``t = 0`` is the (2,2) amplitude peak. For a binary of total mass ``M = mass_1 + mass_2``
(in Msun) at luminosity distance ``D_L`` (in Mpc), the physical strain is:

    h_phys(t) = (G M / (c^2 D_L)) * h_geom(t / (M * MTSUN_SI)),

where ``G Msun / c^2 = 1476.625038 m`` and ``1 Mpc = 3.0856775814913673e22 m``.

Parameter mapping
-----------------
- ``mass_1, mass_2`` (Msun): converted to ``M_tot = m1 + m2`` and ``q = max(m1, m2) / min(m1, m2)``.
  If ``mass_2 > mass_1``, ``a_1`` and ``a_2`` are swapped consistently so ``chi1`` belongs to
  the heavier black hole.
- ``a_1, a_2`` (or ``chi_1, chi_2``): aligned spins mapped to ``chi1, chi2``.
- ``eccentricity``, ``mean_anomaly``: mapped to ``ecc, anomaly`` at ``t_ref``.
- ``theta_jn``, ``phase``: inclination and azimuthal reference phase passed to
  :func:`~eccsur.modes.synthesize_polarizations`.
- Out-of-box proposals cleanly return ``None`` (the Bilby convention for zero likelihood).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .generators import MTSUN_SI
from .measurability import _tukey_taper
from .metrics import _next_pow2
from .surrogate import Surrogate

MRSUN_SI = 1476.625038050125  # G * Msun / c^2 in metres
MPC_SI = 3.0856775814913673e22  # 1 Megaparsec in metres
_STRAIN_PREFACTOR = MRSUN_SI / MPC_SI  # strain scale for M = 1 Msun, D_L = 1 Mpc

_SURROGATE_CACHE: dict[str, Surrogate] = {}


def _resolve_surrogate(surrogate: Surrogate | str | Path) -> Surrogate:
    if isinstance(surrogate, Surrogate):
        return surrogate
    key = str(Path(surrogate).resolve())
    if key not in _SURROGATE_CACHE:
        _SURROGATE_CACHE[key] = Surrogate.load(key)
    return _SURROGATE_CACHE[key]


def _bilby_to_surrogate_params(
    sur: Surrogate,
    mass_1: float,
    mass_2: float,
    a_1: float,
    a_2: float,
    eccentricity: float,
    mean_anomaly: float,
) -> tuple[float, dict[str, float]] | None:
    """Convert Bilby component parameters to ``(M_tot, free_param_dict)`` or ``None`` if out of box."""
    m1, m2 = float(mass_1), float(mass_2)
    if m1 <= 0.0 or m2 <= 0.0:
        return None
    c1, c2 = float(a_1), float(a_2)
    if m2 > m1:
        m1, m2 = m2, m1
        c1, c2 = c2, c1
    m_tot = m1 + m2
    q = m1 / m2

    full = {
        "q": q,
        "chi1": c1,
        "chi2": c2,
        "ecc": float(eccentricity),
        "anomaly": float(mean_anomaly),
    }
    free = {name: full[name] for name in sur.space.names if name in full}
    if len(free) != sur.space.dim:
        missing = [n for n in sur.space.names if n not in free]
        raise KeyError(f"surrogate requires unsupported Bilby parameters: {missing}")
    X = np.array([[free[n] for n in sur.space.names]], dtype=float)
    if not bool(sur.space.contains(X)[0]):
        return None
    return m_tot, free


def eccsur_time_domain_source_model(
    time_array: np.ndarray,
    mass_1: float,
    mass_2: float,
    a_1: float,
    a_2: float,
    eccentricity: float,
    mean_anomaly: float,
    luminosity_distance: float,
    theta_jn: float,
    phase: float,
    **kwargs,
) -> dict[str, np.ndarray] | None:
    """Bilby-compatible time-domain source model returning ``{'plus': hp, 'cross': hc}``.

    Pass ``surrogate=<Surrogate or path>`` via ``waveform_arguments`` in Bilby's
    ``WaveformGenerator``. Optional kwargs:
    - ``geocent_offset`` (float, s): time of the (2,2) peak relative to ``time_array`` (default 0.0).
    - ``taper_fraction`` (float): cosine start/end taper fraction (default 0.02).
    - ``mode_array``: optional subset of ``(l, m)`` modes to include in polarization synthesis.
    """
    if "surrogate" not in kwargs:
        raise ValueError("pass surrogate=<Surrogate or path> in waveform_arguments")
    sur = _resolve_surrogate(kwargs["surrogate"])
    converted = _bilby_to_surrogate_params(sur, mass_1, mass_2, a_1, a_2, eccentricity, mean_anomaly)
    if converted is None or luminosity_distance <= 0.0:
        return None
    m_tot, free = converted

    wf = sur(**free)
    mode_array = kwargs.get("mode_array")
    if mode_array is not None:
        from .modes import parse_modes, synthesize_polarizations

        wanted = set(parse_modes(mode_array))
        md = {lm: arr for lm, arr in wf.all_modes().items() if lm in wanted}
        hp_geom, hc_geom = synthesize_polarizations(md, float(theta_jn), float(phase))
    else:
        hp_geom, hc_geom = wf.polarizations(float(theta_jn), float(phase))

    taper = float(kwargs.get("taper_fraction", 0.02))
    if taper > 0.0:
        w = _tukey_taper(len(wf.t), frac=taper)
        hp_geom = hp_geom * w
        hc_geom = hc_geom * w

    scale = _STRAIN_PREFACTOR * m_tot / float(luminosity_distance)
    t_s = wf.t * (m_tot * MTSUN_SI) + float(kwargs.get("geocent_offset", 0.0))
    t_query = np.asarray(time_array, dtype=float)
    inside = (t_query >= t_s[0]) & (t_query <= t_s[-1])

    hp = np.zeros_like(t_query, dtype=float)
    hc = np.zeros_like(t_query, dtype=float)
    if np.any(inside):
        hp[inside] = scale * CubicSpline(t_s, hp_geom)(t_query[inside])
        hc[inside] = scale * CubicSpline(t_s, hc_geom)(t_query[inside])
    return {"plus": hp, "cross": hc}


def eccsur_frequency_domain_source_model(
    frequency_array: np.ndarray,
    mass_1: float,
    mass_2: float,
    a_1: float,
    a_2: float,
    eccentricity: float,
    mean_anomaly: float,
    luminosity_distance: float,
    theta_jn: float,
    phase: float,
    **kwargs,
) -> dict[str, np.ndarray] | None:
    """Bilby-compatible frequency-domain source model returning ``{'plus': hp_f, 'cross': hc_f}``.

    Evaluates the physical time-domain polarizations on the surrogate's native physical
    grid (avoiding intermediate resampling), zero-pads and rFFTs with an exact time-origin
    shift so coalescence sits at ``t = 0`` (standard Bilby FD epoch convention), and
    interpolates smoothly onto ``frequency_array``.

    Optional kwargs (via Bilby ``waveform_arguments``):
    - ``surrogate`` (required): :class:`Surrogate` instance or path to ``.npz``.
    - ``minimum_frequency`` (float, Hz): zero spectrum below this frequency (default 20.0).
    - ``maximum_frequency`` (float | None, Hz): zero spectrum above this frequency.
    - ``taper_fraction`` (float): cosine taper fraction applied before FFT (default 0.04).
    - ``mode_array``: optional subset of ``(l, m)`` modes.
    """
    if "surrogate" not in kwargs:
        raise ValueError("pass surrogate=<Surrogate or path> in waveform_arguments")
    sur = _resolve_surrogate(kwargs["surrogate"])
    converted = _bilby_to_surrogate_params(sur, mass_1, mass_2, a_1, a_2, eccentricity, mean_anomaly)
    if converted is None or luminosity_distance <= 0.0:
        return None
    m_tot, free = converted

    wf = sur(**free)
    mode_array = kwargs.get("mode_array")
    if mode_array is not None:
        from .modes import parse_modes, synthesize_polarizations

        wanted = set(parse_modes(mode_array))
        md = {lm: arr for lm, arr in wf.all_modes().items() if lm in wanted}
        hp_geom, hc_geom = synthesize_polarizations(md, float(theta_jn), float(phase))
    else:
        hp_geom, hc_geom = wf.polarizations(float(theta_jn), float(phase))

    taper = float(kwargs.get("taper_fraction", 0.04))
    w = _tukey_taper(len(wf.t), frac=taper) if taper > 0.0 else 1.0
    scale = _STRAIN_PREFACTOR * m_tot / float(luminosity_distance)
    hp_t = scale * hp_geom * w
    hc_t = scale * hc_geom * w

    dt_s = float(wf.t[1] - wf.t[0]) * (m_tot * MTSUN_SI)
    t0_s = float(wf.t[0]) * (m_tot * MTSUN_SI)
    n_fft = _next_pow2(4 * len(wf.t))
    f_native = np.fft.rfftfreq(n_fft, dt_s)
    # Shift phase by exp(-2pi i f t0_s) so t = 0 (merger peak) is the Fourier time origin.
    shift = np.exp(-2j * np.pi * f_native * t0_s)
    hp_native = np.fft.rfft(hp_t, n=n_fft) * dt_s * shift
    hc_native = np.fft.rfft(hc_t, n=n_fft) * dt_s * shift

    f_q = np.asarray(frequency_array, dtype=float)
    f_min = float(kwargs.get("minimum_frequency", 20.0))
    f_max = kwargs.get("maximum_frequency")
    band = (f_q >= max(f_min, f_native[0])) & (f_q <= f_native[-1])
    if f_max is not None:
        band &= f_q <= float(f_max)

    hp_out = np.zeros_like(f_q, dtype=np.complex128)
    hc_out = np.zeros_like(f_q, dtype=np.complex128)
    if np.any(band):
        fq_b = f_q[band]
        hp_out[band] = (
            CubicSpline(f_native, hp_native.real)(fq_b)
            + 1j * CubicSpline(f_native, hp_native.imag)(fq_b)
        )
        hc_out[band] = (
            CubicSpline(f_native, hc_native.real)(fq_b)
            + 1j * CubicSpline(f_native, hc_native.imag)(fq_b)
        )
    return {"plus": hp_out, "cross": hc_out}


def make_bilby_waveform_generator(
    surrogate: Surrogate | str | Path,
    *,
    duration: float = 4.0,
    sampling_frequency: float = 2048.0,
    minimum_frequency: float = 20.0,
    domain: str = "frequency",
    extra_waveform_arguments: dict | None = None,
):
    """Construct a ready-to-use ``bilby.gw.WaveformGenerator`` backed by ``eccsur``.

    Requires ``bilby`` to be installed (optional dependency).
    """
    try:
        import bilby
    except ImportError as exc:
        raise ImportError("make_bilby_waveform_generator requires `pip install bilby`") from exc

    sur = _resolve_surrogate(surrogate)
    wf_args = {"surrogate": sur, "minimum_frequency": float(minimum_frequency)}
    if extra_waveform_arguments:
        wf_args.update(extra_waveform_arguments)

    if domain == "frequency":
        return bilby.gw.WaveformGenerator(
            duration=duration,
            sampling_frequency=sampling_frequency,
            frequency_domain_source_model=eccsur_frequency_domain_source_model,
            waveform_arguments=wf_args,
        )
    if domain == "time":
        return bilby.gw.WaveformGenerator(
            duration=duration,
            sampling_frequency=sampling_frequency,
            time_domain_source_model=eccsur_time_domain_source_model,
            waveform_arguments=wf_args,
        )
    raise ValueError(f"domain must be 'frequency' or 'time', got {domain!r}")
