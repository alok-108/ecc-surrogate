"""Drop-in Bilby time-domain and frequency-domain source-model adapters for ``eccsur``.

Allows any :class:`~eccsur.surrogate.Surrogate` (2,2-only or multi-mode) to be plugged
into ``bilby.gw.WaveformGenerator`` for ``GravitationalWaveTransient`` and
``RelativeBinningGravitationalWaveTransient`` (the frequency-domain model handles the
``fiducial`` / ``frequency_bin_edges`` protocol), without making Bilby a dependency of
``eccsur``. Both are exercised against real Bilby in CI (``tests/test_bilby_plugin.py``).

Conventions: the (2,2) peak is the coalescence time (t = 0 of the source model, shifted to
``geocent_time`` by Bilby); the FD model is normalised like ``bilby.core.utils.nfft``.
The waveform is windowed with :func:`eccsur.measurability.analysis_window` (start taper over
the first 4% of the inspiral, 10 M end taper after the ringdown).

Physical strain scaling
-----------------------
The surrogate produces dimensionless geometric multipoles. For ``TEOBResumS`` backends
(``use_geometric_units="yes"``) and the ``SEOBNRv5EHM`` backend (``eccsur.generators.seobnrv5ehm``
stores the same convention), the stored multipoles are ``(r / (M nu)) h_{lm}(t / M)``
with symmetric mass ratio ``nu = m1 m2 / (m1 + m2)^2``; multiplying by ``nu`` restores the
standard NR/LAL convention ``(r / M) h_{lm}(t / M)`` (e.g. ``r |h_{22}| / M ~ 0.40`` at
equal-mass merger). For backends already normalized to ``(r / M) h_{lm}`` (such as the toy
backend), the extra ``nu`` factor is ``1``. For a binary of total mass ``M = mass_1 + mass_2``
(in Msun) at luminosity distance ``D_L`` (in Mpc), the physical strain is:

    h_phys(t) = (G M / (c^2 D_L)) * [nu if teob/seobnr else 1] * h_geom(t / (M * MTSUN_SI)),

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

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .generators import MTSUN_SI
from .measurability import analysis_window
from .metrics import _next_pow2
from .surrogate import Surrogate


@lru_cache(maxsize=16)
def _cached_window(n: int, dt_m: float, start_frac: float, end_m: float) -> np.ndarray:
    w = analysis_window(n, dt_m, start_frac=start_frac, end_m=end_m)
    w.setflags(write=False)
    return w

MRSUN_SI = 1476.625038050125  # G * Msun / c^2 in metres
MPC_SI = 3.0856775814913673e22  # 1 Megaparsec in metres
_STRAIN_PREFACTOR = MRSUN_SI / MPC_SI  # strain scale for M = 1 Msun, D_L = 1 Mpc

_SURROGATE_CACHE: dict[str, Surrogate] = {}


def _resolve_surrogate(surrogate: Surrogate | str | Path) -> Surrogate:
    if isinstance(surrogate, Surrogate):
        return surrogate
    if isinstance(surrogate, str):
        cached = _SURROGATE_CACHE.get(surrogate)
        if cached is not None:
            return cached
    key = str(Path(surrogate).resolve())
    cached = _SURROGATE_CACHE.get(key)
    if cached is None:
        cached = Surrogate.load(key)
        _SURROGATE_CACHE[key] = cached
    if isinstance(surrogate, str):
        _SURROGATE_CACHE[surrogate] = cached
    return cached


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
    for name, fixed_val in sur.space.fixed.items():
        if name in full and abs(full[name] - float(fixed_val)) > 1e-9:
            return None  # e.g. spins proposed for a non-spinning surrogate: outside its model
    free = {name: full[name] for name in sur.space.names if name in full}
    if len(free) != sur.space.dim:
        missing = [n for n in sur.space.names if n not in free]
        raise KeyError(f"surrogate requires unsupported Bilby parameters: {missing}")
    X = np.array([[free[n] for n in sur.space.names]], dtype=float)
    if not bool(sur.space.contains(X)[0]):
        return None
    return m_tot, free


def _geometric_polarizations(sur: Surrogate, free: dict, theta_jn: float, phase: float, kwargs: dict):
    wf = sur(**free)
    mode_array = kwargs.get("mode_array")
    if mode_array is not None:
        from .modes import parse_modes, synthesize_polarizations

        wanted = set(parse_modes(mode_array))
        md = {lm: arr for lm, arr in wf.all_modes().items() if lm in wanted}
        hp, hc = synthesize_polarizations(md, float(theta_jn), float(phase))
    else:
        hp, hc = wf.polarizations(float(theta_jn), float(phase))
    w = _cached_window(len(wf.t), float(wf.t[1] - wf.t[0]),
                       float(kwargs.get("taper_fraction", 0.04)),
                       float(kwargs.get("end_taper_m", 10.0)))
    return wf.t, hp * w, hc * w


def _interp_uniform_cubic(t0: float, dt: float, hp_g: np.ndarray, hc_g: np.ndarray,
                          tq: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """4-point cubic Lagrange interpolation on a uniform time grid (~10x faster than CubicSpline)."""
    u = (tq - t0) / dt
    i = np.clip(np.floor(u).astype(np.intp), 1, len(hp_g) - 3)
    s = u - i
    sm1 = s - 1.0
    sm2 = s - 2.0
    sp1 = s + 1.0
    w_m1 = (-scale / 6.0) * s * sm1 * sm2
    w_0 = (0.5 * scale) * sp1 * sm1 * sm2
    w_1 = (-0.5 * scale) * sp1 * s * sm2
    w_2 = (scale / 6.0) * sp1 * s * sm1
    hp_q = w_m1 * hp_g[i - 1] + w_0 * hp_g[i] + w_1 * hp_g[i + 1] + w_2 * hp_g[i + 2]
    hc_q = w_m1 * hc_g[i - 1] + w_0 * hc_g[i] + w_1 * hc_g[i + 1] + w_2 * hc_g[i + 2]
    return hp_q, hc_q


NU_SCALED_BACKENDS = frozenset({"teob", "seobnr"})


def _teob_nu_factor(sur: Surrogate, q: float) -> float:
    """TEOB-convention multipoles (``teob``, ``seobnr``) store h_{lm}/nu; restore nu = q/(1+q)^2."""
    backend = str(sur.meta.get("train_meta", {}).get("backend", "")).lower()
    if backend in NU_SCALED_BACKENDS:
        return float(q / ((1.0 + q) ** 2))
    return 1.0


def _cyclic_strain(sur: Surrogate, free: dict, m_tot: float, distance: float, theta_jn: float,
                   phase: float, n: int, dt: float, kwargs: dict):
    """Physical h+, hx on a cyclic buffer of ``n`` samples spaced ``dt`` s, peak at index 0.

    Bilby's convention: a source model describes a signal whose coalescence is at t = 0 of a
    periodic segment of length ``n * dt``; the detector projection then shifts it to
    ``geocent_time``. Samples before the peak (t < 0) therefore sit at the end of the buffer.
    """
    t_m, hp_g, hc_g = _geometric_polarizations(sur, free, theta_jn, phase, kwargs)
    q = float(free.get("q", sur.space.fixed.get("q", 1.0)))
    scale = _STRAIN_PREFACTOR * m_tot * _teob_nu_factor(sur, q) / float(distance)
    t_s = t_m * (m_tot * MTSUN_SI)
    seg = n * dt
    if t_s[-1] - t_s[0] >= seg:
        raise ValueError(
            f"the surrogate waveform spans {t_s[-1] - t_s[0]:.3f} s at M = {m_tot:.1f} Msun, longer "
            f"than the {seg:.3f} s segment; increase `duration`"
        )
    tk = np.arange(n) * dt
    t_eff = np.where(tk <= t_s[-1], tk, tk - seg)
    inside = (t_eff >= t_s[0]) & (t_eff <= t_s[-1])
    hp = np.zeros(n)
    hc = np.zeros(n)
    tq = t_eff[inside]
    dt_s = float(t_s[1] - t_s[0])
    if len(t_s) >= 4 and abs((t_s[-1] - t_s[0]) - (len(t_s) - 1) * dt_s) <= 1e-6 * dt_s:
        hp[inside], hc[inside] = _interp_uniform_cubic(float(t_s[0]), dt_s, hp_g, hc_g, tq, scale)
    else:
        vals = scale * CubicSpline(t_s, np.column_stack((hp_g, hc_g)), axis=0)(tq)
        hp[inside] = vals[:, 0]
        hc[inside] = vals[:, 1]
    return hp, hc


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

    The (2,2) peak is placed at the first sample of ``time_array`` and the inspiral is wrapped
    to the end of the segment (cyclic convention). Bilby's FFT of this array is then identical
    to :func:`eccsur_frequency_domain_source_model` on the same grid.

    Pass ``surrogate=<Surrogate or path>`` via ``waveform_arguments``. Optional kwargs:
    ``taper_fraction`` (start taper, fraction of the waveform, default 0.04), ``end_taper_m``
    (end taper length in M, default 10) and ``mode_array``.
    """
    if "surrogate" not in kwargs:
        raise ValueError("pass surrogate=<Surrogate or path> in waveform_arguments")
    sur = _resolve_surrogate(kwargs["surrogate"])
    converted = _bilby_to_surrogate_params(sur, mass_1, mass_2, a_1, a_2, eccentricity, mean_anomaly)
    if converted is None or luminosity_distance <= 0.0:
        return None
    m_tot, free = converted
    t = np.asarray(time_array, dtype=float)
    hp, hc = _cyclic_strain(sur, free, m_tot, luminosity_distance, theta_jn, phase,
                            len(t), float(t[1] - t[0]), kwargs)
    return {"plus": hp, "cross": hc}


def _uniform_rfft_grid(f: np.ndarray) -> tuple[int, float] | None:
    """(n, dt) if ``f`` is exactly ``np.fft.rfftfreq(n, dt)`` for an even ``n``, else None."""
    if len(f) < 3 or f[0] != 0.0:
        return None
    df = f[1] - f[0]
    if df <= 0 or not np.allclose(np.diff(f), df, rtol=1e-9, atol=0.0):
        return None
    n = 2 * (len(f) - 1)
    return n, 1.0 / (n * df)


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

    On Bilby's standard grid (``rfftfreq`` of the segment) the polarisations are built on the
    matching cyclic time buffer (peak at t = 0) and transformed with one FFT, normalised like
    ``bilby.core.utils.nfft`` (rfft / sampling_frequency). Nothing is interpolated in frequency.
    For any other frequency array (e.g. relative-binning bin edges) a finely zero-padded FFT is
    interpolated onto the requested frequencies.

    Optional kwargs (via ``waveform_arguments``): ``surrogate`` (required), ``minimum_frequency``
    and ``maximum_frequency`` (Hz; the spectrum is zeroed outside, default 20 Hz / none),
    ``taper_fraction``, ``end_taper_m`` and ``mode_array``.
    """
    if "surrogate" not in kwargs:
        raise ValueError("pass surrogate=<Surrogate or path> in waveform_arguments")
    sur = _resolve_surrogate(kwargs["surrogate"])
    converted = _bilby_to_surrogate_params(sur, mass_1, mass_2, a_1, a_2, eccentricity, mean_anomaly)
    if converted is None or luminosity_distance <= 0.0:
        return None
    m_tot, free = converted
    f_q = np.asarray(frequency_array, dtype=float)
    # Relative binning (bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient) sets
    # fiducial = 1 for the full-grid fiducial waveform and fiducial = 0 to ask for the
    # values at waveform_arguments["frequency_bin_edges"] only.
    fiducial = kwargs.pop("fiducial", 1)
    bin_edges = kwargs.get("frequency_bin_edges")

    grid = _uniform_rfft_grid(f_q)
    if grid is not None:
        n, dt = grid
        hp, hc = _cyclic_strain(sur, free, m_tot, luminosity_distance, theta_jn, phase, n, dt, kwargs)
        hp_f = np.fft.rfft(hp) * dt
        hc_f = np.fft.rfft(hc) * dt
    else:
        # Arbitrary frequencies: FFT on a long, finely sampled buffer, then interpolate.
        dt = float(sur.t[1] - sur.t[0]) * m_tot * MTSUN_SI
        span = float(sur.t[-1] - sur.t[0]) * m_tot * MTSUN_SI
        n = _next_pow2(int(16 * span / dt))
        hp, hc = _cyclic_strain(sur, free, m_tot, luminosity_distance, theta_jn, phase, n, dt, kwargs)
        f_native = np.fft.rfftfreq(n, dt)
        hp_n, hc_n = np.fft.rfft(hp) * dt, np.fft.rfft(hc) * dt
        inside = f_q <= f_native[-1]
        hp_f = np.zeros_like(f_q, dtype=np.complex128)
        hc_f = np.zeros_like(f_q, dtype=np.complex128)
        for out, src in ((hp_f, hp_n), (hc_f, hc_n)):
            out[inside] = (CubicSpline(f_native, src.real)(f_q[inside])
                           + 1j * CubicSpline(f_native, src.imag)(f_q[inside]))

    keep = f_q >= float(kwargs.get("minimum_frequency", 20.0))
    if kwargs.get("maximum_frequency") is not None:
        keep &= f_q <= float(kwargs["maximum_frequency"])
    hp_f = np.where(keep, hp_f, 0.0)
    hc_f = np.where(keep, hc_f, 0.0)
    if bin_edges is not None and not fiducial:
        idx = np.searchsorted(f_q, np.asarray(bin_edges, dtype=float))
        idx = np.clip(idx, 0, len(f_q) - 1)
        if not np.allclose(f_q[idx], bin_edges, rtol=0.0, atol=1e-9 * max(1.0, f_q[-1])):
            raise ValueError("frequency_bin_edges must lie on the waveform generator's frequency grid")
        return {"plus": hp_f[idx], "cross": hc_f[idx]}
    return {"plus": hp_f, "cross": hc_f}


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

    # A registered model name ("seobnr-v3", "teob-v2", ...) resolves to its verified cached file.
    if isinstance(surrogate, str) and not Path(surrogate).exists():
        from .models import download_model, model_info

        card = model_info(surrogate)  # KeyError names the available models
        if card.kind != "aligned":
            raise ValueError(f"{card.name} is a {card.kind} model; the Bilby adapter supports aligned-spin models only")
        surrogate = download_model(card.name)
    # Keep file paths as strings so Bilby multiprocessing (npool > 1) never pickles large
    # surrogate arrays across workers; each worker caches Surrogate.load(path) once.
    sur_ref: Surrogate | str = str(Path(surrogate).resolve()) if isinstance(surrogate, (str, Path)) else surrogate
    _resolve_surrogate(sur_ref)
    wf_args = {"surrogate": sur_ref, "minimum_frequency": float(minimum_frequency)}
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
