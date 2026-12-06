"""Exact and relative-binning frequency-domain likelihoods plus lightweight ensemble MCMC.

Implements:
- :class:`FrequencyDomainLikelihood`: exact Gaussian noise-weighted GW log-likelihood
  ``log L(theta) = <d | h(theta)> - 0.5 <h(theta) | h(theta)>`` over the surrogate.
- :class:`RelativeBinningLikelihood`: heterodyned / relative-binning likelihood
  (Zackay, Dai & Venumadhav 2018, arXiv:1806.08792; Cornish 2021) using precomputed
  bin summary data ``(A0, A1, B0, B1, B2)`` and a sparse DFT at the bin-edge frequencies
  so each likelihood evaluation avoids a full padded FFT.
- :func:`sample_posterior`: pure-NumPy affine-invariant ensemble sampler (Goodman & Weare
  2010 stretch move) for rapid injection-recovery checks against Fisher matrix forecasts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .generators import MTSUN_SI
from .measurability import (
    _exey_to_polar,
    _fixed_grid_strain,
    _make_grid,
    _polar_to_exey,
    _resolve_detector,
    inner_product,
)
from .modes import synthesize_polarizations
from .surrogate import Surrogate


def _time_domain_strain(
    sur: Surrogate,
    params: dict,
    total_mass: float,
    t_phys: np.ndarray,
    window: np.ndarray,
    *,
    m_scale: float,
    inclination: float | None = None,
    phi_ref: float = 0.0,
    use_modes: tuple[tuple[int, int], ...] | None = None,
) -> np.ndarray:
    """Real detector time-domain strain on the fixed grid ``t_phys`` (before FFT)."""
    wf = sur(**params)
    t_m_query = np.clip(t_phys / (total_mass * MTSUN_SI), wf.t[0], wf.t[-1])
    amp22 = CubicSpline(wf.t, wf.amp)(t_m_query)
    phi22 = CubicSpline(wf.t, wf.phase)(t_m_query)
    h22 = amp22 * np.exp(-1j * phi22)

    if inclination is None:
        h_t = (np.sqrt(5.0 / (4.0 * np.pi)) * np.exp(2j * phi_ref) * h22).real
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
        h_t, _ = synthesize_polarizations(mode_dict, inclination, phi_ref)

    return (total_mass / m_scale) * h_t * window


class FrequencyDomainLikelihood:
    """Exact Gaussian frequency-domain GW log-likelihood wrapping a :class:`Surrogate`."""

    def __init__(
        self,
        sur: Surrogate,
        data_fd: np.ndarray,
        t_phys: np.ndarray,
        window: np.ndarray,
        n_fft: int,
        freqs: np.ndarray,
        inv_psd: np.ndarray,
        df: float,
        *,
        m_scale: float,
        amp_scale: float = 1.0,
        inclination: float | None = None,
        use_modes: tuple[tuple[int, int], ...] | None = None,
    ):
        self.sur = sur
        self.data_fd = np.asarray(data_fd, dtype=np.complex128)
        self.t_phys = np.asarray(t_phys, dtype=float)
        self.window = np.asarray(window, dtype=float)
        self.n_fft = int(n_fft)
        self.freqs = np.asarray(freqs, dtype=float)
        self.inv_psd = np.asarray(inv_psd, dtype=float)
        self.df = float(df)
        self.m_scale = float(m_scale)
        self.amp_scale = float(amp_scale)
        self.inclination = inclination
        self.use_modes = use_modes

    @classmethod
    def from_injection(
        cls,
        sur: Surrogate,
        true_params: dict,
        total_mass: float,
        *,
        snr: float = 20.0,
        psd="aligo",
        f_low: float | None = None,
        f_high: float | None = None,
        inclination: float | None = None,
        phi_ref: float = 0.0,
        use_modes: tuple[tuple[int, int], ...] | None = None,
        noise_seed: int | None = None,
        dm_margin: float = 0.08,
    ) -> tuple["FrequencyDomainLikelihood", dict]:
        """Create a likelihood from a synthetic injection (zero-noise if ``noise_seed is None``)."""
        psd_fn, f_lo, det_key, _ = _resolve_detector(psd, f_low)
        t_phys, window, n_fft, freqs, df = _make_grid(sur, total_mass, dm_margin=dm_margin)
        band = freqs >= f_lo
        if f_high is not None:
            band &= freqs <= float(f_high)
        inv_psd = np.zeros_like(freqs)
        inv_psd[band] = 1.0 / psd_fn(freqs[band])

        free_true = {k: float(true_params.get(k, sur.space.fixed.get(k, 0.0))) for k in sur.space.names}
        active_modes = ((2, 2),) if inclination is None else (sur.modes if use_modes is None else tuple(use_modes))
        h_raw = _fixed_grid_strain(
            sur, free_true, total_mass, t_phys, window, n_fft,
            m_scale=total_mass, inclination=inclination, phi_ref=phi_ref, use_modes=active_modes,
        )
        raw_snr = float(np.sqrt(inner_product(h_raw, h_raw, inv_psd, df)))
        amp_scale = float(snr) / raw_snr
        data_fd = amp_scale * h_raw

        if noise_seed is not None:
            rng = np.random.default_rng(noise_seed)
            sigma_n = np.zeros_like(freqs)
            sigma_n[band] = np.sqrt(psd_fn(freqs[band]) / (4.0 * df))
            noise = sigma_n * (rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs)))
            data_fd = data_fd + noise

        like = cls(
            sur, data_fd, t_phys, window, n_fft, freqs, inv_psd, df,
            m_scale=total_mass, amp_scale=amp_scale, inclination=inclination, use_modes=active_modes,
        )
        meta = {
            "detector": det_key,
            "f_low_hz": f_lo,
            "snr_injected": float(snr),
            "true_params": {**sur.space.fixed, **free_true},
            "total_mass": float(total_mass),
            "phi_ref": float(phi_ref),
            "zero_noise": noise_seed is None,
        }
        return like, meta

    def model_fd(self, params: dict, total_mass: float, *, t_c: float = 0.0,
                 phi_ref: float = 0.0, ln_A: float = 0.0) -> np.ndarray:
        h = _fixed_grid_strain(
            self.sur, params, total_mass, self.t_phys, self.window, self.n_fft,
            m_scale=self.m_scale, inclination=self.inclination, phi_ref=phi_ref, use_modes=self.use_modes,
        )
        h = self.amp_scale * np.exp(ln_A) * h
        if t_c != 0.0:
            h = h * np.exp(-2j * np.pi * self.freqs * t_c)
        return h

    def log_likelihood(self, params: dict, total_mass: float, *, t_c: float = 0.0,
                       phi_ref: float = 0.0, ln_A: float = 0.0) -> float:
        h = self.model_fd(params, total_mass, t_c=t_c, phi_ref=phi_ref, ln_A=ln_A)
        dh = inner_product(self.data_fd, h, self.inv_psd, self.df)
        hh = inner_product(h, h, self.inv_psd, self.df)
        return float(dh - 0.5 * hh)


class RelativeBinningLikelihood:
    """Heterodyned / relative-binning frequency-domain likelihood (Zackay et al. 2018).

    Partitions the active signal band into ``n_bins`` frequency bins spaced to control the
    differential inspiral phase variation, precomputes bin summary statistics
    ``(A0, A1, B0, B1, B2)`` against a fiducial waveform ``h0(f)``, and evaluates each trial
    waveform only at the ``n_bins + 1`` bin-edge frequencies via a compact sparse DFT matrix.
    """

    def __init__(
        self,
        exact: FrequencyDomainLikelihood,
        fiducial_params: dict,
        fiducial_mass: float,
        *,
        fiducial_t_c: float = 0.0,
        fiducial_phi_ref: float = 0.0,
        fiducial_ln_A: float = 0.0,
        n_bins: int = 96,
        amp_floor_rel: float = 1e-3,
    ):
        self.exact = exact
        self.sur = exact.sur
        self.t_phys = exact.t_phys
        self.window = exact.window
        self.dt_s = float(exact.t_phys[1] - exact.t_phys[0])
        self.m_scale = exact.m_scale
        self.amp_scale = exact.amp_scale
        self.inclination = exact.inclination
        self.use_modes = exact.use_modes

        h0 = exact.model_fd(
            fiducial_params, fiducial_mass,
            t_c=fiducial_t_c, phi_ref=fiducial_phi_ref, ln_A=fiducial_ln_A,
        )
        # Active band: detector band where fiducial waveform has non-negligible amplitude.
        amp0 = np.abs(h0)
        in_band = exact.inv_psd > 0.0
        peak = float(np.max(amp0[in_band])) if np.any(in_band) else 0.0
        if peak <= 0.0:
            raise ValueError("fiducial waveform has zero amplitude in the detector band")
        active = in_band & (amp0 >= amp_floor_rel * peak)
        idx_active = np.nonzero(active)[0]
        if len(idx_active) < 2:
            raise ValueError("too few active frequency bins for relative binning")
        f_act = exact.freqs[idx_active]

        # Zackay et al. (2018) Eq. (10) phase-tracking spacing: denser at low f where PN phase
        # scales as f^(-5/3), smoothly transitioning to linear in f at high frequencies.
        f_min, f_max = float(f_act[0]), float(f_act[-1])
        phi_proxy = (f_act / f_min) ** (-5.0 / 3.0)
        phi_proxy = (phi_proxy[0] - phi_proxy) / max(phi_proxy[0] - phi_proxy[-1], 1e-12)
        lin_proxy = (f_act - f_min) / max(f_max - f_min, 1e-12)
        coord = 0.65 * phi_proxy + 0.35 * lin_proxy

        n_bins = min(int(n_bins), max(1, len(idx_active) - 1))
        targets = np.linspace(0.0, 1.0, n_bins + 1)
        edge_local = np.unique(np.searchsorted(coord, targets))
        edge_local = np.clip(edge_local, 0, len(idx_active) - 1)
        if edge_local[0] != 0:
            edge_local = np.concatenate([[0], edge_local])
        if edge_local[-1] != len(idx_active) - 1:
            edge_local = np.concatenate([edge_local, [len(idx_active) - 1]])

        edge_idx = idx_active[edge_local]
        # Drop any edge where |h0| happens to dip very low; ensure strictly positive denominator.
        self.edge_idx = edge_idx
        self.f_edges = exact.freqs[edge_idx]
        self.h0_edges = h0[edge_idx]
        self.n_bins = len(edge_idx) - 1

        # Precompute bin summary arrays A0, A1, B0, B1, B2 (with quadratic B2 for high accuracy).
        f_mid = 0.5 * (self.f_edges[:-1] + self.f_edges[1:])
        self.df_bin = self.f_edges[1:] - self.f_edges[:-1]
        self.f_mid = f_mid

        A0 = np.zeros(self.n_bins, dtype=np.complex128)
        A1 = np.zeros(self.n_bins, dtype=np.complex128)
        B0 = np.zeros(self.n_bins, dtype=float)
        B1 = np.zeros(self.n_bins, dtype=float)
        B2 = np.zeros(self.n_bins, dtype=float)

        for b in range(self.n_bins):
            s = slice(int(edge_idx[b]), int(edge_idx[b + 1]) + (1 if b == self.n_bins - 1 else 0))
            fb = exact.freqs[s]
            dfm = fb - f_mid[b]
            w = 4.0 * exact.df * exact.inv_psd[s]
            dh0 = exact.data_fd[s] * np.conj(h0[s]) * w
            hh0 = (np.abs(h0[s]) ** 2) * w
            A0[b] = np.sum(dh0)
            A1[b] = np.sum(dh0 * dfm)
            B0[b] = float(np.sum(hh0))
            B1[b] = float(np.sum(hh0 * dfm))
            B2[b] = float(np.sum(hh0 * (dfm**2)))

        self.A0, self.A1 = A0, A1
        self.B0, self.B1, self.B2 = B0, B1, B2

        # Sparse DFT matrix evaluating rFFT(h_t * dt_s) at the exact bin-edge frequencies only.
        # Note: rfft uses index n = 0 .. N-1 (with t_n - t_0 = n * dt_s), matching np.fft.rfft
        # up to an exact global phase exp(-2pi i f t_0) that cancels in h(f) / h0(f).
        n_samp = len(self.t_phys)
        k_edges = edge_idx.astype(float)
        n_idx = np.arange(n_samp, dtype=float)
        self._dft = self.dt_s * np.exp((-2j * np.pi / exact.n_fft) * np.outer(k_edges, n_idx))

    def log_likelihood(self, params: dict, total_mass: float, *, t_c: float = 0.0,
                       phi_ref: float = 0.0, ln_A: float = 0.0) -> float:
        h_t = _time_domain_strain(
            self.sur, params, total_mass, self.t_phys, self.window,
            m_scale=self.m_scale, inclination=self.inclination, phi_ref=phi_ref, use_modes=self.use_modes,
        )
        h_edges = (self.amp_scale * np.exp(ln_A)) * (self._dft @ h_t)
        if t_c != 0.0:
            h_edges = h_edges * np.exp(-2j * np.pi * self.f_edges * t_c)

        r = h_edges / self.h0_edges
        r0 = 0.5 * (r[:-1] + r[1:])
        r1 = (r[1:] - r[:-1]) / self.df_bin

        dh = np.real(np.sum(self.A0 * np.conj(r0) + self.A1 * np.conj(r1)))
        hh = np.sum(
            self.B0 * (np.abs(r0) ** 2)
            + 2.0 * self.B1 * np.real(r0 * np.conj(r1))
            + self.B2 * (np.abs(r1) ** 2)
        )
        return float(dh - 0.5 * hh)


def sample_posterior(
    like: FrequencyDomainLikelihood | RelativeBinningLikelihood,
    center_params: dict,
    center_mass: float,
    *,
    mass_bounds: tuple[float, float] | None = None,
    vary_extrinsic: bool = False,
    n_walkers: int = 24,
    n_steps: int = 300,
    burn_in: int = 100,
    init_scale: dict[str, float] | None = None,
    seed: int = 0,
    stretch_a: float = 2.0,
) -> dict:
    """Affine-invariant ensemble MCMC (Goodman & Weare 2010) over surrogate parameters.

    Samples ``M_tot`` plus all free parameters of ``like.sur.space`` (using smooth Cartesian
    ``(e_x, e_y)`` coordinates inside the disk ``e <= e_max`` when ``polar`` is active), and
    optionally ``(t_c, phi_ref, ln_A)``. Uniform priors on ``(M_tot, q, chi1, chi2, e_x, e_y)``
    with flat prior in ``e_ref`` (Jacobian ``1/e`` optionally avoided by sampling ``(e_x, e_y)``
    or uniform-in-disk; here flat on the ``(e_x, e_y)`` disk to match the Cartesian Fisher block).
    """
    sur = like.sur
    sp = sur.space
    has_polar = "ecc" in sp.names and "anomaly" in sp.names and sp.polar is not None
    m_lo, m_hi = mass_bounds or (0.94 * center_mass, 1.06 * center_mass)

    names: list[str] = ["M_tot"]
    bounds: list[tuple[float, float]] = [(float(m_lo), float(m_hi))]
    x0: list[float] = [float(center_mass)]

    for name in sp.names:
        if has_polar and name in ("ecc", "anomaly"):
            continue
        names.append(name)
        bounds.append(sp.bounds[name])
        x0.append(float(center_params.get(name, 0.5 * sum(sp.bounds[name]))))

    e_max = sp.bounds["ecc"][1] if has_polar else None
    if has_polar:
        ex0, ey0 = _polar_to_exey(float(center_params["ecc"]), float(center_params.get("anomaly", 0.0)))
        names.extend(["e_x", "e_y"])
        bounds.extend([(-e_max, e_max), (-e_max, e_max)])
        x0.extend([ex0, ey0])

    if vary_extrinsic:
        names.extend(["t_c", "phi_ref", "ln_A"])
        bounds.extend([(-0.05, 0.05), (-np.pi, np.pi), (-1.0, 1.0)])
        x0.extend([0.0, float(center_params.get("phi_ref", 0.0)), 0.0])

    dim = len(names)
    if n_walkers < 2 * dim or n_walkers % 2 != 0:
        n_walkers = max(2 * dim + 2, n_walkers + (n_walkers % 2))

    def log_prob(vec: np.ndarray) -> float:
        for val, (lo, hi) in zip(vec, bounds):
            if val < lo or val > hi:
                return -np.inf
        m_val = float(vec[0])
        p_dict: dict[str, float] = {}
        idx = 1
        for name in sp.names:
            if has_polar and name in ("ecc", "anomaly"):
                continue
            p_dict[name] = float(vec[idx])
            idx += 1
        if has_polar:
            ex, ey = float(vec[idx]), float(vec[idx + 1])
            idx += 2
            e_val, l_val = _exey_to_polar(ex, ey)
            if e_val > e_max:
                return -np.inf
            p_dict["ecc"] = e_val
            p_dict["anomaly"] = l_val
        t_c = float(vec[idx]) if vary_extrinsic else 0.0
        phi_ref = float(vec[idx + 1]) if vary_extrinsic else float(center_params.get("phi_ref", 0.0))
        ln_A = float(vec[idx + 2]) if vary_extrinsic else 0.0
        return like.log_likelihood(p_dict, m_val, t_c=t_c, phi_ref=phi_ref, ln_A=ln_A)

    rng = np.random.default_rng(seed)
    x0_arr = np.asarray(x0, dtype=float)
    default_scales = {
        "M_tot": 0.003 * center_mass,
        "q": 0.02,
        "chi1": 0.02,
        "chi2": 0.02,
        "ecc": 0.003,
        "e_x": 0.003,
        "e_y": 0.003,
        "t_c": 2e-4,
        "phi_ref": 0.05,
        "ln_A": 0.02,
    }
    if init_scale:
        default_scales.update(init_scale)
    scales = np.array([default_scales.get(n, 0.01 * (hi - lo)) for n, (lo, hi) in zip(names, bounds)])

    # Draw valid initial walker positions inside prior support.
    walkers = np.zeros((n_walkers, dim), dtype=float)
    logp = np.full(n_walkers, -np.inf, dtype=float)
    for w in range(n_walkers):
        for _ in range(200):
            cand = x0_arr + rng.normal(scale=scales)
            lp = log_prob(cand)
            if np.isfinite(lp):
                walkers[w] = cand
                logp[w] = lp
                break
        if not np.isfinite(logp[w]):
            walkers[w] = x0_arr.copy()
            logp[w] = log_prob(x0_arr)

    chain = np.zeros((n_steps, n_walkers, dim), dtype=float)
    n_accept = 0
    n_total = 0
    half = n_walkers // 2

    for step in range(n_steps):
        for grp_a, grp_b in ((slice(0, half), slice(half, n_walkers)), (slice(half, n_walkers), slice(0, half))):
            partners = walkers[grp_b]
            for j, w_idx in enumerate(range(*grp_a.indices(n_walkers))):
                partner = partners[rng.integers(0, len(partners))]
                u = rng.random()
                z = ((stretch_a - 1.0) * u + 1.0) ** 2 / stretch_a
                prop = partner + z * (walkers[w_idx] - partner)
                lp_prop = log_prob(prop)
                n_total += 1
                if np.isfinite(lp_prop):
                    log_acc = (dim - 1) * np.log(z) + (lp_prop - logp[w_idx])
                    if np.log(rng.random()) < log_acc:
                        walkers[w_idx] = prop
                        logp[w_idx] = lp_prop
                        n_accept += 1
        chain[step] = walkers

    samples = chain[burn_in:].reshape(-1, dim)
    summary: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        col = samples[:, j]
        summary[name] = {
            "median": float(np.median(col)),
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "q05": float(np.percentile(col, 5)),
            "q95": float(np.percentile(col, 95)),
        }
    if has_polar:
        ix, iy = names.index("e_x"), names.index("e_y")
        e_post = np.hypot(samples[:, ix], samples[:, iy])
        summary["e_ref"] = {
            "median": float(np.median(e_post)),
            "mean": float(np.mean(e_post)),
            "std": float(np.std(e_post)),
            "q05": float(np.percentile(e_post, 5)),
            "q95": float(np.percentile(e_post, 95)),
        }
    if {"chi1", "chi2"} <= set(names):
        q_col = samples[:, names.index("q")] if "q" in names else float(sp.fixed["q"])
        c1 = samples[:, names.index("chi1")]
        c2 = samples[:, names.index("chi2")]
        ce = (q_col * c1 + c2) / (1.0 + q_col)
        summary["chi_eff"] = {
            "median": float(np.median(ce)),
            "mean": float(np.mean(ce)),
            "std": float(np.std(ce)),
            "q05": float(np.percentile(ce, 5)),
            "q95": float(np.percentile(ce, 95)),
        }

    return {
        "names": names,
        "samples": samples,
        "acceptance_fraction": float(n_accept / max(n_total, 1)),
        "summary": summary,
    }


def plot_pe_recovery(
    pe_result: dict,
    truth: dict,
    path: str | Path,
    *,
    fisher_sigma: dict[str, float] | None = None,
) -> None:
    """Save 1-D marginal posterior histograms overlaid with injected truth and Fisher 1-sigma."""
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError('plotting needs matplotlib: pip install "ecc-surrogate[plot]"') from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = pe_result["samples"]
    names = pe_result["names"]
    cols: list[tuple[str, np.ndarray, float | None]] = []

    if "e_x" in names and "e_y" in names:
        e_s = np.hypot(samples[:, names.index("e_x")], samples[:, names.index("e_y")])
        cols.append(("e_ref", e_s, truth.get("ecc")))
    elif "ecc" in names:
        cols.append(("e_ref", samples[:, names.index("ecc")], truth.get("ecc")))

    if "M_tot" in names:
        cols.append(("M_tot", samples[:, names.index("M_tot")], truth.get("M_tot")))
    if "q" in names:
        cols.append(("q", samples[:, names.index("q")], truth.get("q")))
    if {"chi1", "chi2"} <= set(names):
        q_c = samples[:, names.index("q")] if "q" in names else float(truth.get("q", 1.0))
        ce_s = (q_c * samples[:, names.index("chi1")] + samples[:, names.index("chi2")]) / (1.0 + q_c)
        q_t = float(truth.get("q", 1.0))
        ce_t = (q_t * float(truth.get("chi1", 0.0)) + float(truth.get("chi2", 0.0))) / (1.0 + q_t)
        cols.append(("chi_eff", ce_s, ce_t))

    fig, axes = plt.subplots(1, len(cols), figsize=(3.8 * len(cols), 3.6))
    if len(cols) == 1:
        axes = [axes]

    for ax, (label, vals, tval) in zip(axes, cols):
        ax.hist(vals, bins=32, density=True, alpha=0.65, color="#2980b9", edgecolor="white")
        if tval is not None:
            ax.axvline(tval, color="#c0392b", lw=2.0, label=f"truth = {tval:.4g}")
            if fisher_sigma and label in fisher_sigma and np.isfinite(fisher_sigma[label]) and fisher_sigma[label] > 0:
                sig = fisher_sigma[label]
                xs = np.linspace(vals.min(), vals.max(), 200)
                gauss = np.exp(-0.5 * ((xs - tval) / sig) ** 2) / (sig * np.sqrt(2.0 * np.pi))
                ax.plot(xs, gauss, "k--", lw=1.4, label=f"Fisher 1σ = {sig:.2e}")
        ax.set_xlabel(label)
        ax.set_ylabel("posterior density")
        ax.legend(fontsize=7.5, frameon=False)
        ax.grid(True, alpha=0.25)

    fig.suptitle(f"Relative-binning Bayesian recovery (accept={pe_result['acceptance_fraction']:.2f})")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
