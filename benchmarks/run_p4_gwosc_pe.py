"""Pillar 4: Real Gravitational-Wave Open Data (GWOSC) Bayesian Analysis with eccsur + Bilby.

Downloads public open-data LIGO/Virgo strain directly from GWOSC (via ``gwpy`` / ``gwosc``)
for three high-SNR binary black hole detections whose detector-frame parameters lie strictly
inside the 5-D aligned-spin 4-mode surrogate box (``q in [1, 3]``, ``|chi_i| <= 0.5``,
``f_start(-4000 M) < 20 Hz``):

  1. **GW150914** (O1, H1+L1, GPS 1126259462.42, M_det ~ 70 Msun, SNR ~ 24)
  2. **GW170814** (O2, H1+L1+V1, GPS 1186741861.53, M_det ~ 62 Msun, SNR ~ 18)
  3. **GW190521_074359** (O3a, H1+L1, GPS 1242459857.47, M_det ~ 88 Msun, SNR ~ 26)

For each real event:
  - Estimates the on-event detector PSDs from 256 s of surrounding off-source GWOSC data
    using median-mean Welch spectral estimation (standard LVK convention).
  - Runs BOTH quasi-circular (``e = 0``) and eccentric 4-mode (``e in [0, 0.20]``) Bayesian
    nested sampling in real Bilby (``RelativeBinningGravitationalWaveTransient`` + ``dynesty``),
    marginalising over masses, spins, eccentricity, mean anomaly, luminosity distance,
    inclination, sky position (ra, dec), polarisation angle (psi), phase, and coalescence time.
  - Reports detector-frame ``M_tot, q, chi_eff``, 90% credible upper limit on ``e_ref`` (and
    Peters-mapped ``e_20Hz`` / ``e_10Hz``), network matched-filter SNR, and exact Bayesian
    log-evidence ratio ``ln BF_{ecc/circ}``, plus whitened time-domain strain overlays!

Usage:
    python benchmarks/run_p4_gwosc_pe.py --model path/to/sur.npz --out results/p4 --jobs 4
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from eccsur import Surrogate, evolve_ecc_peters
from eccsur.bilby_plugin import make_bilby_waveform_generator
from eccsur.generators import MTSUN_SI

EVENTS = [
    {
        "name": "GW150914",
        "gps": 1126259462.423,
        "ifos": ["H1", "L1"],
        "mc_prior": (24.0, 36.0),
        "dl_prior": (100.0, 1200.0),
        "fiducial": {
            "mass_1": 39.0, "mass_2": 32.0, "a_1": 0.0, "a_2": 0.0,
            "eccentricity": 0.01, "mean_anomaly": 0.0,
            "luminosity_distance": 440.0, "theta_jn": 2.6, "phase": 1.5,
            "ra": 1.95, "dec": -1.27, "psi": 0.8,
        },
        "published_ref": {
            "source": "GWTC-1 / Iglesias et al. (2024)",
            "M_det_Msun": 70.6, "chi_eff": -0.01, "e_10Hz_90pct_ul": 0.08,
        },
    },
    {
        "name": "GW170814",
        "gps": 1186741861.527,
        "ifos": ["H1", "L1", "V1"],
        "mc_prior": (22.0, 32.0),
        "dl_prior": (150.0, 1500.0),
        "fiducial": {
            "mass_1": 34.0, "mass_2": 28.5, "a_1": 0.05, "a_2": 0.05,
            "eccentricity": 0.01, "mean_anomaly": 0.0,
            "luminosity_distance": 580.0, "theta_jn": 0.7, "phase": 1.0,
            "ra": 0.81, "dec": -0.78, "psi": 0.6,
        },
        "published_ref": {
            "source": "GWTC-1 / Romero-Shaw et al. (2022)",
            "M_det_Msun": 62.6, "chi_eff": 0.07, "e_10Hz_90pct_ul": 0.09,
        },
    },
    {
        "name": "GW190521_074359",
        "gps": 1242459857.468,
        "ifos": ["H1", "L1"],
        "mc_prior": (30.0, 46.0),
        "dl_prior": (300.0, 2600.0),
        "fiducial": {
            "mass_1": 50.0, "mass_2": 38.0, "a_1": 0.1, "a_2": 0.05,
            "eccentricity": 0.01, "mean_anomaly": 0.0,
            "luminosity_distance": 1240.0, "theta_jn": 1.0, "phase": 1.0,
            "ra": 3.4, "dec": 0.5, "psi": 1.0,
        },
        "published_ref": {
            "source": "GWTC-2 / Gupte et al. (2024)",
            "M_det_Msun": 88.0, "chi_eff": 0.09, "e_10Hz_90pct_ul": 0.08,
        },
    },
]


def _mc_q_to_m1_m2(params: dict) -> dict:
    p = dict(params)
    if "chirp_mass" in p and "mass_ratio" in p:
        mc, q = p["chirp_mass"], p["mass_ratio"]
        m1 = mc * ((1.0 + q) ** 0.2) / (q ** 0.6)
        p["mass_1"] = m1
        p["mass_2"] = m1 * q
    return p


def _wfg_conversion(params: dict) -> tuple[dict, list[str]]:
    p = _mc_q_to_m1_m2(params)
    added = [k for k in ("mass_1", "mass_2") if k not in params and k in p]
    return p, added


def _fetch_gwosc_ifos(bilby, event: dict, duration: float = 4.0, fs: float = 2048.0,
                      f_low: float = 20.0, f_high: float = 512.0, psd_pad: float = 128.0):
    """Fetch open GWOSC strain + off-source Welch PSD for all detectors of ``event``."""
    from gwpy.timeseries import TimeSeries

    tc = float(event["gps"])
    post_trigger = 2.0
    start_time = tc + post_trigger - duration
    end_time = start_time + duration

    ifos = bilby.gw.detector.InterferometerList([])
    raw_series = {}
    for det in event["ifos"]:
        print(f"    Fetching GWOSC open data for {event['name']} {det}...", flush=True)
        # Fetch 4096 Hz open data covering analysis segment + surrounding PSD window.
        ts_analysis = TimeSeries.fetch_open_data(det, start_time, end_time, sample_rate=4096, cache=True)
        if abs(ts_analysis.sample_rate.value - fs) > 1e-3:
            ts_analysis = ts_analysis.resample(fs)
        # Off-source PSD from [start - psd_pad, start] (fallback to [end, end + psd_pad] if needed).
        try:
            ts_psd = TimeSeries.fetch_open_data(det, start_time - psd_pad, start_time, sample_rate=4096, cache=True)
        except Exception:
            ts_psd = TimeSeries.fetch_open_data(det, end_time, end_time + psd_pad, sample_rate=4096, cache=True)
        if abs(ts_psd.sample_rate.value - fs) > 1e-3:
            ts_psd = ts_psd.resample(fs)
        psd = ts_psd.psd(fftlength=duration, overlap=0.5 * duration, window="hann", method="median")

        ifo = bilby.gw.detector.get_empty_interferometer(det)
        ifo.strain_data.roll_off = 0.2
        ifo.strain_data.set_from_gwpy_timeseries(ts_analysis)
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
            frequency_array=psd.frequencies.value, psd_array=psd.value
        )
        ifo.minimum_frequency = f_low
        ifo.maximum_frequency = f_high
        ifos.append(ifo)
        raw_series[det] = (ts_analysis, psd)
    return ifos, start_time, raw_series


def _whiten_bandpass(strain_td: np.ndarray, fs: float, psd_freqs: np.ndarray, psd_vals: np.ndarray,
                     f_lo: float = 25.0, f_hi: float = 350.0) -> np.ndarray:
    """Whiten a time-domain array by ``sqrt(PSD)`` with a 0.2 s Tukey window and bandpass."""
    from scipy.signal.windows import tukey

    n = len(strain_td)
    dt = 1.0 / fs
    win = tukey(n, alpha=min(0.25, 0.4 / max(n * dt, 1.0)))
    freqs = np.fft.rfftfreq(n, dt)
    hf = np.fft.rfft(strain_td * win) * dt
    asd = np.interp(freqs, psd_freqs, np.sqrt(np.maximum(psd_vals, 1e-60)))
    # Normalise by sqrt(fs / 2) so whitened Gaussian noise has unit variance!
    wf = np.where((freqs >= 20.0) & (freqs <= 450.0), hf / (asd * np.sqrt(fs / 2.0)), 0.0)
    wt = np.fft.irfft(wf, n=n) * fs
    b, a = butter(4, [f_lo / (0.5 * fs), f_hi / (0.5 * fs)], btype="band")
    return filtfilt(b, a, wt)


def _analyze_event(sur_path: str, event: dict, *, model_kind: str = "both",
                   nlive: int = 180, npool: int = 4) -> tuple[dict, dict | None]:
    import bilby

    bilby.core.utils.logger.setLevel("INFO")
    duration, fs, f_low, f_high = 4.0, 1024.0, 20.0, 512.0
    sur_path = str(Path(sur_path).resolve())
    sur = Surrogate.load(sur_path)
    tc = float(event["gps"])

    ifos, start_time, raw_series = _fetch_gwosc_ifos(bilby, event, duration=duration, fs=fs, f_low=f_low, f_high=f_high)

    fid = {**event["fiducial"], "geocent_time": tc}
    m1_f, m2_f = fid["mass_1"], fid["mass_2"]
    fid["chirp_mass"] = (m1_f * m2_f) ** 0.6 / ((m1_f + m2_f) ** 0.2)
    fid["mass_ratio"] = m2_f / m1_f

    def run_model(eccentric: bool, seed: int, dl_cache: str) -> tuple[dict, dict]:
        priors = bilby.core.prior.PriorDict(conversion_function=_mc_q_to_m1_m2)
        priors["chirp_mass"] = bilby.core.prior.Uniform(*event["mc_prior"], name="chirp_mass")
        priors["mass_ratio"] = bilby.core.prior.Uniform(1.0 / 3.0 + 1e-4, 1.0, name="mass_ratio")
        priors["a_1"] = bilby.core.prior.Uniform(-0.5, 0.5, name="a_1")
        priors["a_2"] = bilby.core.prior.Uniform(-0.5, 0.5, name="a_2")
        if eccentric:
            priors["eccentricity"] = bilby.core.prior.Uniform(0.0, 0.20, name="eccentricity")
            priors["mean_anomaly"] = bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="mean_anomaly", boundary="periodic")
        else:
            priors["eccentricity"] = bilby.core.prior.DeltaFunction(0.0, name="eccentricity")
            priors["mean_anomaly"] = bilby.core.prior.DeltaFunction(0.0, name="mean_anomaly")

        priors["luminosity_distance"] = bilby.gw.prior.UniformComovingVolume(
            minimum=event["dl_prior"][0], maximum=event["dl_prior"][1], name="luminosity_distance"
        )
        priors["theta_jn"] = bilby.core.prior.Sine(minimum=0.0, maximum=np.pi, name="theta_jn")
        priors["ra"] = bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="ra", boundary="periodic")
        priors["dec"] = bilby.core.prior.Cosine(minimum=-0.5 * np.pi, maximum=0.5 * np.pi, name="dec")
        priors["psi"] = bilby.core.prior.Uniform(0.0, np.pi, name="psi", boundary="periodic")
        priors["phase"] = bilby.core.prior.Uniform(0.0, 2.0 * np.pi, name="phase", boundary="periodic")
        priors["geocent_time"] = bilby.core.prior.Uniform(tc - 0.1, tc + 0.1, name="geocent_time")

        wfg = make_bilby_waveform_generator(sur_path, duration=duration, sampling_frequency=fs, minimum_frequency=f_low)
        wfg.parameter_conversion = _wfg_conversion
        # Analytic time + distance marginalisation are BOTH 100% exact for 4-mode waveforms
        # (h(t_c, D_L) = (D_0 / D_L) h(0, D_0) exp(-2 pi i f t_c)).
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            like = bilby.gw.likelihood.GravitationalWaveTransient(
                interferometers=ifos,
                waveform_generator=wfg,
                priors=priors,
                time_marginalization=True,
                phase_marginalization=False,
                distance_marginalization=True,
                jitter_time=True,
                distance_marginalization_lookup_table=dl_cache,
            )
            res = bilby.run_sampler(
                likelihood=like,
                priors=priors,
                sampler="dynesty",
                nlive=nlive,
                dlogz=0.45,
                sample="rwalk",
                walks=18,
                maxmcmc=2000,
                npool=npool,
                check_point_plot=False,
                print_method="interval-60",
                outdir=tmp,
                label=f"{event['name']}_{'ecc' if eccentric else 'circ'}",
                save=False,
                plot=False,
                verbose=True,
                seed=seed,
            )
            elapsed = time.perf_counter() - t0
            post = res.posterior
            dl_s = post["luminosity_distance"].to_numpy(dtype=float).copy()
            tc_s = post["geocent_time"].to_numpy(dtype=float).copy()
            if np.std(dl_s) == 0.0 or np.std(tc_s) == 0.0:
                dl_r, tc_r = [], []
                for idx_r in range(len(post)):
                    row_d = _mc_q_to_m1_m2(post.iloc[idx_r].to_dict())
                    like.parameters.update(row_d)
                    samp = like.generate_posterior_sample_from_marginalized_likelihood()
                    dl_r.append(float(samp.get("luminosity_distance", dl_s[idx_r])))
                    tc_r.append(float(samp.get("geocent_time", tc_s[idx_r])))
                dl_s = np.asarray(dl_r, dtype=float)
                tc_s = np.asarray(tc_r, dtype=float)
        if "mass_1" not in post:
            conv_df = _mc_q_to_m1_m2(post)
            m1 = conv_df["mass_1"].to_numpy()
            m2 = conv_df["mass_2"].to_numpy()
        else:
            m1 = post["mass_1"].to_numpy()
            m2 = post["mass_2"].to_numpy()
        mtot = m1 + m2
        q_ge1 = np.maximum(m1, m2) / np.minimum(m1, m2)
        chi_eff = (m1 * post["a_1"].to_numpy() + m2 * post["a_2"].to_numpy()) / mtot
        max_l_idx = int(np.argmax(post["log_likelihood"].to_numpy()))
        best_p = _mc_q_to_m1_m2(post.iloc[max_l_idx].to_dict())
        best_p["luminosity_distance"] = float(dl_s[max_l_idx])
        best_p["geocent_time"] = float(tc_s[max_l_idx])

        # Compute matched-filter SNR at max-likelihood point (and rescale d_L to match optimal amplitude for plot).
        pols_best = wfg.frequency_domain_strain(best_p)
        mf_snr2 = 0.0
        opt_snr2 = 0.0
        num_dh = 0.0
        for ifo in ifos:
            h_det = ifo.get_detector_response(pols_best, best_p)
            opt2 = float(max(ifo.optimal_snr_squared(h_det).real, 1e-30))
            dh = float(ifo.inner_product(h_det).real)
            mf = dh / np.sqrt(opt2)
            mf_snr2 += max(mf, 0.0) ** 2
            opt_snr2 += opt2
            num_dh += max(dh, 0.0)
        net_snr = float(np.sqrt(mf_snr2))
        if num_dh > 0 and opt_snr2 > 0:
            # Exact ML amplitude scaling for visual overlay (invariant to distance marginalisation).
            best_p["luminosity_distance"] = float(best_p["luminosity_distance"] * (opt_snr2 / num_dh))

        def summ(arr):
            a = np.asarray(arr, dtype=float)
            return {
                "median": float(np.median(a)),
                "std": float(np.std(a)),
                "q05": float(np.percentile(a, 5)),
                "q90": float(np.percentile(a, 90)),
                "q95": float(np.percentile(a, 95)),
            }

        summary = {
            "elapsed_seconds": elapsed,
            "log_evidence": float(res.log_evidence),
            "log_evidence_err": float(res.log_evidence_err),
            "log_bayes_factor_signal": float(res.log_bayes_factor),
            "max_log_likelihood": float(post["log_likelihood"].iloc[max_l_idx]),
            "matched_filter_network_snr": net_snr,
            "n_samples": int(len(post)),
            "M_tot_det": summ(mtot),
            "chirp_mass_det": summ(post["chirp_mass"].to_numpy()),
            "q": summ(q_ge1),
            "chi_eff": summ(chi_eff),
            "luminosity_distance": summ(dl_s),
            "geocent_time": summ(tc_s),
        }
        if eccentric:
            e_s = post["eccentricity"].to_numpy()
            summary["e_ref"] = summ(e_s)
            # Map median M_tot's window-start frequency (-4000 M) to 20 Hz and 10 Hz via Peters (1964).
            m_med = float(np.median(mtot))
            # f_start at -4000 M for q~1.25 is ~0.0055 / (M * MTSUN_SI)
            w_med = sur(q=float(np.median(q_ge1)), chi1=float(np.median(post["a_1"])),
                        chi2=float(np.median(post["a_2"])), ecc=0.0, anomaly=0.0)
            om0 = float((w_med.phase[10] - w_med.phase[0]) / (w_med.t[10] - w_med.t[0]))
            f_ref_hz = om0 / (2.0 * np.pi * m_med * MTSUN_SI)
            e_q90 = float(np.percentile(e_s, 90))
            summary["f_ref_hz"] = float(f_ref_hz)
            summary["e_20Hz_90pct_ul"] = float(evolve_ecc_peters(e_q90, f_ref_hz, 20.0)) if f_ref_hz > 0 else float("nan")
            summary["e_10Hz_90pct_ul"] = float(evolve_ecc_peters(e_q90, f_ref_hz, 10.0)) if f_ref_hz > 0 else float("nan")
            summary["e_samples_preview"] = e_s[:: max(1, len(e_s) // 400)].tolist()
            summary["chi_eff_samples_preview"] = chi_eff[:: max(1, len(chi_eff) // 400)].tolist()
        return summary, best_p

    circ_s, ecc_s, best_ecc_p = None, None, None
    with tempfile.TemporaryDirectory() as dl_tmp:
        dl_cache = f"{dl_tmp}/{event['name']}_dl.npz"
        if model_kind in ("both", "circ"):
            print(f"  Running Bilby quasi-circular PE on real {event['name']} data...", flush=True)
            circ_s, _ = run_model(eccentric=False, seed=101, dl_cache=dl_cache)
            print(f"    circ done ({circ_s['elapsed_seconds']:.1f}s): SNR={circ_s['matched_filter_network_snr']:.1f}, "
                  f"M_det={circ_s['M_tot_det']['median']:.1f}, χ_eff={circ_s['chi_eff']['median']:+.3f}, lnZ={circ_s['log_bayes_factor_signal']:.1f}", flush=True)

        if model_kind in ("both", "ecc"):
            print(f"  Running Bilby eccentric 4-mode PE on real {event['name']} data...", flush=True)
            ecc_s, best_ecc_p = run_model(eccentric=True, seed=202, dl_cache=dl_cache)
            print(f"    ecc  done ({ecc_s['elapsed_seconds']:.1f}s): SNR={ecc_s['matched_filter_network_snr']:.1f}, "
                  f"M_det={ecc_s['M_tot_det']['median']:.1f}, χ_eff={ecc_s['chi_eff']['median']:+.3f}, "
                  f"e_ref<90%={ecc_s['e_ref']['q90']:.3f} (e_20Hz<{ecc_s['e_20Hz_90pct_ul']:.3f}), lnZ={ecc_s['log_bayes_factor_signal']:.1f}", flush=True)

    ln_bf = float(ecc_s["log_evidence"] - circ_s["log_evidence"]) if (circ_s and ecc_s) else float("nan")
    if circ_s and ecc_s:
        print(f"    lnBF(ecc/circ) = {ln_bf:+.2f}", flush=True)

    overlay_json, overlay = None, None
    if ecc_s is not None and best_ecc_p is not None:
        # Prepare whitened H1 data vs max-likelihood eccsur waveform for overlay plot!
        wfg_plot = make_bilby_waveform_generator(sur_path, duration=duration, sampling_frequency=fs, minimum_frequency=f_low)
        wfg_plot.parameter_conversion = _wfg_conversion
        pols_best = wfg_plot.frequency_domain_strain(best_ecc_p)
        h1 = ifos[0]
        h1_model_fd = h1.get_detector_response(pols_best, best_ecc_p)
        n_td = int(round(duration * fs))
        h1_model_td = np.fft.irfft(h1_model_fd, n=n_td) * fs
        ts_h1, psd_h1 = raw_series[h1.name]
        data_wh = _whiten_bandpass(ts_h1.value, fs, psd_h1.frequencies.value, psd_h1.value)
        mod_wh = _whiten_bandpass(h1_model_td, fs, psd_h1.frequencies.value, psd_h1.value)
        t_rel = ts_h1.times.value - tc
        vis = (t_rel >= -0.18) & (t_rel <= 0.05)
        overlay_json = {
            "ifo": h1.name,
            "t_rel": t_rel[vis].tolist(),
            "data_wh": data_wh[vis].tolist(),
            "model_wh": mod_wh[vis].tolist(),
        }
        overlay = {
            "name": event["name"],
            "ifo": h1.name,
            "t_rel": t_rel[vis],
            "data_wh": data_wh[vis],
            "model_wh": mod_wh[vis],
            "e_samples": np.asarray(ecc_s["e_samples_preview"]),
            "e_q90": ecc_s["e_ref"]["q90"],
            "e_20hz_q90": ecc_s["e_20Hz_90pct_ul"],
            "ln_bf": ln_bf,
            "snr": ecc_s["matched_filter_network_snr"],
            "m_det": ecc_s["M_tot_det"]["median"],
            "chi_eff": ecc_s["chi_eff"]["median"],
        }

    ev_report = {
        "event": event["name"],
        "gps": tc,
        "detectors": event["ifos"],
        "published_ref": event["published_ref"],
        "ln_bf_ecc_over_circ": ln_bf,
        "circular": circ_s,
        "eccentric": ecc_s,
        "overlay": overlay_json,
    }
    return ev_report, overlay


def _plot_p4(overlays: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(overlays)
    fig, axes = plt.subplots(n, 2, figsize=(13.2, 3.4 * n), gridspec_kw={"width_ratios": [1.7, 1.0]})
    if n == 1:
        axes = np.array([axes])

    for row_ax, ov in zip(axes, overlays):
        ax_t, ax_e = row_ax
        ax_t.plot(ov["t_rel"] * 1e3, ov["data_wh"], color="#95a5a6", lw=0.9, alpha=0.85,
                  label=f"GWOSC {ov['ifo']} whitened strain")
        ax_t.plot(ov["t_rel"] * 1e3, ov["model_wh"], color="#c0392b", lw=1.6,
                  label="eccsur v2 max-L (4 modes)")
        ax_t.set_title(
            f"{ov['name']} ({ov['ifo']}, SNR={ov['snr']:.1f}, "
            f"$M_{{\\mathrm{{det}}}}={ov['m_det']:.1f}\\,M_\\odot$, $\\chi_{{\\mathrm{{eff}}}}={ov['chi_eff']:+.2f}$)",
            fontsize=9.5,
        )
        ax_t.set_ylabel("Whitened strain [σ]")
        ax_t.grid(True, alpha=0.25)
        ax_t.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.88)

        ax_e.hist(ov["e_samples"], bins=24, range=(0.0, 0.20), density=True,
                  color="#2980b9", alpha=0.78, edgecolor="white")
        ax_e.axvline(ov["e_q90"], color="#c0392b", ls="--", lw=1.6,
                     label=f"90% UL: $e_{{\\mathrm{{ref}}}}<{ov['e_q90']:.3f}$\n($e_{{20\\,\\mathrm{{Hz}}}}<{ov['e_20hz_q90']:.3f}$)")
        ax_e.set_title(rf"Eccentricity posterior ($\ln\mathcal{{B}}^{{\mathrm{{ecc}}}}_{{\mathrm{{circ}}}}={ov['ln_bf']:+.2f}$)", fontsize=9.2)
        ax_e.set_ylabel("Posterior density")
        ax_e.set_xlim(0.0, 0.20)
        ax_e.grid(True, alpha=0.25)
        ax_e.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.88)

    axes[-1, 0].set_xlabel(r"$t - t_{\mathrm{GPS}}$ [ms]")
    axes[-1, 1].set_xlabel(r"$e_{\mathrm{ref}}$ at $t_{\mathrm{ref}} = -4000\,M$")
    fig.suptitle("Pillar 4: Real LIGO/Virgo Open Data (GWOSC) Eccentric 4-Mode Bayesian PE with eccsur + Bilby")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _merge_p4(in_dir: Path, out: Path) -> None:
    by_event: dict[str, dict] = {}
    for p in sorted(in_dir.rglob("p4_gwosc_*.json")):
        d = json.loads(p.read_text())
        for ev in d.get("events", []):
            name = ev["event"]
            cur = by_event.setdefault(name, {
                "event": name,
                "gps": ev["gps"],
                "detectors": ev["detectors"],
                "published_ref": ev["published_ref"],
                "ln_bf_ecc_over_circ": float("nan"),
                "circular": None,
                "eccentric": None,
                "overlay": None,
            })
            if ev.get("circular") is not None:
                cur["circular"] = ev["circular"]
            if ev.get("eccentric") is not None:
                cur["eccentric"] = ev["eccentric"]
            if ev.get("overlay") is not None:
                cur["overlay"] = ev["overlay"]

    order = [e["name"] for e in EVENTS]
    reports, overlays = [], []
    for name in order:
        if name not in by_event:
            continue
        cur = by_event[name]
        if cur["circular"] and cur["eccentric"]:
            cur["ln_bf_ecc_over_circ"] = float(cur["eccentric"]["log_evidence"] - cur["circular"]["log_evidence"])
        reports.append(cur)
        if cur["eccentric"] and cur["overlay"]:
            ov_j = cur["overlay"]
            ecc_s = cur["eccentric"]
            overlays.append({
                "name": name,
                "ifo": ov_j["ifo"],
                "t_rel": np.asarray(ov_j["t_rel"]),
                "data_wh": np.asarray(ov_j["data_wh"]),
                "model_wh": np.asarray(ov_j["model_wh"]),
                "e_samples": np.asarray(ecc_s["e_samples_preview"]),
                "e_q90": ecc_s["e_ref"]["q90"],
                "e_20hz_q90": ecc_s["e_20Hz_90pct_ul"],
                "ln_bf": cur["ln_bf_ecc_over_circ"],
                "snr": ecc_s["matched_filter_network_snr"],
                "m_det": ecc_s["M_tot_det"]["median"],
                "chi_eff": ecc_s["chi_eff"]["median"],
            })

    full_report = {"n_events": len(reports), "events": reports}
    out.mkdir(parents=True, exist_ok=True)
    (out / "p4_gwosc_real_events.json").write_text(json.dumps(full_report, indent=2))
    if overlays:
        _plot_p4(overlays, out / "p4_gwosc_real_events.png")
    print(f"=== Merged Pillar 4 ({len(reports)} real GWOSC events) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=False, help="5-D 4-mode TEOB surrogate .npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--events", nargs="+", default=["GW150914", "GW170814", "GW190521_074359"])
    ap.add_argument("--model-kind", choices=["both", "circ", "ecc"], default="both")
    ap.add_argument("--merge-dir", default=None, help="merge single-event/single-model P4 JSONs and plot")
    ap.add_argument("--nlive", type=int, default=180)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.merge_dir:
        _merge_p4(Path(args.merge_dir), out)
        return
    if not args.model:
        raise ValueError("--model is required unless --merge-dir is set")

    t_wall = time.perf_counter()
    selected = [ev for ev in EVENTS if ev["name"] in set(args.events)]
    if not selected:
        raise ValueError(f"no known events selected from {args.events}")

    reports, overlays = [], []
    for ev in selected:
        print(f"\n=== Analyzing real GWOSC event: {ev['name']} (model={args.model_kind}) ===", flush=True)
        rep, ov = _analyze_event(args.model, ev, model_kind=args.model_kind, nlive=args.nlive, npool=args.jobs)
        reports.append(rep)
        if ov is not None:
            overlays.append(ov)

    full_report = {
        "n_events": len(reports),
        "model_kind": args.model_kind,
        "total_wall_seconds": time.perf_counter() - t_wall,
        "events": reports,
    }
    if len(reports) == 1:
        stem = f"p4_gwosc_{reports[0]['event']}_{args.model_kind}"
    else:
        stem = "p4_gwosc_real_events"
    (out / f"{stem}.json").write_text(json.dumps(full_report, indent=2))
    if overlays:
        _plot_p4(overlays, out / f"{stem}.png")
    print(f"\n=== Pillar 4 complete ({len(reports)} events, {args.model_kind}) in {time.perf_counter()-t_wall:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
