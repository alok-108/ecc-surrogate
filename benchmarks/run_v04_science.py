"""End-to-end v0.4.0 scientific benchmark suite on TEOBResumS-Dalí (or toy for smoke testing).

Runs four experiments in one reproducible script:
  A. 5-D aligned-spin multi-mode surrogate: (2,2), (2,1), (3,3), (4,4) on q in [1, 3],
     chi1, chi2 in [-0.5, 0.5], e_ref <= 0.20, free anomaly at t_ref = -4000 M.
  B. Controlled comparison of LOO-guided adaptive enrichment vs uniform Sobol at equal
     total training budget on the same held-out test set.
  C. Residual eccentricity measurability across aLIGO, LIGO A+ (LIGO-India), CE, and
     ET-D; higher-mode degeneracy breaking vs inclination; Cutler-Vallisneri circular-
     template spin bias Delta chi_eff(e_res).
  D. Zero-inverse-crime relative-binning Bayesian injection-recovery of a held-out
     TEOBResumS-Dalí waveform (plus a quasi-circular e=0 null check) compared against
     analytical Fisher 1-sigma widths.

Usage:
    python benchmarks/run_v04_science.py --out results/v04 --jobs 4
    python benchmarks/run_v04_science.py --backend toy --out results/toy_smoke --jobs 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from eccsur import (
    FrequencyDomainLikelihood,
    ParamSpace,
    RelativeBinningLikelihood,
    Surrogate,
    WaveformSet,
    cutler_vallisneri_bias,
    distinguishability_threshold,
    fisher_analysis,
    generate_set,
    refine_dataset,
    sample_posterior,
    time_grid,
    validate,
)
from eccsur.generators import MTSUN_SI, check_eccentric_support, generate
from eccsur.likelihood import plot_pe_recovery
from eccsur.measurability import _make_grid, _resolve_detector, inner_product, plot_measurability_summary


def _waveform_to_fd(wf, total_mass: float, t_phys: np.ndarray, window: np.ndarray, n_fft: int,
                    *, m_scale: float, inclination: float | None = None, phi_ref: float = 0.0) -> np.ndarray:
    """Convert an arbitrary Waveform (e.g. genuine TEOBResumS-Dalí) onto the fixed FD grid."""
    t_m = np.clip(t_phys / (total_mass * MTSUN_SI), wf.t[0], wf.t[-1])
    amp22 = CubicSpline(wf.t, wf.amp)(t_m)
    phi22 = CubicSpline(wf.t, wf.phase)(t_m)
    h22 = amp22 * np.exp(-1j * phi22)
    if inclination is None:
        h_t = (np.sqrt(5.0 / (4.0 * np.pi)) * np.exp(2j * phi_ref) * h22).real
    else:
        from eccsur.modes import synthesize_polarizations

        md = {(2, 2): h22}
        if wf.higher_modes:
            for (l, m), h_lm in wf.higher_modes.items():
                h_co = h_lm * np.exp(1j * (0.5 * m) * wf.phase)
                re = CubicSpline(wf.t, h_co.real)(t_m)
                im = CubicSpline(wf.t, h_co.imag)(t_m)
                md[(l, m)] = (re + 1j * im) * np.exp(-1j * (0.5 * m) * phi22)
        h_t, _ = synthesize_polarizations(md, inclination, phi_ref)
    dt_s = float(t_phys[1] - t_phys[0])
    return np.fft.rfft((total_mass / m_scale) * h_t * window, n=n_fft) * dt_s


def _make_true_injection_likelihood(sur: Surrogate, true_wf, total_mass: float,
                                    *, snr: float, psd: str, f_low: float | None = None,
                                    inclination: float | None = None, dm_margin: float = 0.08):
    """Build a zero-inverse-crime FrequencyDomainLikelihood whose data is ``true_wf``."""
    psd_fn, f_lo, det_key, _ = _resolve_detector(psd, f_low)
    t_phys, window, n_fft, freqs, df = _make_grid(sur, total_mass, dm_margin=dm_margin)
    band = freqs >= f_lo
    inv_psd = np.zeros_like(freqs)
    inv_psd[band] = 1.0 / psd_fn(freqs[band])

    h_true = _waveform_to_fd(true_wf, total_mass, t_phys, window, n_fft,
                             m_scale=total_mass, inclination=inclination)
    raw_snr = float(np.sqrt(inner_product(h_true, h_true, inv_psd, df)))
    amp_scale = float(snr) / raw_snr
    like = FrequencyDomainLikelihood(
        sur, amp_scale * h_true, t_phys, window, n_fft, freqs, inv_psd, df,
        m_scale=total_mass, amp_scale=amp_scale, inclination=inclination,
    )
    return like, {"detector": det_key, "f_low_hz": f_lo, "snr": snr}


def _plot_adaptive_comparison(rep_base: dict, rep_unif: dict, rep_adap: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        f"Base Sobol\n(N={rep_base['n_train']})",
        f"Uniform Sobol\n(N={rep_unif['n_train']})",
        f"LOO-Adaptive\n(N={rep_adap['n_train']})",
    ]
    reps = [rep_base, rep_unif, rep_adap]
    keys = [
        ("mismatch_white", "(2,2)\nwhite"),
        ("mismatch_psd_60Msun", "(2,2)\naLIGO 60 Msun"),
        ("mismatch_mode_33", "(3,3)\nwhite"),
        ("mismatch_mode_44", "(4,4)\nwhite"),
        ("mismatch_pol60_60Msun", "4-mode pol (60 deg)\naLIGO 60 Msun"),
        ("mismatch_pol90_60Msun", "4-mode pol (90 deg)\naLIGO 60 Msun"),
    ]
    keys = [(k, lbl) for k, lbl in keys if k in rep_adap["summary"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(keys))
    width = 0.25
    colors = ["#7f8c8d", "#2980b9", "#27ae60"]
    for ax, stat, title in zip(axes, ("median", "max"), ("Median mismatch", "Worst-case (max) mismatch")):
        for j, (rep, lbl, col) in enumerate(zip(reps, labels, colors)):
            vals = [rep["summary"][k][stat] for k, _ in keys]
            ax.bar(x + (j - 1) * width, vals, width, label=lbl, color=col, alpha=0.88)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in keys], fontsize=8.5)
        ax.set_ylabel("Mismatch")
        ax.set_title(title)
        ax.grid(True, which="both", axis="y", alpha=0.3)
        ax.legend(fontsize=8, frameon=False)

    fig.suptitle("5-D Aligned-Spin Multi-Mode Surrogate: Uniform Sobol vs LOO-Adaptive Enrichment")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["teob", "toy"], default="teob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-base", type=int, default=1800)
    ap.add_argument("--n-add", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--pe-steps", type=int, default=260)
    ap.add_argument("--pe-burn", type=int, default=90)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()

    modes = ((2, 2), (2, 1), (3, 3), (4, 4))
    if args.backend == "teob":
        check_eccentric_support(0.004)
        gen_space = ParamSpace(
            {"q": (1.0, 3.0), "chi1": (-0.5, 0.5), "chi2": (-0.5, 0.5),
             "ecc": (0.0, 0.30), "anomaly": (0.0, 2.0 * np.pi)},
            periodic=("anomaly",),
        )
        grid = time_grid(-4000.0, 50.0, 1.0)
        gen_kwargs = {"f0": 0.004, "ecc_freq": 3}
        ref = {"t_ref": -4000.0, "method": "residual_frequency"}
        ecc_max = 0.20
        fit_kw = dict(spin_basis="eff", tune_scales=True, tune_points=800, hm_rtol=1e-4)
        masses_val = [60.0, 120.0]
        masses_meas = [35.0, 45.0, 60.0, 80.0, 100.0, 120.0]
        fid_point = {"q": 2.0, "chi1": 0.2, "chi2": -0.1, "ecc": 0.0, "anomaly": 0.0}
    else:
        gen_space = ParamSpace(
            {"q": (1.0, 2.5), "ecc": (0.0, 0.18), "anomaly": (0.0, 2.0 * np.pi)},
            {"chi1": 0.0, "chi2": 0.0},
            periodic=("anomaly",),
        )
        grid = time_grid(-600.0, 0.0, 1.0)
        gen_kwargs = {"f0": 0.008, "dt": 0.5}
        ref = {"t_ref": -600.0, "method": "residual_frequency"}
        ecc_max = 0.14
        fit_kw = dict(tune_scales=True, tune_points=200, hm_rtol=1e-4)
        masses_val = [60.0, 120.0]
        masses_meas = [60.0, 80.0, 100.0, 120.0]
        fid_point = {"q": 1.8, "ecc": 0.0, "anomaly": 0.0}

    # --- Held-out test set ---
    print(f"=== [1/4] Generating held-out multi-mode test set ({args.n_test} pts) ===", flush=True)
    X_test = gen_space.sample(args.n_test, "uniform", seed=12345)
    test = generate_set(gen_space, X_test, args.backend, grid, gen_kwargs, n_jobs=args.jobs,
                        reference=ref, ecc_max=ecc_max, modes=modes)

    # --- Base training set (Sobol + corners + circular anchors) ---
    print(f"=== [2/4] Generating base multi-mode training set (requested {args.n_base}) ===", flush=True)
    X_base = gen_space.sample(args.n_base, "sobol", seed=1, include_corners=True)
    n_circ = max(4, int(round(0.05 * len(X_base))))
    Xc = gen_space.sample(n_circ, "sobol", seed=1001)
    Xc[:, gen_space.names.index("ecc")] = 0.0
    X_base = np.vstack([X_base, Xc])
    tr_base = generate_set(gen_space, X_base, args.backend, grid, gen_kwargs, n_jobs=args.jobs,
                           reference=ref, ecc_max=ecc_max, modes=modes)
    sur_base = Surrogate.fit(tr_base, **fit_kw)
    rep_base = validate(sur_base, test, total_mass=masses_val)
    (out / "multimode_base.json").write_text(json.dumps(rep_base, indent=2))
    print(f"  Base N={len(tr_base)}: white median={rep_base['summary']['mismatch_white']['median']:.2e}, "
          f"max={rep_base['summary']['mismatch_white']['max']:.2e}", flush=True)

    # --- Experiment B: Uniform Sobol vs LOO-Guided Adaptive Enrichment (equal budget) ---
    print(f"=== [2b/4] Uniform Sobol (+{args.n_add}) vs LOO-Adaptive (2 x {args.n_add // 2}) ===", flush=True)
    X_unif_extra = gen_space.sample(args.n_add, "sobol", seed=202)
    tr_unif_extra = generate_set(gen_space, X_unif_extra, args.backend, grid, gen_kwargs, n_jobs=args.jobs,
                                 reference=ref, ecc_max=ecc_max, modes=modes)
    tr_unif = WaveformSet.concat([tr_base, tr_unif_extra])
    sur_unif = Surrogate.fit(tr_unif, **fit_kw)
    rep_unif = validate(sur_unif, test, total_mass=masses_val)
    (out / "multimode_uniform.json").write_text(json.dumps(rep_unif, indent=2))
    print(f"  Uniform N={len(tr_unif)}: white median={rep_unif['summary']['mismatch_white']['median']:.2e}, "
          f"max={rep_unif['summary']['mismatch_white']['max']:.2e}", flush=True)

    # Two rounds of LOO-guided adaptive refinement.
    half_add = max(4, args.n_add // 2)
    tr_r1, diag_r1 = refine_dataset(tr_base, sur_base, half_add, n_jobs=args.jobs, beta=0.5, seed=31)
    sur_r1 = Surrogate.fit(tr_r1, **fit_kw)
    tr_adap, diag_r2 = refine_dataset(tr_r1, sur_r1, args.n_add - half_add, n_jobs=args.jobs, beta=0.5, seed=32)
    sur_adap = Surrogate.fit(tr_adap, **fit_kw)
    rep_adap = validate(sur_adap, test, total_mass=masses_val)
    (out / "multimode_adaptive.json").write_text(json.dumps(rep_adap, indent=2))
    (out / "adaptive_diagnostics.json").write_text(json.dumps({"round1": diag_r1, "round2": diag_r2}, indent=2))
    print(f"  Adaptive N={len(tr_adap)}: white median={rep_adap['summary']['mismatch_white']['median']:.2e}, "
          f"max={rep_adap['summary']['mismatch_white']['max']:.2e}", flush=True)

    _plot_adaptive_comparison(rep_base, rep_unif, rep_adap, out / "multimode_adaptive_comparison.png")

    # Pick whichever full-budget model has lower white max mismatch for downstream physics studies.
    sur_best = sur_adap if rep_adap["summary"]["mismatch_white"]["max"] <= rep_unif["summary"]["mismatch_white"]["max"] else sur_unif
    sur_best.save(out / "surrogate_v04_multimode.npz")

    # --- Experiment C: Residual Eccentricity Measurability & Cutler-Vallisneri Spin Bias ---
    print("=== [3/4] Residual eccentricity measurability & Cutler-Vallisneri spin bias ===", flush=True)
    mass_sweep: dict[str, list[dict]] = {}
    for det in ("aligo", "aplus", "ce", "et_d"):
        rows = []
        for m in masses_meas:
            res = fisher_analysis(sur_best, fid_point, m, snr=20.0, psd=det)
            dist = distinguishability_threshold(sur_best, fid_point, m, snr=20.0, psd=det)
            row = res.to_dict()
            row["e_distinguishable_3sigma"] = dist["e_distinguishable"]
            rows.append(row)
        mass_sweep[det] = rows

    # Higher-mode degeneracy breaking across inclination for unequal mass q=2.5 (or 2.2 toy).
    hm_pt = {**fid_point, "q": 2.5 if args.backend == "teob" else 2.2, "ecc": 0.04, "anomaly": 1.0}
    hm_comp = []
    for deg in (0.0, 30.0, 45.0, 60.0, 75.0, 85.0):
        rad = float(np.deg2rad(deg))
        r22 = fisher_analysis(sur_best, hm_pt, 80.0, snr=20.0, psd="aplus", inclination=rad, use_modes=((2, 2),))
        rhm = fisher_analysis(sur_best, hm_pt, 80.0, snr=20.0, psd="aplus", inclination=rad, use_modes=sur_best.modes)
        hm_comp.append({
            "inclination_deg": deg,
            "sigma_e_22": r22.sigma_e,
            "sigma_e_hm": rhm.sigma_e,
            "improvement_factor": r22.sigma_e / max(rhm.sigma_e, 1e-30),
            "sigma_chieff_22": r22.sigma.get("chi_eff"),
            "sigma_chieff_hm": rhm.sigma.get("chi_eff"),
        })

    bias_es = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16] if args.backend == "teob" else [0.0, 0.01, 0.02, 0.04, 0.08]
    bias_aligo = cutler_vallisneri_bias(sur_best, fid_point, bias_es, 60.0, snr=20.0, psd="aligo")
    bias_aplus = cutler_vallisneri_bias(sur_best, fid_point, bias_es, 60.0, snr=20.0, psd="aplus")

    meas_report = {
        "backend": args.backend,
        "fiducial_point": fid_point,
        "hm_point": hm_pt,
        "snr": 20.0,
        "mass_sweep": mass_sweep,
        "hm_comparison": hm_comp,
        "cutler_vallisneri_aligo": bias_aligo,
        "cutler_vallisneri_aplus": bias_aplus,
    }
    (out / "measurability_report.json").write_text(json.dumps(meas_report, indent=2))
    plot_measurability_summary(mass_sweep, bias_aplus, out / "measurability_summary.png", hm_comparison=hm_comp)

    # --- Experiment D: Zero-Inverse-Crime Relative-Binning Bayesian Injection-Recovery ---
    print("=== [4/4] Zero-inverse-crime relative-binning Bayesian PE recovery ===", flush=True)
    # Pick a genuine held-out waveform from ``test`` near e_ref ~ 0.06 and interior q/spins.
    ecc_col = test.space.names.index("ecc")
    q_col = test.space.names.index("q")
    scores = np.abs(test.params[:, ecc_col] - 0.06) + 0.1 * np.abs(test.params[:, q_col] - 1.8)
    inj_i = int(np.argmin(scores))
    inj_wf = test.waveform(inj_i)
    inj_truth = dict(zip(test.space.names, map(float, test.params[inj_i])))
    inj_mass = 60.0
    inj_snr = 25.0

    exact_like, inj_meta = _make_true_injection_likelihood(
        sur_best, inj_wf, inj_mass, snr=inj_snr, psd="aplus"
    )
    rb_like = RelativeBinningLikelihood(exact_like, inj_truth, inj_mass, n_bins=96)

    # Accuracy & timing benchmark of Relative Binning vs Exact FD likelihood.
    trial = {**inj_truth, "ecc": min(ecc_max * 0.98, inj_truth["ecc"] + 0.005)}
    t0 = time.perf_counter()
    ll_ex = exact_like.log_likelihood(trial, inj_mass * 1.003)
    dt_ex = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    ll_rb = rb_like.log_likelihood(trial, inj_mass * 1.003)
    dt_rb = (time.perf_counter() - t0) * 1e3

    fisher_inj = fisher_analysis(
        sur_best, inj_truth, inj_mass, snr=inj_snr, psd="aplus", include_extrinsic=False
    )
    t0 = time.perf_counter()
    pe_ecc = sample_posterior(
        rb_like, inj_truth, inj_mass, vary_extrinsic=False,
        n_walkers=24, n_steps=args.pe_steps, burn_in=args.pe_burn, seed=7,
    )
    pe_seconds = time.perf_counter() - t0
    plot_pe_recovery(pe_ecc, {**inj_truth, "M_tot": inj_mass}, out / "pe_recovery_ecc.png",
                     fisher_sigma=fisher_inj.sigma)

    # Null quasi-circular injection directly from the underlying waveform backend.
    circ_pars = {**gen_kwargs, **fid_point, "ecc": 0.0, "anomaly": 0.0, "modes": modes}
    circ_true_wf = generate(args.backend, **circ_pars).resample(grid)
    exact_null, _ = _make_true_injection_likelihood(
        sur_best, circ_true_wf, inj_mass, snr=inj_snr, psd="aplus"
    )
    rb_null = RelativeBinningLikelihood(exact_null, fid_point, inj_mass, n_bins=96)
    pe_null = sample_posterior(
        rb_null, fid_point, inj_mass, vary_extrinsic=False,
        n_walkers=24, n_steps=args.pe_steps, burn_in=args.pe_burn, seed=9,
    )

    pe_report = {
        "backend": args.backend,
        "injection_truth": {**inj_truth, "M_tot": inj_mass},
        "injection_meta": inj_meta,
        "zero_inverse_crime": True,
        "rb_n_bins": rb_like.n_bins,
        "rb_vs_exact": {"exact_ll": ll_ex, "rb_ll": ll_rb, "abs_diff": abs(ll_ex - ll_rb),
                        "exact_ms": dt_ex, "rb_ms": dt_rb},
        "ecc_recovery": {
            "elapsed_seconds": pe_seconds,
            "acceptance_fraction": pe_ecc["acceptance_fraction"],
            "posterior_summary": pe_ecc["summary"],
            "fisher_sigma": fisher_inj.sigma,
        },
        "null_recovery": {
            "acceptance_fraction": pe_null["acceptance_fraction"],
            "posterior_summary": pe_null["summary"],
        },
        "total_wall_seconds": time.perf_counter() - t_wall,
    }
    (out / "pe_recovery_report.json").write_text(json.dumps(pe_report, indent=2))
    print(f"=== Done in {time.perf_counter() - t_wall:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
