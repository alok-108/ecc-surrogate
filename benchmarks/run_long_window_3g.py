"""Long-window (-8000 M) TEOBResumS-Dalí surrogate & 3G low-frequency measurability study.

Extends the surrogate inspiral duration from 4000 M to 8000 M (f0 = 0.0022, dt = 2 M ->
4026 samples, reaching f_start ~ 14 Hz at 60 Msun and ~ 7 Hz at 120 Msun) and quantifies:
  1. Accuracy, DEIM/EIM empirical time nodes, and speed of the 8000 M TEOBResumS-Dalí surrogate.
  2. Exact improvement in 3-sigma residual eccentricity detectability ``e_min`` when doubling
     inspiral coverage from 4000 M to 8000 M across aLIGO, LIGO A+ (LIGO-India), Cosmic
     Explorer (40 km), and Einstein Telescope (ET-D).

Usage:
    python benchmarks/run_long_window_3g.py --out results/long_window_3g --jobs 4
    python benchmarks/run_long_window_3g.py --backend toy --out results/toy_lw --n-train 96 --n-test 24
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eccsur import ParamSpace, Surrogate, fisher_analysis, generate_set, time_grid, validate
from eccsur.generators import check_eccentric_support


def _plot_long_window(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    colors = {"aligo": "#2c3e50", "aplus": "#1f77b4", "ce": "#e67e22", "et_d": "#27ae60"}

    # Panel A: e_min(3 sigma, 20 Hz) for 4000 M (dashed) vs 8000 M (solid) across detectors
    ax = axes[0]
    for det in ("aligo", "aplus", "ce", "et_d"):
        r4 = report["measurability_4000M"][det]
        r8 = report["measurability_8000M"][det]
        m4 = [r["total_mass"] for r in r4]
        m8 = [r["total_mass"] for r in r8]
        e4 = [r["e_min_3sigma_20hz"] for r in r4]
        e8 = [r["e_min_3sigma_20hz"] for r in r8]
        c = colors[det]
        lbl = r8[0]["detector_label"]
        ax.semilogy(m4, e4, "s--", color=c, alpha=0.45, lw=1.2)
        ax.semilogy(m8, e8, "o-", color=c, lw=1.9, label=lbl)
    ax.set_xlabel(r"Total mass $M_{\mathrm{tot}}\;[M_\odot]$")
    ax.set_ylabel(r"$3\sigma$ minimum measurable $e(20\;\mathrm{Hz})$ (SNR=20)")
    ax.set_title("Long window 8000 M (solid) vs 4000 M (dashed)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)

    # Panel B: DEIM/EIM empirical time-node density over [-8000, +50] M
    ax2 = axes[1]
    t_amp = np.asarray(report["eim_8000M"]["amp_times"], dtype=float)
    t_ph = np.asarray(report["eim_8000M"]["phase_times"], dtype=float)
    bins = np.linspace(min(t_amp.min(), t_ph.min()), max(t_amp.max(), t_ph.max()), 32)
    ax2.hist(t_amp, bins=bins, alpha=0.6, color="#2980b9", label=f"Amp EIM nodes (k={len(t_amp)})")
    ax2.hist(t_ph, bins=bins, alpha=0.55, color="#e67e22", label=f"Phase EIM nodes (k={len(t_ph)})")
    ax2.set_xlabel(r"Empirical node time $t - t_{\mathrm{peak}}\;[M]$")
    ax2.set_ylabel("Nodes per bin")
    ax2.set_title("DEIM/EIM temporal node distribution (8000 M)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, frameon=False)

    fig.suptitle("Long-Window (-8000 M) TEOBResumS-Dalí Surrogate: 3G Sensitivity & Empirical Time Nodes")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["teob", "toy"], default="teob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-test", type=int, default=96)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.backend == "teob":
        check_eccentric_support(0.004)
        gen_space = ParamSpace(
            {"q": (1.0, 3.0), "ecc": (0.0, 0.25), "anomaly": (0.0, 2.0 * np.pi)},
            {"chi1": 0.0, "chi2": 0.0},
            periodic=("anomaly",),
        )
        grid_8k = time_grid(-8000.0, 50.0, 2.0)
        grid_4k = time_grid(-4000.0, 50.0, 1.0)
        kw_8k = {"f0": 0.0022, "ecc_freq": 3}
        kw_4k = {"f0": 0.004, "ecc_freq": 3}
        ref_8k = {"t_ref": -8000.0, "method": "residual_frequency"}
        ref_4k = {"t_ref": -4000.0, "method": "residual_frequency"}
        ecc_max_8k = 0.20
        ecc_max_4k = 0.20
        masses = [40.0, 60.0, 80.0, 100.0, 120.0, 160.0]
        fid = {"q": 2.0, "ecc": 0.0, "anomaly": 0.0}
    else:
        gen_space = ParamSpace(
            {"q": (1.0, 2.5), "ecc": (0.0, 0.18), "anomaly": (0.0, 2.0 * np.pi)},
            {"chi1": 0.0, "chi2": 0.0},
            periodic=("anomaly",),
        )
        grid_8k = time_grid(-1000.0, 0.0, 2.0)
        grid_4k = time_grid(-500.0, 0.0, 1.0)
        kw_8k = {"f0": 0.0065, "dt": 0.5}
        kw_4k = {"f0": 0.0085, "dt": 0.5}
        ref_8k = {"t_ref": -1000.0, "method": "residual_frequency"}
        ref_4k = {"t_ref": -500.0, "method": "residual_frequency"}
        ecc_max_8k = 0.14
        ecc_max_4k = 0.14
        masses = [60.0, 80.0, 100.0, 120.0]
        fid = {"q": 1.8, "ecc": 0.0, "anomaly": 0.0}

    X_tr = gen_space.sample(args.n_train, "sobol", seed=1, include_corners=True)
    Xc = gen_space.sample(max(4, int(round(0.05 * len(X_tr)))), "sobol", seed=1001)
    Xc[:, gen_space.names.index("ecc")] = 0.0
    X_tr = np.vstack([X_tr, Xc])
    X_te = gen_space.sample(args.n_test, "uniform", seed=777)

    print(f"=== [1/2] Building long-window (-8000 M) surrogate (N={args.n_train}) ===", flush=True)
    tr8 = generate_set(gen_space, X_tr, args.backend, grid_8k, kw_8k, n_jobs=args.jobs,
                       reference=ref_8k, ecc_max=ecc_max_8k)
    te8 = generate_set(gen_space, X_te, args.backend, grid_8k, kw_8k, n_jobs=args.jobs,
                       reference=ref_8k, ecc_max=ecc_max_8k)
    sur8 = Surrogate.fit(tr8, tune_scales=True)
    rep8 = validate(sur8, te8, total_mass=[60.0, 120.0])
    eim8 = sur8.empirical_nodes()
    print(f"  8000 M (N={len(tr8)}): white med={rep8['summary']['mismatch_white']['median']:.2e}, "
          f"max={rep8['summary']['mismatch_white']['max']:.2e}, "
          f"ranks={sur8.amp_basis.rank}/{sur8.phase_basis.rank}, "
          f"single={rep8['timing']['surrogate_seconds_single_call']*1e3:.2f} ms", flush=True)

    print(f"=== [2/2] Building baseline (-4000 M) surrogate for controlled 3G comparison ===", flush=True)
    tr4 = generate_set(gen_space, X_tr, args.backend, grid_4k, kw_4k, n_jobs=args.jobs,
                       reference=ref_4k, ecc_max=ecc_max_4k)
    sur4 = Surrogate.fit(tr4, tune_scales=True)

    meas_4k, meas_8k = {}, {}
    for det in ("aligo", "aplus", "ce", "et_d"):
        meas_4k[det] = [fisher_analysis(sur4, fid, m, snr=20.0, psd=det).to_dict() for m in masses]
        meas_8k[det] = [fisher_analysis(sur8, fid, m, snr=20.0, psd=det).to_dict() for m in masses]

    report = {
        "backend": args.backend,
        "validation_8000M": {k: v for k, v in rep8.items() if k != "rows"},
        "eim_8000M": {
            "amp_rank": int(len(eim8["amp_times"])),
            "phase_rank": int(len(eim8["phase_times"])),
            "amp_times": eim8["amp_times"].tolist(),
            "phase_times": eim8["phase_times"].tolist(),
        },
        "measurability_4000M": meas_4k,
        "measurability_8000M": meas_8k,
        "wall_seconds": time.perf_counter() - t0,
    }
    (out / "long_window_3g_report.json").write_text(json.dumps(report, indent=2))
    _plot_long_window(report, out / "long_window_3g.png")
    print(f"Saved long-window 3G report in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
