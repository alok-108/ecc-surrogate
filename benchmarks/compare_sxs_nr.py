"""Three-way waveform systematics benchmark: SXS Numerical Relativity vs TEOBResumS-Dalí vs eccsur.

Downloads public eccentric BBH Numerical Relativity waveforms from the SXS catalog (via the
official ``sxs`` package) inside our 5-D aligned-spin parameter box, builds (or loads) a
real TEOBResumS-Dalí surrogate, and measures all three pairwise mismatches on the common
post-relaxation inspiral-merger-ringdown window:

  1. ``Surrogate vs TEOBResumS-Dalí`` (surrogate emulation error),
  2. ``TEOBResumS-Dalí vs SXS NR`` (underlying EOB waveform systematics),
  3. ``Surrogate vs SXS NR`` (total error against NR).

Also measures the standardised eccentricity ``e_gw`` on both SXS NR and TEOBResumS-Dalí
at the same post-relaxation reference time.

Usage:
    python benchmarks/compare_sxs_nr.py --out results/sxs_nr --jobs 4
    python benchmarks/compare_sxs_nr.py --model path/to/surrogate.npz --out results/sxs_nr
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from eccsur import (
    ParamSpace,
    Surrogate,
    generate_set,
    measure_eccentricity,
    mismatch_psd,
    mismatch_white,
    time_grid,
)
from eccsur.generators import _refine_peak, check_eccentric_support, teob_dali

# Public SXS eccentric simulations inside q in [1, 3], chi1,2 in [-0.5, 0.5], e_ref <= 0.20,
# paired with initial eccentricities near Table III of Nagar, Bonino & Rettegno (arXiv:2101.08624).
SXS_CASES = [
    {"id": "SXS:BBH:1355", "q": 1.0, "chi1": 0.0, "chi2": 0.0, "e0_guess": 0.089},
    {"id": "SXS:BBH:1356", "q": 1.0, "chi1": 0.0, "chi2": 0.0, "e0_guess": 0.150},
    {"id": "SXS:BBH:1364", "q": 2.0, "chi1": 0.0, "chi2": 0.0, "e0_guess": 0.085},
    {"id": "SXS:BBH:1365", "q": 2.0, "chi1": 0.0, "chi2": 0.0, "e0_guess": 0.110},
    {"id": "SXS:BBH:1371", "q": 3.0, "chi1": 0.0, "chi2": 0.0, "e0_guess": 0.091},
    {"id": "SXS:BBH:0089", "q": 1.0, "chi1": -0.5, "chi2": 0.0, "e0_guess": 0.072},
]


def _load_sxs_h22(sim_id: str) -> dict:
    """Load extrapolated (2,2) strain from the public SXS catalog, aligned at peak t = 0."""
    import sxs

    sim = sxs.load(sim_id)
    meta = sim.metadata
    h = sim.h if hasattr(sim, "h") else sxs.load(f"{sim_id}/Lev/rhOverM", extrapolation_order=2)
    t_raw = np.asarray(h.t, dtype=float)
    h22_raw = np.asarray(h.data[:, h.index(2, 2)], dtype=np.complex128)
    t_relax = float(getattr(meta, "relaxation_time", t_raw[0] + 150.0))

    # Discard junk radiation before relaxation_time + small safety margin.
    mask = t_raw >= (t_relax + 50.0)
    t = t_raw[mask]
    h22 = h22_raw[mask]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, h22 = t[keep], h22[keep]

    amp = np.abs(h22)
    raw_ang = np.unwrap(np.angle(h22))
    # Match eccsur / TEOBResumS convention h22 = amp * exp(-i * phase) with d(phase)/dt > 0.
    if raw_ang[-1] < raw_ang[0]:
        phase = -raw_ang
    else:
        phase = raw_ang
    t_peak = _refine_peak(t, amp)
    t_shift = t - t_peak
    phase = phase - float(CubicSpline(t_shift, phase)(0.0))

    q = float(getattr(meta, "reference_mass_ratio", 1.0))
    if q < 1.0:
        q = 1.0 / q
    s1 = getattr(meta, "reference_dimensionless_spin1", [0.0, 0.0, 0.0])
    s2 = getattr(meta, "reference_dimensionless_spin2", [0.0, 0.0, 0.0])
    chi1 = float(s1[2]) if len(s1) >= 3 else 0.0
    chi2 = float(s2[2]) if len(s2) >= 3 else 0.0

    return {
        "id": sim_id,
        "t": t_shift,
        "amp": amp,
        "phase": phase,
        "q": q,
        "chi1": chi1,
        "chi2": chi2,
        "t_start": float(t_shift[0]),
        "t_end": float(t_shift[-1]),
    }


def _match_teob_to_nr(nr: dict, sur: Surrogate, f0: float = 0.0035) -> dict:
    """Find best-fit TEOBResumS-Dalí & Surrogate waveforms for an SXS NR simulation.

    Step 1: Use the sub-millisecond surrogate to rapidly find the optimal ``(e_ref, l_ref)``
            minimising white-noise mismatch against SXS NR on the common time window.
    Step 2: Generate the matching real TEOBResumS-Dalí waveform at the same ``(q, chi1, chi2)``
            optimising ``(e0, anomaly)`` around the surrogate match, then re-evaluate the
            surrogate blindly at that TEOBResumS-Dalí waveform's exact measured ``(e_ref, l_ref)``.
    """
    q = float(np.clip(nr["q"], *sur.space.bounds["q"]))
    chi1 = float(np.clip(nr["chi1"], *sur.space.bounds["chi1"])) if "chi1" in sur.space.bounds else 0.0
    chi2 = float(np.clip(nr["chi2"], *sur.space.bounds["chi2"])) if "chi2" in sur.space.bounds else 0.0

    # Common evaluation grid: strictly inside both SXS NR (post-junk) and surrogate [-4000, +50] M.
    t_lo = max(float(sur.t[0]), float(nr["t_start"]) + 10.0)
    t_hi = min(float(sur.t[-1]), float(nr["t_end"]) - 5.0, 50.0)
    t_common = time_grid(np.ceil(t_lo), np.floor(t_hi), 1.0)
    idx_slice = (sur.t >= t_common[0] - 1e-9) & (sur.t <= t_common[-1] + 1e-9)
    t_common = sur.t[idx_slice]

    nr_amp = CubicSpline(nr["t"], nr["amp"])(t_common)
    nr_phase = CubicSpline(nr["t"], nr["phase"])(t_common)
    nr_phase = nr_phase - float(CubicSpline(t_common, nr_phase)(0.0))
    h_nr = nr_amp * np.exp(-1j * nr_phase)

    # Measure NR eccentricity at an interior time well after junk radiation.
    circ_teob = teob_dali(q=q, ecc=0.0, anomaly=0.0, chi1=chi1, chi2=chi2, f0=f0)
    t_meas = float(t_common[0] + 0.15 * (0.0 - t_common[0]))
    try:
        e_nr_arr, l_nr_arr = measure_eccentricity(
            t_common, nr_phase, t_meas, method="residual_frequency",
            circ_t=circ_teob.t - circ_teob.t_ref, circ_phase=circ_teob.phase,
        )
        e_nr_meas, l_nr_meas = float(e_nr_arr[0]), float(l_nr_arr[0])
    except Exception:
        e_nr_meas, l_nr_meas = float("nan"), float("nan")

    # Fast 2-D search over surrogate (e_ref, l_ref) to locate best match to SXS NR.
    e_hi = sur.space.bounds["ecc"][1]
    e_grid = np.linspace(0.01, min(0.19, e_hi), 25)
    l_grid = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    best_mm = 1.0
    best_el = (0.05, 0.0)
    base_p = {"q": q}
    if "chi1" in sur.space.names:
        base_p["chi1"] = chi1
        base_p["chi2"] = chi2
    for e_try in e_grid:
        pts = [{**base_p, "ecc": float(e_try), "anomaly": float(l_try)} for l_try in l_grid]
        a_s, p_s = sur.evaluate(pts)
        for j, l_try in enumerate(l_grid):
            h_s = a_s[j, idx_slice] * np.exp(-1j * p_s[j, idx_slice])
            mm = mismatch_white(h_nr, h_s)
            if mm < best_mm:
                best_mm = mm
                best_el = (float(e_try), float(l_try))

    # Polish (e_ref, l_ref) locally on the surrogate (~30 ms).
    from scipy.optimize import minimize

    def sur_obj(x):
        e_c = float(np.clip(x[0], 0.0, e_hi))
        l_c = float(np.mod(x[1], 2.0 * np.pi))
        wf = sur(**base_p, ecc=e_c, anomaly=l_c)
        return mismatch_white(h_nr, wf.h22[idx_slice])

    res_sur = minimize(sur_obj, list(best_el), method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 120})
    e_sur_opt = float(np.clip(res_sur.x[0], 0.0, e_hi))
    l_sur_opt = float(np.mod(res_sur.x[1], 2.0 * np.pi))

    # Now find the corresponding real TEOBResumS-Dalí waveform (e0, anomaly) matching SXS NR,
    # then measure TEOBResumS-Dalí's exact (e_ref, l_ref) at t_ref = -4000 M and evaluate
    # the surrogate blindly there for an honest 3-way comparison.
    def teob_eval(e0_val: float, anom_val: float):
        w = teob_dali(q=q, ecc=float(e0_val), anomaly=float(anom_val), chi1=chi1, chi2=chi2, f0=f0)
        return w, w.resample(sur.t)

    # Coarse 1-D scan over anomaly at an e0 scaled slightly above e_sur_opt, then 2-D Nelder-Mead.
    e0_init = float(np.clip(e_sur_opt * 1.35, 0.01, 0.28))
    best_t = (1.0, e0_init, np.pi)
    for anom_try in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
        try:
            _, wr = teob_eval(e0_init, anom_try)
            mm = mismatch_white(h_nr, wr.h22[idx_slice])
            if mm < best_t[0]:
                best_t = (mm, e0_init, float(anom_try))
        except Exception:
            continue

    def teob_obj(x):
        e0_v = float(x[0])
        if not (0.0 <= e0_v <= 0.30):
            return 1.0
        try:
            _, wr = teob_eval(e0_v, float(np.mod(x[1], 2.0 * np.pi)))
            return mismatch_white(h_nr, wr.h22[idx_slice])
        except Exception:
            return 1.0

    res_t = minimize(teob_obj, [best_t[1], best_t[2]], method="Nelder-Mead",
                     options={"xatol": 5e-4, "fatol": 1e-5, "maxiter": 40})
    e0_best = float(np.clip(res_t.x[0], 0.0, 0.30))
    anom_best = float(np.mod(res_t.x[1], 2.0 * np.pi))
    w_teob_raw, w_teob = teob_eval(e0_best, anom_best)

    # Measure TEOB's standardised (e_ref, l_ref) at t_ref = sur.t[0] (-4000 M) AND at t_meas.
    e_ref_arr, l_ref_arr = measure_eccentricity(
        w_teob_raw.t - w_teob_raw.t_ref, w_teob_raw.phase, float(sur.t[0]),
        method="residual_frequency",
        circ_t=circ_teob.t - circ_teob.t_ref, circ_phase=circ_teob.phase,
    )
    e_ref_teob = float(np.clip(e_ref_arr[0], 0.0, e_hi))
    l_ref_teob = float(l_ref_arr[0])

    try:
        e_tm_arr, _ = measure_eccentricity(
            w_teob_raw.t - w_teob_raw.t_ref, w_teob_raw.phase, t_meas,
            method="residual_frequency",
            circ_t=circ_teob.t - circ_teob.t_ref, circ_phase=circ_teob.phase,
        )
        e_teob_meas = float(e_tm_arr[0])
    except Exception:
        e_teob_meas = float("nan")

    # Blind surrogate evaluation at TEOB's exact measured (e_ref, l_ref)!
    w_sur = sur(**base_p, ecc=e_ref_teob, anomaly=l_ref_teob)

    h_teob = w_teob.h22[idx_slice]
    h_sur = w_sur.h22[idx_slice]
    dt = float(t_common[1] - t_common[0])

    row = {
        "id": nr["id"],
        "q": q,
        "chi1": chi1,
        "chi2": chi2,
        "window_M": [float(t_common[0]), float(t_common[-1])],
        "t_meas_M": t_meas,
        "e_nr_at_t_meas": e_nr_meas,
        "e_teob_at_t_meas": e_teob_meas,
        "e_ref_at_m4000M": e_ref_teob,
        "mismatch_white": {
            "sur_vs_teob": mismatch_white(h_sur, h_teob),
            "teob_vs_nr": mismatch_white(h_teob, h_nr),
            "sur_vs_nr": mismatch_white(h_sur, h_nr),
        },
        "mismatch_aligo_60Msun": {
            "sur_vs_teob": mismatch_psd(h_sur, h_teob, dt, 60.0),
            "teob_vs_nr": mismatch_psd(h_teob, h_nr, dt, 60.0),
            "sur_vs_nr": mismatch_psd(h_sur, h_nr, dt, 60.0),
        },
        "mismatch_aligo_120Msun": {
            "sur_vs_teob": mismatch_psd(h_sur, h_teob, dt, 120.0),
            "teob_vs_nr": mismatch_psd(h_teob, h_nr, dt, 120.0),
            "sur_vs_nr": mismatch_psd(h_sur, h_nr, dt, 120.0),
        },
    }
    return row, (t_common, h_nr, h_teob, h_sur)


def _plot_overlays(cases_waveforms: list[tuple[dict, tuple]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_plot = min(4, len(cases_waveforms))
    fig, axes = plt.subplots(n_plot, 1, figsize=(11.0, 2.7 * n_plot), sharex=False)
    if n_plot == 1:
        axes = [axes]

    for ax, (row, (t, h_nr, h_teob, h_sur)) in zip(axes, cases_waveforms[:n_plot]):
        # Normalise by peak amplitude (TEOB geometric units output h_22 / nu vs SXS r h_22 / M)
        # and align constant phase purely for visual overlay clarity.
        def align_norm(h_ref, h_cmp):
            phi = np.angle(np.vdot(h_cmp, h_ref))
            return (h_cmp * np.exp(1j * phi)) / max(float(np.max(np.abs(h_cmp))), 1e-30)

        h_nr_n = h_nr / max(float(np.max(np.abs(h_nr))), 1e-30)
        h_t_al = align_norm(h_nr_n, h_teob)
        h_s_al = align_norm(h_nr_n, h_sur)
        ax.plot(t, h_nr_n.real, color="#111111", lw=1.35, label="SXS NR")
        ax.plot(t, h_t_al.real, color="#2980b9", lw=1.1, ls="--", label="TEOBResumS-Dalí")
        ax.plot(t, h_s_al.real, color="#e74c3c", lw=1.0, ls=":", label="eccsur surrogate")
        mm = row["mismatch_white"]
        ax.set_title(
            f"{row['id']} (q={row['q']:.2f}, χ₁={row['chi1']:.2f}, χ₂={row['chi2']:.2f}, "
            f"e_NR={row['e_nr_at_t_meas']:.3f})  |  "
            f"MM(sur,TEOB)={mm['sur_vs_teob']:.1e}, MM(TEOB,NR)={mm['teob_vs_nr']:.1e}, MM(sur,NR)={mm['sur_vs_nr']:.1e}",
            fontsize=9.2,
        )
        ax.set_ylabel(r"$\Re\,h_{22}$")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=False)
    axes[-1].set_xlabel(r"$t - t_{\mathrm{peak}}\;[M]$")
    fig.suptitle("Three-Way Systematics: Public SXS Numerical Relativity vs TEOBResumS-Dalí vs eccsur Surrogate")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="existing 5-D aligned-spin TEOB surrogate .npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=1600, help="used only if --model is omitted")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check_eccentric_support(0.004)

    if args.model:
        sur = Surrogate.load(args.model)
    else:
        print(f"=== Building 5-D aligned-spin TEOBResumS-Dalí surrogate (N={args.n_train}) ===", flush=True)
        gen_space = ParamSpace(
            {"q": (1.0, 3.0), "chi1": (-0.5, 0.5), "chi2": (-0.5, 0.5),
             "ecc": (0.0, 0.30), "anomaly": (0.0, 2.0 * np.pi)},
            periodic=("anomaly",),
        )
        grid = time_grid(-4000.0, 50.0, 1.0)
        X = gen_space.sample(args.n_train, "sobol", seed=1, include_corners=True)
        Xc = gen_space.sample(max(4, int(round(0.05 * len(X)))), "sobol", seed=1001)
        Xc[:, gen_space.names.index("ecc")] = 0.0
        train = generate_set(
            gen_space, np.vstack([X, Xc]), "teob", grid,
            {"f0": 0.004, "ecc_freq": 3}, n_jobs=args.jobs,
            reference={"t_ref": -4000.0, "method": "residual_frequency"}, ecc_max=0.20,
        )
        sur = Surrogate.fit(train, spin_basis="eff", tune_scales=True, tune_points=800)

    rows = []
    plotted = []
    for spec in SXS_CASES:
        sid = spec["id"]
        t0 = time.perf_counter()
        try:
            print(f"=== Loading & comparing {sid} ===", flush=True)
            nr = _load_sxs_h22(sid)
            row, wf_pack = _match_teob_to_nr(nr, sur)
            rows.append(row)
            if sid in ("SXS:BBH:1355", "SXS:BBH:1364", "SXS:BBH:1371", "SXS:BBH:0089"):
                plotted.append((row, wf_pack))
            mm = row["mismatch_white"]
            print(
                f"  {sid} ({time.perf_counter()-t0:.1f}s): e_NR={row['e_nr_at_t_meas']:.4f} | "
                f"sur-TEOB={mm['sur_vs_teob']:.2e}, TEOB-NR={mm['teob_vs_nr']:.2e}, sur-NR={mm['sur_vs_nr']:.2e}",
                flush=True,
            )
        except Exception as exc:
            print(f"  SKIP {sid}: {type(exc).__name__}: {exc}", flush=True)

    if not rows:
        raise RuntimeError("no SXS NR comparisons succeeded")

    if len(plotted) < 4:
        plotted = [(r, w) for r, w in plotted]
    if plotted:
        _plot_overlays(plotted, out / "sxs_nr_systematics.png")

    report = {
        "n_cases": len(rows),
        "surrogate_n_train": sur.meta.get("n_train"),
        "median_sur_vs_teob_white": float(np.median([r["mismatch_white"]["sur_vs_teob"] for r in rows])),
        "median_teob_vs_nr_white": float(np.median([r["mismatch_white"]["teob_vs_nr"] for r in rows])),
        "median_sur_vs_nr_white": float(np.median([r["mismatch_white"]["sur_vs_nr"] for r in rows])),
        "rows": rows,
    }
    (out / "sxs_nr_systematics.json").write_text(json.dumps(report, indent=2))
    print("Saved SXS NR systematics report:", out / "sxs_nr_systematics.json")


if __name__ == "__main__":
    main()
