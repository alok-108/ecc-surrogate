"""Pillar 1 benchmark: GR Peters-Flux + 1.5PN Manifold (``feature_map='peters_pn'``)
vs legacy ``spin_basis='eff'`` on real 5-D aligned-spin 4-mode TEOBResumS-Dalí waveforms.

Controlled apples-to-apples comparison on identical training sets and the identical
128-draw held-out test set across three budgets:
  1. Base Sobol (N ~ 1,550): ``eff`` vs ``peters_pn``
  2. Round-1 LOO-Adaptive in ``peters_pn`` (N ~ 2,000): ``eff`` vs ``peters_pn``
  3. Round-3 LOO-Adaptive in ``peters_pn`` (N ~ 2,900): ``eff`` vs ``peters_pn``

Saves the upgraded v2.0 5-D 4-mode checkpoint (``surrogate_v2_teob_dali_5d_4mode.npz``),
JSON report, and publication comparison figure.

Usage:
    python benchmarks/run_p1_peters_manifold.py --backend teob --out results/p1 --jobs 4
    python benchmarks/run_p1_peters_manifold.py --backend toy --out results/p1_toy --jobs 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eccsur import ParamSpace, Surrogate, generate_set, refine_dataset, time_grid, validate
from eccsur.generators import check_eccentric_support


def _plot_p1(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = results["stages"]
    ns = [s["n_train"] for s in stages]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))

    # Panel 1: (2,2) White & aLIGO 60 Msun max mismatch vs N_train
    ax = axes[0]
    for metric, ls, lbl in (
        ("mismatch_white", "-", "(2,2) white"),
        ("mismatch_psd_60Msun", "--", "(2,2) aLIGO 60 M☉"),
    ):
        y_eff = [s["eff"]["summary"][metric]["max"] for s in stages]
        y_pet = [s["peters_pn"]["summary"][metric]["max"] for s in stages]
        ax.plot(ns, y_eff, marker="o", ls=ls, color="#7f8c8d", lw=1.6, label=f"v1 eff — {lbl}")
        ax.plot(ns, y_pet, marker="s", ls=ls, color="#1f77b4", lw=2.0, label=f"v2 peters_pn — {lbl}")
    ax.axhline(1e-3, color="#c0392b", ls=":", lw=1.2, label="1e-3 LVK PE target")
    ax.set_yscale("log")
    ax.set_xlabel("Training waveforms $N$")
    ax.set_ylabel("Worst-case (max) mismatch")
    ax.set_title("(2,2) Worst-Case Mismatch")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", framealpha=0.88)

    # Panel 2: (2,2) Median & p95 mismatch vs N_train
    ax = axes[1]
    for stat, ls in (("median", "-"), ("p95", "--")):
        y_eff = [s["eff"]["summary"]["mismatch_white"][stat] for s in stages]
        y_pet = [s["peters_pn"]["summary"]["mismatch_white"][stat] for s in stages]
        ax.plot(ns, y_eff, marker="o", ls=ls, color="#7f8c8d", lw=1.6, label=f"v1 eff ({stat})")
        ax.plot(ns, y_pet, marker="s", ls=ls, color="#27ae60", lw=2.0, label=f"v2 peters_pn ({stat})")
    ax.axhline(1e-3, color="#c0392b", ls=":", lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Training waveforms $N$")
    ax.set_ylabel("White-noise mismatch")
    ax.set_title("(2,2) Median & 95th Percentile")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white", framealpha=0.88)

    # Panel 3: Final-stage multi-mode & polarization max mismatch bar comparison
    ax = axes[2]
    final = stages[-1]
    keys = [
        ("mismatch_white", "(2,2)\nwhite"),
        ("mismatch_psd_60Msun", "(2,2)\n60 M☉"),
        ("mismatch_psd_120Msun", "(2,2)\n120 M☉"),
        ("mismatch_pol60_60Msun", "4-mode\n60°"),
        ("mismatch_pol90_60Msun", "4-mode\n90°"),
    ]
    keys = [(k, lbl) for k, lbl in keys if k in final["peters_pn"]["summary"]]
    x = np.arange(len(keys))
    w = 0.35
    v_eff = [final["eff"]["summary"][k]["max"] for k, _ in keys]
    v_pet = [final["peters_pn"]["summary"][k]["max"] for k, _ in keys]
    ax.bar(x - w / 2, v_eff, w, color="#7f8c8d", alpha=0.88, label=f"v1 eff (N={final['n_train']})")
    ax.bar(x + w / 2, v_pet, w, color="#1f77b4", alpha=0.90, label=f"v2 peters_pn (N={final['n_train']})")
    ax.axhline(1e-3, color="#c0392b", ls=":", lw=1.2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=8.2)
    ax.set_ylabel("Worst-case (max) mismatch")
    ax.set_title(f"Final 4-Mode Max Comparison (N={final['n_train']})")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Pillar 1: Exact GR Peters-Flux + 1.5PN Manifold vs Legacy Coordinates (5-D 4-Mode TEOBResumS-Dalí)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["teob", "toy"], default="teob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-base", type=int, default=1800)
    ap.add_argument("--n-add-round", type=int, default=450)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=128)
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
        tune_pts = 800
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
        tune_pts = 200

    masses_val = [60.0, 120.0]

    print(f"=== [1/3] Generating held-out 4-mode test set ({args.n_test} draws) ===", flush=True)
    X_test = gen_space.sample(args.n_test, "uniform", seed=12345)
    test = generate_set(gen_space, X_test, args.backend, grid, gen_kwargs, n_jobs=args.jobs,
                        reference=ref, ecc_max=ecc_max, modes=modes)

    print(f"=== [2/3] Generating base Sobol training set ({args.n_base} + corners + circular) ===", flush=True)
    X_base = gen_space.sample(args.n_base, "sobol", seed=1, include_corners=True)
    n_circ = max(4, int(round(0.05 * len(X_base))))
    Xc = gen_space.sample(n_circ, "sobol", seed=1001)
    Xc[:, gen_space.names.index("ecc")] = 0.0
    train = generate_set(gen_space, np.vstack([X_base, Xc]), args.backend, grid, gen_kwargs,
                         n_jobs=args.jobs, reference=ref, ecc_max=ecc_max, modes=modes)

    stages = []
    diags = []

    def eval_stage(stage_name: str, tr_set) -> tuple[Surrogate, dict]:
        print(f"\n--- Stage {stage_name} (N={len(tr_set)}) ---", flush=True)
        sur_eff = Surrogate.fit(tr_set, spin_basis="eff", tune_scales=True, tune_points=tune_pts, hm_rtol=1e-4)
        rep_eff = validate(sur_eff, test, total_mass=masses_val)
        sur_pet = Surrogate.fit(tr_set, feature_map="peters_pn", tune_scales=True, tune_points=tune_pts, hm_rtol=1e-4)
        rep_pet = validate(sur_pet, test, total_mass=masses_val)
        for lbl, rep in (("v1 eff     ", rep_eff), ("v2 peters  ", rep_pet)):
            s = rep["summary"]
            print(
                f"  {lbl} | (2,2) white med={s['mismatch_white']['median']:.2e} p95={s['mismatch_white']['p95']:.2e} "
                f"max={s['mismatch_white']['max']:.2e} | aLIGO60 max={s['mismatch_psd_60Msun']['max']:.2e} "
                f"| pol60 max={s['mismatch_pol60_60Msun']['max']:.2e}",
                flush=True,
            )
        # Drop per-row arrays from summary JSON to keep file compact while keeping full summaries & worst case
        def compact(r):
            return {k: v for k, v in r.items() if k != "rows"}
        entry = {"stage": stage_name, "n_train": int(len(tr_set)), "eff": compact(rep_eff), "peters_pn": compact(rep_pet)}
        stages.append(entry)
        return sur_pet, entry

    sur_cur, _ = eval_stage("base", train)

    print(f"\n=== [3/3] {args.rounds} rounds of LOO-adaptive enrichment in peters_pn manifold ===", flush=True)
    for r_idx in range(1, args.rounds + 1):
        train, diag = refine_dataset(
            train, sur_cur, args.n_add_round,
            n_jobs=args.jobs, beta=0.55, pool_size=24576, min_sep=0.025, seed=100 + r_idx,
        )
        diags.append(diag)
        sur_cur, _ = eval_stage(f"adaptive_r{r_idx}", train)

    # Save final upgraded v2 checkpoint!
    ckpt_path = out / "surrogate_v2_teob_dali_5d_4mode.npz"
    sur_cur.save(ckpt_path)
    print(f"\nSaved upgraded v2.0 checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    report = {
        "backend": args.backend,
        "n_test": int(len(test)),
        "total_wall_seconds": time.perf_counter() - t_wall,
        "stages": stages,
        "adaptive_diagnostics": diags,
    }
    (out / "p1_peters_manifold.json").write_text(json.dumps(report, indent=2))
    _plot_p1(report, out / "p1_peters_manifold.png")
    print(f"=== Pillar 1 complete in {time.perf_counter() - t_wall:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
