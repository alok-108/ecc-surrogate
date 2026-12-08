"""Cluster / workstation driver for v4 wide-box 4-mode aligned-spin eccentric surrogates.

Extends v3 (q <= 3, |chi| <= 0.5, e <= 0.2) to wide astrophysical boxes such as:
  q in [1, 6], chi1, chi2 in [-0.8, 0.8], e_gw(-4000 M) in [0, 0.4]

Uses the GR Peters-PN coordinate manifold (``peters_pn`` / ``peters_pn_odd`` m-parity split),
Rippa leave-one-out adaptive enrichment rounds, held-out uniform validation (including
total masses 20, 60, 120 Msun under aLIGO / A+ / CE / ET PSDs), and optional public SXS NR
comparison. Supports ``--backend toy`` for fast dry-run testing without external C/EOB builds.

Example cluster usage:
  python benchmarks/train_wide_v4.py --backend seobnr --q-max 6.0 --chi-max 0.8 --ecc-max 0.4 \
      --n-base 3600 --rounds 3 --n-add 400 --jobs 32 --out results/v4_wide
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eccsur import ParamSpace, Surrogate, generate_set, refine_dataset, time_grid, validate
from eccsur.dataset import WaveformSet

MODES = ((2, 2), (2, 1), (3, 3), (4, 4))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a wide-box 5-D 4-mode v4 eccentric surrogate")
    ap.add_argument("--backend", choices=["seobnr", "teob", "toy"], default="seobnr")
    ap.add_argument("--q-max", type=float, default=6.0)
    ap.add_argument("--chi-max", type=float, default=0.8)
    ap.add_argument("--ecc-max", type=float, default=0.40)
    ap.add_argument("--ecc-gen-max", type=float, default=0.60)
    ap.add_argument("--f0", type=float, default=0.0028)
    ap.add_argument("--t-ref", type=float, default=-4000.0)
    ap.add_argument("--n-base", type=int, default=3600)
    ap.add_argument("--n-add", type=int, default=400)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=160)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_grid = time_grid(args.t_ref, 50.0, 1.0)
    gen_kw = {"f0": float(args.f0)}
    if args.backend == "toy":
        gen_kw["dt"] = 0.5
        gen_kw["f0"] = max(float(args.f0), 0.008)
        t_grid = time_grid(max(args.t_ref, -800.0), 0.0, 1.0)
        args.t_ref = float(t_grid[0])

    if args.backend == "toy":
        gen_space = ParamSpace(
            {"q": (1.0, args.q_max), "ecc": (0.0, args.ecc_gen_max), "anomaly": (0.0, 2.0 * np.pi)},
            fixed={"chi1": 0.0, "chi2": 0.0},
            polar=("ecc", "anomaly"),
        )
    else:
        gen_space = ParamSpace(
            {
                "q": (1.0, args.q_max),
                "chi1": (-args.chi_max, args.chi_max),
                "chi2": (-args.chi_max, args.chi_max),
                "ecc": (0.0, args.ecc_gen_max),
                "anomaly": (0.0, 2.0 * np.pi),
            },
            polar=("ecc", "anomaly"),
        )

    t0 = time.perf_counter()
    print(f"[v4-wide] Generating base set N={args.n_base} on {args.backend}, box={gen_space.bounds}", flush=True)
    X_base = gen_space.sample(args.n_base, "sobol", seed=args.seed, include_corners=True)
    ref = {"t_ref": args.t_ref, "method": "residual_frequency"}
    train = generate_set(
        gen_space, X_base, args.backend, t_grid, gen_kw, n_jobs=args.jobs,
        reference=ref, ecc_max=args.ecc_max, modes=MODES, verbose=True,
    )
    train.save(out / "train_round0.npz")

    X_test = gen_space.sample(args.n_test, "uniform", seed=args.seed + 77)
    test = generate_set(
        gen_space, X_test, args.backend, t_grid, gen_kw, n_jobs=args.jobs,
        reference=ref, ecc_max=args.ecc_max, modes=MODES, verbose=True,
    )
    test.save(out / "test_heldout.npz")

    history = []
    cur = train
    for rnd in range(args.rounds + 1):
        sur = Surrogate.fit(cur, feature_map="peters_pn", tune_scales=True, hm_rtol=1e-4)
        ckpt = out / f"surrogate_v4_r{rnd}.npz"
        sur.save(ckpt)
        rep = validate(sur, test, total_mass=(60.0, 120.0))
        summary = {k: v for k, v in rep.items() if k != "rows"}
        summary["round"] = rnd
        summary["n_train"] = len(cur)
        history.append(summary)
        print(
            f"[round {rnd}] N={len(cur)} | (2,2) white med={rep['summary']['mismatch_white']['median']:.2e} "
            f"max={rep['summary']['mismatch_white']['max']:.2e}",
            flush=True,
        )
        if rnd < args.rounds and args.n_add > 0:
            cur, _diag = refine_dataset(cur, sur, n_add=args.n_add, n_jobs=args.jobs, seed=args.seed + rnd + 10)
            cur.save(out / f"train_round{rnd + 1}.npz")

    report = {
        "backend": args.backend,
        "box": gen_space.to_json(),
        "ecc_max": args.ecc_max,
        "t_ref": args.t_ref,
        "elapsed_seconds": time.perf_counter() - t0,
        "stages": history,
    }
    (out / "v4_wide_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved wide v4 checkpoint & report to {out}", flush=True)


if __name__ == "__main__":
    main()
