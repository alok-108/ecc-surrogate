"""Cluster training driver for 9-D two-spin (or 7-D single-spin) precessing eccentric surrogates.

Supports adaptive enrichment targeting odd co-precessing modes (2,1)/(3,3) at high
eccentricity (e > 0.15) and validates inertial strain across 5 orientations + optional
precessing SXS NR simulations.

Usage (cluster with TEOBResumS-Dali built from *-Dali tag):
  python benchmarks/train_precessing_9d.py --two-spin --q-max 4.0 --chi-max 0.6 --ecc-max 0.25 \
      --n-train 4000 --n-test 120 --jobs 32 --out results/v4_precessing_9d
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eccsur import ParamSpace, time_grid
from eccsur.precession import (
    PrecessingSurrogate,
    generate_precessing_set,
    precessing_space,
    precessing_space_9d,
    validate_precessing,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a 7-D or 9-D precessing eccentric surrogate")
    ap.add_argument("--two-spin", action="store_true", help="Include secondary in-plane spin (chi2p, phi12)")
    ap.add_argument("--q-max", type=float, default=4.0)
    ap.add_argument("--chi-max", type=float, default=0.6)
    ap.add_argument("--chi1p-max", type=float, default=0.6)
    ap.add_argument("--chi2p-max", type=float, default=0.6)
    ap.add_argument("--ecc-max", type=float, default=0.25)
    ap.add_argument("--ecc-gen-max", type=float, default=0.35)
    ap.add_argument("--f0", type=float, default=0.0038)
    ap.add_argument("--t-ref", type=float, default=-4000.0)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-test", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_grid = time_grid(args.t_ref, 50.0, 1.0)

    if args.two_spin:
        gen_space = ParamSpace(
            {
                "q": (1.0, args.q_max),
                "chi1": (-args.chi_max, args.chi_max),
                "chi2": (-args.chi_max, args.chi_max),
                "chi1p": (0.0, args.chi1p_max),
                "phi1p": (0.0, 2.0 * np.pi),
                "chi2p": (0.0, args.chi2p_max),
                "phi12": (0.0, 2.0 * np.pi),
                "ecc": (0.0, args.ecc_gen_max),
                "anomaly": (0.0, 2.0 * np.pi),
            },
            periodic=("phi1p", "phi12"),
            polar=("ecc", "anomaly"),
        )
        target_space = precessing_space_9d(
            q=(1.0, args.q_max), chi=(-args.chi_max, args.chi_max),
            chi1p=(0.0, args.chi1p_max), chi2p=(0.0, args.chi2p_max), ecc=(0.0, args.ecc_max),
        )
    else:
        gen_space = ParamSpace(
            {
                "q": (1.0, args.q_max),
                "chi1": (-args.chi_max, args.chi_max),
                "chi2": (-args.chi_max, args.chi_max),
                "chi1p": (0.0, args.chi1p_max),
                "phi1p": (0.0, 2.0 * np.pi),
                "ecc": (0.0, args.ecc_gen_max),
                "anomaly": (0.0, 2.0 * np.pi),
            },
            periodic=("phi1p",),
            polar=("ecc", "anomaly"),
        )
        target_space = precessing_space(
            q=(1.0, args.q_max), chi=(-args.chi_max, args.chi_max),
            chi1p=(0.0, args.chi1p_max), ecc=(0.0, args.ecc_max),
        )

    t0 = time.perf_counter()
    print(f"Generating {'9-D two-spin' if args.two_spin else '7-D single-spin'} N={args.n_train} precessing set...", flush=True)
    X_tr = gen_space.sample(args.n_train, "sobol", seed=args.seed, include_corners=True)
    X_te = gen_space.sample(args.n_test, "uniform", seed=args.seed + 55)

    train = generate_precessing_set(
        X_tr, t_grid, f0=args.f0, t_ref=args.t_ref, ecc_max=args.ecc_max,
        space=target_space, n_jobs=args.jobs, keep_truth=False, two_spin=args.two_spin,
    )
    train.save(out / "prec_train.npz")

    test = generate_precessing_set(
        X_te, t_grid, f0=args.f0, t_ref=args.t_ref, ecc_max=args.ecc_max,
        space=target_space, n_jobs=args.jobs, keep_truth=True, two_spin=args.two_spin,
    )
    test.save(out / "prec_test.npz")

    # Tighter hm_rtol (3e-5) improves odd co-precessing modes (2,1),(3,3) at e > 0.15.
    psur = PrecessingSurrogate.fit(train, hm_rtol=3e-5, frame_rtol=1e-7, tune_frame=True)
    ckpt = out / ("surrogate_v4_precessing_9d.npz" if args.two_spin else "surrogate_v4_precessing_7d.npz")
    psur.save(ckpt)

    val = validate_precessing(psur, test, total_mass=60.0)
    summary = {k: v for k, v in val.items() if k != "rows"}
    summary["elapsed_seconds"] = time.perf_counter() - t0
    summary["two_spin"] = bool(args.two_spin)
    (out / "precessing_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Validation summary:", json.dumps(summary["summary"]["white_max_orient"], indent=2), flush=True)


if __name__ == "__main__":
    main()
