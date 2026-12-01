"""Command line: eccsur generate | build | validate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .dataset import WaveformSet, generate_set, time_grid
from .generators import check_eccentric_support
from .sampling import ParamSpace
from .surrogate import Surrogate
from .validate import plot_case, validate


def _space_from_args(args) -> ParamSpace:
    bounds = {name: (float(lo), float(hi)) for name, lo, hi in args.bound}
    fixed = {name: float(v) for name, v in (args.fix or [])}
    return ParamSpace(bounds, fixed, tuple(args.periodic or ()))


def cmd_generate(args) -> None:
    space = _space_from_args(args)
    X = space.sample(args.n, args.method, args.seed, include_corners=args.corners)
    gen_kwargs = {"f0": args.f0}
    if args.backend == "toy":
        gen_kwargs["dt"] = min(args.dt, 0.5)
    if args.backend == "teob":
        gen_kwargs["ecc_freq"] = args.ecc_freq
        if not args.skip_ecc_check:
            check_eccentric_support(args.f0)
    t = time_grid(args.t_start, args.t_end, args.dt)
    reference = None
    if args.reference_time is not None:
        reference = {"t_ref": args.reference_time, "method": args.ecc_method}
        if args.circular_fraction > 0:  # explicit e = 0 points anchor the centre of the (e, l) disk
            n_circ = max(2, int(round(args.circular_fraction * len(X))))
            Xc = space.sample(n_circ, "sobol", (args.seed or 0) + 1000)
            Xc[:, space.names.index("ecc")] = 0.0
            X = np.vstack([X, Xc])
    print(f"Generating {len(X)} {args.backend} waveforms over {space.names} "
          f"({len(t)} samples, dt={args.dt} M)")
    t0 = time.perf_counter()
    ws = generate_set(space, X, args.backend, t, gen_kwargs, n_jobs=args.jobs,
                      reference=reference, ecc_max=args.ecc_max)
    ws.meta.update({"method": args.method, "seed": args.seed, "corners": args.corners})
    ws.save(args.out)
    print(f"Saved {len(ws)} waveforms to {args.out} in {time.perf_counter() - t0:.1f} s "
          f"({ws.meta['gen_seconds_mean'] * 1e3:.1f} ms per waveform)")


def cmd_build(args) -> None:
    train = WaveformSet.load(args.train)
    sur = Surrogate.fit(train, amp_rtol=args.amp_rtol, phase_rtol=args.phase_rtol,
                        kernel=args.kernel, degree=args.degree, smoothing=args.smoothing,
                        epsilon=args.epsilon, neighbors=args.neighbors, max_rank=args.max_rank,
                        decomposition=args.decomposition,
                        spin_basis=None if args.spin_basis == "none" else args.spin_basis,
                        tune_scales=args.tune_scales, tune_points=args.tune_points)
    sur.save(args.out)
    extra = ""
    if sur.circ is not None:
        extra = (f"; quasi-circular part: {sur.meta['circ_n_train']} waveforms, "
                 f"ranks {sur.meta['circ_amp_rank']}/{sur.meta['circ_phase_rank']}")
    print(f"Built {sur.decomposition} surrogate from {len(train)} waveforms: amp rank "
          f"{sur.amp_basis.rank}, phase rank {sur.phase_basis.rank}{extra}. Saved to {args.out}")
    for part in ([sur] if sur.circ is None else [sur.circ, sur]):
        tune = part.meta.get("tune")
        if tune:
            print(f"  tuned scales {np.round(tune['group_scales'], 3).tolist()}: leave-one-out error "
                  f"{tune['loo_before']:.2e} -> {tune['loo_after']:.2e}")


def cmd_validate(args) -> None:
    sur = Surrogate.load(args.model)
    test = WaveformSet.load(args.test)
    report = validate(sur, test, total_mass=args.total_mass, f_low=args.f_low)
    s = report["summary"]
    print(f"Test points: {report['n_test']}  (train {report['n_train']}, "
          f"amp rank {report['amp_rank']}, phase rank {report['phase_rank']})")
    for key, st in s.items():
        print(f"  {key:20s} median {st['median']:.3e}   p95 {st['p95']:.3e}   max {st['max']:.3e}")
    tm = report["timing"]
    print(f"  surrogate single call {tm['surrogate_seconds_single_call'] * 1e3:.2f} ms"
          + (f", model {tm['model_seconds_per_waveform'] * 1e3:.1f} ms"
             f" (speedup x{tm['speedup_single_call']:.0f})" if tm.get("speedup_single_call") else ""))
    print(f"  worst case: {report['worst']['params']}")
    for note in report["notes"]:
        print(f"  NOTE: {note}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"Report written to {args.json}")
    if args.plot:
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        plot_case(sur, test, report["worst_index"], args.plot)
        print(f"Worst-case plot written to {args.plot}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eccsur", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate an aligned waveform set")
    g.add_argument("--backend", choices=["toy", "teob"], default="toy")
    g.add_argument("--bound", nargs=3, action="append", required=True, metavar=("NAME", "LO", "HI"),
                   help="free parameter and its range, e.g. --bound q 1 3")
    g.add_argument("--fix", nargs=2, action="append", metavar=("NAME", "VALUE"),
                   help="fixed parameter, e.g. --fix chi1 0")
    g.add_argument("--periodic", nargs="*", help="free parameters whose range is one period")
    g.add_argument("--n", type=int, default=64)
    g.add_argument("--method", choices=["sobol", "halton", "lhs", "uniform"], default="sobol")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--corners", action="store_true", help="add the corners of the box")
    g.add_argument("--f0", type=float, default=0.004, help="starting M*f_GW")
    g.add_argument("--ecc-freq", type=int, default=3, help="teob only: 0 peri, 1 avg, 2 apo, 3 orbit-avg")
    g.add_argument("--skip-ecc-check", action="store_true")
    g.add_argument("--t-start", type=float, default=-4000.0)
    g.add_argument("--t-end", type=float, default=0.0)
    g.add_argument("--dt", type=float, default=1.0)
    g.add_argument("--jobs", type=int, default=1)
    g.add_argument("--reference-time", type=float, default=None,
                   help="label waveforms by ecc and mean anomaly measured at this time (M) "
                        "instead of the generator inputs; recommended: the window start")
    g.add_argument("--ecc-method", choices=["residual_frequency", "frequency"],
                   default="residual_frequency")
    g.add_argument("--ecc-max", type=float, default=None,
                   help="drop points whose measured reference eccentricity is above this")
    g.add_argument("--circular-fraction", type=float, default=0.05,
                   help="with --reference-time: extra share of e = 0 points")
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_generate)

    b = sub.add_parser("build", help="build a surrogate from a training set")
    b.add_argument("--train", required=True)
    b.add_argument("--amp-rtol", type=float, default=1e-4)
    b.add_argument("--phase-rtol", type=float, default=1e-6)
    b.add_argument("--kernel", default="quintic")
    b.add_argument("--degree", type=int, default=None)
    b.add_argument("--smoothing", type=float, default=0.0)
    b.add_argument("--epsilon", type=float, default=None)
    b.add_argument("--neighbors", type=int, default=None)
    b.add_argument("--max-rank", type=int, default=None)
    b.add_argument("--decomposition", choices=["direct", "circ_residual"], default="direct",
                   help="circ_residual: quasi-circular twin surrogate x eccentric correction "
                        "(needs a set generated with --reference-time)")
    b.add_argument("--spin-basis", choices=["none", "eff"], default="none",
                   help="eff: interpolate in (chi_eff, chi_a) instead of (chi1, chi2)")
    b.add_argument("--tune-scales", action="store_true",
                   help="tune per-parameter length scales by leave-one-out error")
    b.add_argument("--tune-points", type=int, default=800,
                   help="max training points used for the leave-one-out tuning")
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_build)

    v = sub.add_parser("validate", help="compare a surrogate with a held-out test set")
    v.add_argument("--model", required=True)
    v.add_argument("--test", required=True)
    v.add_argument("--total-mass", type=float, nargs="+", default=None,
                   help="one or more total masses in Msun; enables the PSD mismatch")
    v.add_argument("--f-low", type=float, default=20.0)
    v.add_argument("--json", default=None)
    v.add_argument("--plot", default=None)
    v.set_defaults(func=cmd_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    np.set_printoptions(precision=4)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
