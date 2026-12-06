"""Command line: eccsur generate | build | validate | refine | measurability | pe-demo."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .adaptive import refine_dataset
from .dataset import WaveformSet, generate_set, time_grid
from .generators import SEOBNR_INSTALL_HINT, check_eccentric_support, seobnr_available
from .likelihood import (
    FrequencyDomainLikelihood,
    RelativeBinningLikelihood,
    plot_pe_recovery,
    sample_posterior,
)
from .measurability import (
    cutler_vallisneri_bias,
    distinguishability_threshold,
    fisher_analysis,
    plot_measurability_summary,
)
from .metrics import DETECTORS, get_psd
from .modes import parse_modes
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
    if args.backend == "seobnr" and not seobnr_available():
        raise SystemExit(SEOBNR_INSTALL_HINT)
    t = time_grid(args.t_start, args.t_end, args.dt)
    reference = None
    if args.reference_time is not None:
        reference = {"t_ref": args.reference_time, "method": args.ecc_method}
        if args.circular_fraction > 0:  # explicit e = 0 points anchor the centre of the (e, l) disk
            n_circ = max(2, int(round(args.circular_fraction * len(X))))
            Xc = space.sample(n_circ, "sobol", (args.seed or 0) + 1000)
            Xc[:, space.names.index("ecc")] = 0.0
            X = np.vstack([X, Xc])
    mode_list = parse_modes(args.modes) if args.modes else ((2, 2),)
    mode_tag = f", modes={[f'{l}{m}' for l, m in mode_list]}" if len(mode_list) > 1 else ""
    print(f"Generating {len(X)} {args.backend} waveforms over {space.names} "
          f"({len(t)} samples, dt={args.dt} M{mode_tag})")
    t0 = time.perf_counter()
    ws = generate_set(space, X, args.backend, t, gen_kwargs, n_jobs=args.jobs,
                      reference=reference, ecc_max=args.ecc_max,
                      modes=mode_list if len(mode_list) > 1 else None)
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
                        tune_scales=args.tune_scales, tune_points=args.tune_points,
                        hm_rtol=args.hm_rtol,
                        feature_map=None if args.feature_map == "default" else args.feature_map)
    sur.save(args.out)
    extra = ""
    if sur.circ is not None:
        extra += (f"; quasi-circular part: {sur.meta['circ_n_train']} waveforms, "
                  f"ranks {sur.meta['circ_amp_rank']}/{sur.meta['circ_phase_rank']}")
    if sur.meta.get("hm_ranks"):
        extra += f"; higher modes {sur.meta['hm_ranks']}"
    print(f"Built {sur.decomposition} surrogate from {len(train)} waveforms: amp rank "
          f"{sur.amp_basis.rank}, phase rank {sur.phase_basis.rank}{extra}. Saved to {args.out}")
    for part in ([sur] if sur.circ is None else [sur.circ, sur]):
        tune = part.meta.get("tune")
        if tune:
            print(f"  tuned scales {np.round(tune['group_scales'], 3).tolist()}: leave-one-out error "
                  f"{tune['loo_before']:.2e} -> {tune['loo_after']:.2e}")


def cmd_validate(args) -> None:
    sur = _load_surrogate(args.model)
    test = WaveformSet.load(args.test)
    psd_fn = get_psd(args.detector)
    report = validate(sur, test, total_mass=args.total_mass, f_low=args.f_low, psd=psd_fn)
    s = report["summary"]
    print(f"Test points: {report['n_test']}  (train {report['n_train']}, "
          f"amp rank {report['amp_rank']}, phase rank {report['phase_rank']}, modes {len(sur.modes)})")
    for key, st in s.items():
        print(f"  {key:24s} median {st['median']:.3e}   p95 {st['p95']:.3e}   max {st['max']:.3e}")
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


def cmd_refine(args) -> None:
    train = WaveformSet.load(args.train)
    sur = _load_surrogate(args.model)
    t0 = time.perf_counter()
    merged, diag = refine_dataset(
        train, sur, args.n_add,
        n_jobs=args.jobs, beta=args.beta, pool_size=args.pool_size, seed=args.seed,
    )
    merged.save(args.out)
    print(f"Refined set saved to {args.out}: {len(train)} -> {len(merged)} waveforms "
          f"in {time.perf_counter() - t0:.1f} s")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(diag, indent=2))


def _default_point(sur: Surrogate, args) -> dict:
    p: dict[str, float] = {}
    for name in sur.space.names:
        lo, hi = sur.space.bounds[name]
        v = getattr(args, name, None)
        if v is None:
            v = 0.0 if name == "anomaly" else (min(0.02, 0.25 * hi) if name == "ecc" else 0.5 * (lo + hi))
        p[name] = float(v)
    return p


def cmd_measurability(args) -> None:
    sur = _load_surrogate(args.model)
    point = _default_point(sur, args)
    iota = None if args.inclination is None else float(np.deg2rad(args.inclination))

    mass_sweep: dict[str, list[dict]] = {}
    for det in args.detectors:
        rows = []
        for m in args.masses:
            res = fisher_analysis(
                sur, point, m, snr=args.snr, psd=det, f_low=args.f_low, inclination=iota
            )
            dist = distinguishability_threshold(
                sur, point, m, snr=args.snr, psd=det, f_low=args.f_low, inclination=iota
            )
            d = res.to_dict()
            d["e_distinguishable_3sigma"] = dist["e_distinguishable"]
            rows.append(d)
            e20 = f"{res.e_min_3sigma_20hz:.4f}" if res.e_min_3sigma_20hz is not None else "n/a"
            print(
                f"  [{det:5s}] M={m:5.0f} Msun (f_start={res.f_start_hz:4.1f} Hz): "
                f"sigma_e={res.sigma_e:.4e}  e_min(3s)={res.e_min_3sigma:.4f}  "
                f"e_min(20Hz)~{e20}  e_dist={dist['e_distinguishable']:.4f}"
            )
        mass_sweep[det] = rows

    bias = None
    if args.bias_ecc:
        m_ref = float(args.bias_mass if args.bias_mass is not None else args.masses[0])
        bias = cutler_vallisneri_bias(
            sur, point, args.bias_ecc, m_ref,
            snr=args.snr, psd=args.detectors[0], f_low=args.f_low, inclination=iota,
            anomaly=point.get("anomaly", 0.0),
        )
        print(f"Cutler-Vallisneri bias ({args.detectors[0]}, M={m_ref:g} Msun, SNR={args.snr:g}):")
        for r in bias["rows"]:
            ce_str = (f"  |dchi_eff|={abs(r['delta_chi_eff']):.4f} ({r['bias_ratio_chi_eff']:.2f}s)"
                      if "delta_chi_eff" in r else "")
            print(f"  e_ref={r['e_ref']:.4f}  MM={r['mismatch_vs_circ']:.2e}  "
                  f"|dMc|/Mc={abs(r['delta_M_chirp_rel']):.2e}{ce_str}")

    hm_comp = None
    if len(sur.modes) > 1:
        m_ref = float(args.bias_mass if args.bias_mass is not None else args.masses[0])
        hm_comp = []
        for deg in (0.0, 30.0, 45.0, 60.0, 75.0, 85.0):
            rad = float(np.deg2rad(deg))
            r22 = fisher_analysis(sur, point, m_ref, snr=args.snr, psd=args.detectors[0],
                                  f_low=args.f_low, inclination=rad, use_modes=((2, 2),))
            rhm = fisher_analysis(sur, point, m_ref, snr=args.snr, psd=args.detectors[0],
                                  f_low=args.f_low, inclination=rad, use_modes=sur.modes)
            hm_comp.append({
                "inclination_deg": deg,
                "sigma_e_22": r22.sigma_e,
                "sigma_e_hm": rhm.sigma_e,
                "improvement_factor": r22.sigma_e / max(rhm.sigma_e, 1e-30),
            })

    out_data = {"point": point, "snr": args.snr, "mass_sweep": mass_sweep,
                "cutler_vallisneri": bias, "hm_comparison": hm_comp}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out_data, indent=2))
        print(f"Measurability report written to {args.json}")
    if args.plot:
        plot_measurability_summary(mass_sweep, bias, args.plot, hm_comparison=hm_comp)
        print(f"Measurability plot written to {args.plot}")


def cmd_pe_demo(args) -> None:
    sur = _load_surrogate(args.model)
    truth = _default_point(sur, args)
    iota = None if args.inclination is None else float(np.deg2rad(args.inclination))
    exact, meta = FrequencyDomainLikelihood.from_injection(
        sur, truth, args.total_mass, snr=args.snr, psd=args.detector,
        f_low=args.f_low, inclination=iota, noise_seed=args.noise_seed,
    )
    rb = RelativeBinningLikelihood(exact, truth, args.total_mass, n_bins=args.n_bins)

    # Benchmark exact vs relative-binning accuracy and speed at a perturbed trial point.
    trial = dict(truth)
    if "ecc" in trial:
        trial["ecc"] = min(sur.space.bounds["ecc"][1] * 0.99, trial["ecc"] + 0.005)
    t0 = time.perf_counter()
    ll_ex = exact.log_likelihood(trial, args.total_mass * 1.002)
    dt_ex = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    ll_rb = rb.log_likelihood(trial, args.total_mass * 1.002)
    dt_rb = (time.perf_counter() - t0) * 1e3
    print(f"Relative binning ({rb.n_bins} bins): exact={ll_ex:.4f} ({dt_ex:.2f} ms), "
          f"RB={ll_rb:.4f} ({dt_rb:.2f} ms), |diff|={abs(ll_ex - ll_rb):.2e}")

    fisher = fisher_analysis(
        sur, truth, args.total_mass, snr=args.snr, psd=args.detector,
        f_low=args.f_low, inclination=iota, include_extrinsic=args.vary_extrinsic,
    )
    t0 = time.perf_counter()
    pe = sample_posterior(
        rb, truth, args.total_mass, vary_extrinsic=args.vary_extrinsic,
        n_walkers=args.walkers, n_steps=args.steps, burn_in=args.burn, seed=args.seed,
    )
    elapsed = time.perf_counter() - t0
    print(f"MCMC finished in {elapsed:.1f} s (acceptance={pe['acceptance_fraction']:.2f}):")
    for k, st in pe["summary"].items():
        fs = f"  (Fisher 1s={fisher.sigma[k]:.4e})" if k in fisher.sigma else ""
        print(f"  {k:10s} median={st['median']:.5f} +/- {st['std']:.4e}{fs}")

    truth_full = {**truth, "M_tot": float(args.total_mass)}
    report = {
        "meta": meta,
        "n_bins": rb.n_bins,
        "rb_check": {"exact_ll": ll_ex, "rb_ll": ll_rb, "abs_diff": abs(ll_ex - ll_rb),
                     "exact_ms": dt_ex, "rb_ms": dt_rb},
        "elapsed_seconds": elapsed,
        "acceptance_fraction": pe["acceptance_fraction"],
        "posterior_summary": pe["summary"],
        "fisher_sigma": fisher.sigma,
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"PE report written to {args.json}")
    if args.plot:
        plot_pe_recovery(pe, truth_full, args.plot, fisher_sigma=fisher.sigma)
        print(f"PE recovery plot written to {args.plot}")


def _load_surrogate(spec: str):
    """A checkpoint path, or a registered model name (downloaded and verified on first use)."""
    from pathlib import Path

    from .models import MODELS, load_model, model_info

    if Path(spec).exists():
        return Surrogate.load(spec)
    try:
        card = model_info(spec)
    except KeyError:
        raise SystemExit(f"--model {spec!r}: no such file and not a registered model "
                         f"({', '.join(MODELS)})") from None
    if card.kind != "aligned":
        raise SystemExit(f"--model {spec!r} is a {card.kind} model; this command needs an aligned-spin one")
    return load_model(card.name, progress=True)


def cmd_models(args) -> None:
    import json

    from .models import cache_dir, list_models

    cards = list_models()
    if args.json:
        print(json.dumps([{**c.__dict__, "url": c.url} for c in cards], indent=2, default=str))
        return
    for c in cards:
        box = ", ".join(f"{k} {lo}..{hi}" for k, (lo, hi) in c.domain.items())
        print(f"{c.name:15s} [{c.status}] {c.kind}, {c.backend}, {c.size / 1e6:.0f} MB, N_train {c.n_train}")
        print(f"{'':15s} domain: {box}")
        print(f"{'':15s} accuracy: {c.accuracy}")
        print(f"{'':15s} limits: {c.limitations}")
    print(f"cache: {cache_dir()}  (override with ECCSUR_CACHE)")


def cmd_download_model(args) -> None:
    from .models import MODELS, download_model

    names = list(MODELS) if args.name == ["all"] else args.name
    for name in names:
        path = download_model(name, args.dir, force=args.force, progress=not args.quiet)
        print(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eccsur", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate an aligned waveform set")
    g.add_argument("--backend", choices=["toy", "teob", "seobnr"], default="toy",
                   help="toy (NumPy), teob (TEOBResumS-Dali) or seobnr (SEOBNRv5EHM via pyseobnr)")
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
    g.add_argument("--modes", default=None,
                   help="comma-separated (l,m) multipoles to store, e.g. '22,21,33,44'")
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_generate)

    b = sub.add_parser("build", help="build a surrogate from a training set")
    b.add_argument("--train", required=True)
    b.add_argument("--amp-rtol", type=float, default=1e-4)
    b.add_argument("--phase-rtol", type=float, default=1e-6)
    b.add_argument("--hm-rtol", type=float, default=1e-4,
                   help="SVD truncation tolerance for co-orbital higher modes")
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
    b.add_argument("--feature-map", choices=["default", "peters_pn"], default="default",
                   help="peters_pn: GR 1/nu + chi_PN + Peters (1964) flux-enhancement manifold")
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
    v.add_argument("--detector", choices=sorted(DETECTORS), default="aligo")
    v.add_argument("--f-low", type=float, default=20.0)
    v.add_argument("--json", default=None)
    v.add_argument("--plot", default=None)
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("refine", help="LOO-guided adaptive enrichment of a training set")
    r.add_argument("--train", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--n-add", type=int, required=True)
    r.add_argument("--beta", type=float, default=0.5,
                   help="error vs fill-distance trade-off in [0, 1]")
    r.add_argument("--pool-size", type=int, default=16384)
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--json", default=None)
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_refine)

    m = sub.add_parser("measurability", help="residual eccentricity Fisher study and Cutler-Vallisneri bias")
    m.add_argument("--model", required=True)
    m.add_argument("--detectors", nargs="+", choices=sorted(DETECTORS), default=["aligo", "aplus", "ce", "et_d"])
    m.add_argument("--masses", type=float, nargs="+", default=[40.0, 60.0, 80.0, 100.0, 120.0])
    m.add_argument("--snr", type=float, default=20.0)
    m.add_argument("--f-low", type=float, default=None)
    m.add_argument("--q", type=float, default=None)
    m.add_argument("--chi1", type=float, default=None)
    m.add_argument("--chi2", type=float, default=None)
    m.add_argument("--ecc", type=float, default=None)
    m.add_argument("--anomaly", type=float, default=None)
    m.add_argument("--inclination", type=float, default=None, help="inclination in degrees (enables polarisations)")
    m.add_argument("--bias-ecc", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.04, 0.08, 0.12])
    m.add_argument("--bias-mass", type=float, default=None)
    m.add_argument("--json", default=None)
    m.add_argument("--plot", default=None)
    m.set_defaults(func=cmd_measurability)

    pe = sub.add_parser("pe-demo", help="relative-binning Bayesian eccentricity recovery demo")
    pe.add_argument("--model", required=True)
    pe.add_argument("--detector", choices=sorted(DETECTORS), default="aligo")
    pe.add_argument("--total-mass", type=float, default=60.0)
    pe.add_argument("--snr", type=float, default=25.0)
    pe.add_argument("--f-low", type=float, default=None)
    pe.add_argument("--q", type=float, default=None)
    pe.add_argument("--chi1", type=float, default=None)
    pe.add_argument("--chi2", type=float, default=None)
    pe.add_argument("--ecc", type=float, default=None)
    pe.add_argument("--anomaly", type=float, default=None)
    pe.add_argument("--inclination", type=float, default=None)
    pe.add_argument("--n-bins", type=int, default=96)
    pe.add_argument("--walkers", type=int, default=24)
    pe.add_argument("--steps", type=int, default=250)
    pe.add_argument("--burn", type=int, default=80)
    pe.add_argument("--vary-extrinsic", action="store_true")
    pe.add_argument("--noise-seed", type=int, default=None)
    pe.add_argument("--seed", type=int, default=0)
    pe.add_argument("--json", default=None)
    pe.add_argument("--plot", default=None)
    pe.set_defaults(func=cmd_pe_demo)

    mo = sub.add_parser("models", help="list the published pretrained checkpoints (domain, accuracy, limits)")
    mo.add_argument("--json", action="store_true")
    mo.set_defaults(func=cmd_models)

    dm = sub.add_parser("download-model", help="download and SHA-256-verify pretrained checkpoints")
    dm.add_argument("name", nargs="+", help="model name(s) from `eccsur models`, or `all`")
    dm.add_argument("--dir", default=None, help="target directory (default: the eccsur cache)")
    dm.add_argument("--force", action="store_true", help="download again even if a verified copy exists")
    dm.add_argument("--quiet", action="store_true")
    dm.set_defaults(func=cmd_download_model)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    np.set_printoptions(precision=4)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
