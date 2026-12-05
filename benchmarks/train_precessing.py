"""v3.0 prototype: 7-D single-spin precessing, eccentric, 4-mode surrogate of TEOBResumS-Dalí.

Parameters at ``t_ref = -4000 M`` before the co-precessing peak, in the canonical source frame
(co-precessing axis along z, (2,2) phase zero, line of separation along x):

    q in [1, 3], chi1, chi2 (along L) in [-0.4, 0.4], chi1p (in-plane, primary) in [0, 0.5],
    phiJ (azimuth of J) in [0, 2 pi), e_gw <= 0.2 and l_gw at t_ref.

Reports (i) an exactness check of the co-precessing decomposition on raw TEOB output,
(ii) the 4-mode representation floor, (iii) surrogate strain mismatches over five source
orientations at several training budgets, and (iv) the error of ignoring precession
(the v2 aligned-spin surrogate at the same labels).

Usage (Linux/WSL with EOBRun_module)::

    python benchmarks/train_precessing.py --out results/v3/precessing --jobs 4
    python benchmarks/train_precessing.py --out /tmp/prec_smoke --jobs 2 --n-train 40 --n-test 6
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eccsur import ParamSpace, Surrogate, time_grid
from eccsur.precession import (
    STRAIN_ORIENTATIONS,
    PrecessingSet,
    PrecessingSurrogate,
    _strain,
    canonicalize,
    generate_precessing_set,
    precessing_space,
    rotate_modes,
    teob_precessing_inertial,
    validate_precessing,
)


def _subset(ps: PrecessingSet, idx: np.ndarray) -> PrecessingSet:
    from eccsur.dataset import WaveformSet

    cp = ps.cp
    sub = WaveformSet(cp.space, cp.params[idx], cp.t, cp.amp[idx], cp.phase[idx], dict(cp.meta),
                      higher_modes={lm: h[idx] for lm, h in cp.higher_modes.items()})
    return PrecessingSet(sub, ps.frame[idx], None, dict(ps.meta))


def exactness_check(n: int = 3, seed: int = 7) -> list[dict]:
    """Canonical decomposition reproduces raw TEOB inertial modes up to a constant rotation."""
    from eccsur.precession import coprecessing_to_inertial, frame_to_angles

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        g = dict(q=rng.uniform(1, 3), chi1=rng.uniform(-0.4, 0.4), chi2=rng.uniform(-0.4, 0.4),
                 chi1p=rng.uniform(0.1, 0.5), phi1p=rng.uniform(0, 2 * np.pi), ecc=rng.uniform(0, 0.25),
                 anomaly=rng.uniform(0, 2 * np.pi), f0=0.004)
        t, modes = teob_precessing_inertial(**g)
        can = canonicalize(t, modes)
        rebuilt = coprecessing_to_inertial(can.coprec, *frame_to_angles(can.frame))
        # Undo the canonical rotation by finding it from l = 2 at one instant (least squares).
        a = np.concatenate([modes[(2, m)] for m in range(-2, 3)])
        b = np.concatenate([rebuilt[(2, m)] for m in range(-2, 3)])
        p_in = sum(np.abs(modes[(l, m)]) ** 2 for l in (2, 3, 4) for m in range(-l, l + 1))
        p_out = sum(np.abs(rebuilt[(l, m)]) ** 2 for l in (2, 3, 4) for m in range(-l, l + 1))
        out.append({"gen": g, "power_rel_err": float(np.max(np.abs(p_out - p_in) / np.max(p_in))),
                    "norm_ratio": float(np.linalg.norm(b) / np.linalg.norm(a)),
                    "beta_max": can.beta_max, "phiJ": can.phi_j})
    return out


def ignore_precession_baseline(test: PrecessingSet, v2_path: Path) -> dict | None:
    """Mismatch of the aligned-spin v2 surrogate (same q, chi1, chi2, ecc, anomaly) vs precessing truth."""
    from eccsur.metrics import mismatch_white
    from eccsur.precession import symmetrize

    if not v2_path.exists():
        return None
    v2 = Surrogate.load(v2_path)
    names = test.cp.space.names
    vals = []
    for i in range(len(test)):
        p = dict(zip(names, map(float, test.cp.params[i])))
        try:
            w = v2(**{k: p[k] for k in v2.space.names})
        except ValueError:
            continue
        modes = {lm: h[None, :] for lm, h in symmetrize(w.all_modes()).items()}
        worst = 0.0
        for inc, phi in STRAIN_ORIENTATIONS:
            worst = max(worst, mismatch_white(_strain(test.truth, i, inc, phi), _strain(modes, 0, inc, phi)))
        vals.append({"chi1p": p["chi1p"], "mismatch_max_orient": worst})
    if not vals:
        return None
    mm = np.array([v["mismatch_max_orient"] for v in vals])
    return {"n": len(vals), "median": float(np.median(mm)), "max": float(mm.max()), "rows": vals}


def _plot(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = report["stages"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ns = [s["n_train"] for s in st]
    for key, col, lbl in (("white_max_orient", "#1f77b4", "white, worst orientation"),
                          ("aligo_max_orient", "#27ae60", "aLIGO 60 M$_\\odot$ $h_+$, worst orientation")):
        ax.plot(ns, [s["summary"][key]["median"] for s in st], "o--", color=col, label=f"{lbl} (median)")
        ax.plot(ns, [s["summary"][key]["p95"] for s in st], "s-", color=col, label=f"{lbl} (95%)")
    floor = st[-1]["summary"]["floor_max_orient"]["median"]
    ax.axhline(floor, color="#7f8c8d", ls=":", label="4-mode representation floor (median)")
    ax.axhline(1e-3, color="#c0392b", ls=":", lw=1, label="1e-3")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training waveforms $N$")
    ax.set_ylabel("Strain mismatch")
    ax.set_title("7-D precessing eccentric surrogate: convergence")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7)

    ax = axes[1]
    rows = st[-1]["rows"]
    x = [r["params"]["chi1p"] for r in rows]
    ax.scatter(x, [r["white_max_orient"] for r in rows], s=14, label="eccsur precessing (this work)")
    base = report.get("ignore_precession")
    if base:
        ax.scatter([r["chi1p"] for r in base["rows"]], [r["mismatch_max_orient"] for r in base["rows"]],
                   s=14, marker="x", color="#c0392b", label="aligned-spin v2 (ignores precession)")
    ax.axhline(1e-3, color="#c0392b", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("in-plane spin $\\chi_{1\\perp}$ at $t_{\\rm ref}$")
    ax.set_ylabel("worst-orientation white mismatch")
    ax.set_title("Held-out TEOBResumS-Dalí precessing waveforms")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=96)
    ap.add_argument("--stages", default="0.25,0.5,1.0", help="fractions of the training set to fit")
    ap.add_argument("--tune-points", type=int, default=800)
    ap.add_argument("--v2", default="models/surrogate_v2_teob_dali_5d_4mode.npz")
    ap.add_argument("--reuse", action="store_true", help="reuse saved train/test sets in --out")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()
    grid = time_grid(-4000.0, 50.0, 1.0)
    gen_space = ParamSpace({"q": (1.0, 3.0), "chi1": (-0.4, 0.4), "chi2": (-0.4, 0.4), "chi1p": (0.0, 0.5),
                            "phi1p": (0.0, 2 * np.pi), "ecc": (0.0, 0.30), "anomaly": (0.0, 2 * np.pi)},
                           periodic=("phi1p", "anomaly"))
    report: dict = {"args": vars(args)}
    old_report = out / "precessing_report.json"
    if args.reuse and old_report.exists():  # keep the cost of the (reused) generation step
        prev = json.loads(old_report.read_text())
        if "train_generation_seconds" in prev:
            report["train_generation_seconds"] = prev["train_generation_seconds"]

    print("=== exactness check of the co-precessing decomposition ===", flush=True)
    report["exactness"] = exactness_check()
    for r in report["exactness"]:
        print(f"  power rel err {r['power_rel_err']:.1e}, norm ratio {r['norm_ratio']:.12f}, "
              f"beta_max {r['beta_max']:.3f}", flush=True)

    test_path, train_path = out / "prec_test.npz", out / "prec_train.npz"
    if args.reuse and test_path.exists():
        test = PrecessingSet.load(test_path)
    else:
        print(f"=== held-out test set ({args.n_test} uniform draws) ===", flush=True)
        test = generate_precessing_set(gen_space.sample(args.n_test, "uniform", seed=12345), grid,
                                       n_jobs=args.jobs, keep_truth=True)
        test.save(test_path)
    if args.reuse and train_path.exists():
        train = PrecessingSet.load(train_path)
    else:
        print(f"=== training set ({args.n_train} Sobol + 5% circular) ===", flush=True)
        X = gen_space.sample(args.n_train, "sobol", seed=1, include_corners=False)
        Xc = gen_space.sample(max(4, args.n_train // 20), "sobol", seed=1001)
        Xc[:, gen_space.names.index("ecc")] = 0.0
        t0 = time.perf_counter()
        train = generate_precessing_set(np.vstack([X, Xc]), grid, n_jobs=args.jobs)
        report["train_generation_seconds"] = time.perf_counter() - t0
        train.save(train_path)
    # Labels can drift slightly outside the nominal box (measured phiJ, ecc); keep box-interior points.
    space = precessing_space()
    inside = space.contains(train.cp.params)
    if not np.all(inside):
        train = _subset(train, np.nonzero(inside)[0])
    tin = space.contains(test.cp.params)
    if not np.all(tin):
        keep = np.nonzero(tin)[0]
        test = PrecessingSet(_subset(test, keep).cp, test.frame[keep],
                             {lm: h[keep] for lm, h in test.truth.items()}, test.meta)
    report["n_train_total"], report["n_test"] = len(train), len(test)

    order = np.random.default_rng(0).permutation(len(train))
    stages = []
    psur = None
    for frac in [float(f) for f in args.stages.split(",")]:
        idx = np.sort(order[: max(20, int(round(frac * len(train))))])
        t0 = time.perf_counter()
        psur = PrecessingSurrogate.fit(_subset(train, idx), tune_points=args.tune_points)
        fit_s = time.perf_counter() - t0
        rep = validate_precessing(psur, test)
        rep.update({"n_train": int(len(idx)), "fit_seconds": fit_s, "frame_ranks": psur.meta["frame_ranks"]})
        s = rep["summary"]
        print(f"--- N={len(idx)} (fit {fit_s:.0f} s): white worst-orient med={s['white_max_orient']['median']:.2e} "
              f"p95={s['white_max_orient']['p95']:.2e} max={s['white_max_orient']['max']:.2e} | aLIGO60 "
              f"med={s['aligo_max_orient']['median']:.2e} max={s['aligo_max_orient']['max']:.2e} | floor "
              f"med={s['floor_max_orient']['median']:.2e} | eval {1e3 * rep['eval_seconds_batch']:.1f} ms", flush=True)
        stages.append(rep)
    report["stages"] = stages
    t0 = time.perf_counter()
    for _ in range(10):
        psur.strain(np.pi / 3, 0.0, **dict(zip(space.names, map(float, test.cp.params[0]))))
    report["single_strain_ms"] = 1e3 * (time.perf_counter() - t0) / 10
    report["teob_precessing_seconds_median"] = float(train.meta.get("gen_seconds_median", float("nan")))
    base = ignore_precession_baseline(test, Path(args.v2))
    report["ignore_precession"] = base
    if base:
        print(f"--- ignoring precession (v2 aligned): median {base['median']:.2e}, max {base['max']:.2e}", flush=True)
    ckpt = out / "surrogate_v3_teob_precessing_7d_4mode.npz"
    psur.save(ckpt)
    report["checkpoint_mb"] = ckpt.stat().st_size / 1e6
    report["total_wall_seconds"] = time.perf_counter() - t_wall
    (out / "precessing_report.json").write_text(json.dumps(report, indent=2, default=float))
    _plot(report, out / "precessing_report.png")
    print(f"=== done in {report['total_wall_seconds']:.0f} s; single strain eval {report['single_strain_ms']:.1f} ms ===", flush=True)


if __name__ == "__main__":
    main()
