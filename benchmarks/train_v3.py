"""v3.0 training driver: one script for every aligned-spin 4-mode ``peters_pn`` surrogate.

Generalises the Pillar 1 recipe (Sobol base set + circular twins, Rippa-LOO adaptive
enrichment in the GR ``peters_pn`` manifold, held-out uniform test set) to any backend and
any eccentricity range:

* ``--backend seobnr``: train directly on SEOBNRv5EHM (``pyseobnr``), the eccentric EOB
  model that sits closest to SXS NR (Pillar 2), giving NR-grade fidelity at surrogate speed.
* ``--backend teob --ecc-max 0.4``: extend TEOBResumS-Dalí beyond the v2 ``e_ref <= 0.2`` box.

Labels are always the standardised ``(e_gw, l_gw)`` measured at ``--t-ref`` (default
-4000 M before the (2,2) peak), so surrogates trained on different models share one
parameterisation and can be compared point-by-point.

Usage (WSL / Linux with TEOB and pyseobnr importable)::

    python benchmarks/train_v3.py --backend seobnr --name seobnr_5d_e020 --out results/v3/seobnr
    python benchmarks/train_v3.py --backend teob --ecc-max 0.40 --ecc-gen-max 0.62 \
        --name teob_5d_e040 --out results/v3/teob_e040
    python benchmarks/train_v3.py --backend toy --n-base 200 --rounds 1 --n-test 24 --out /tmp/v3toy
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from eccsur import ParamSpace, Surrogate, generate_set, refine_dataset, time_grid, validate
from eccsur.dataset import WaveformSet

MODES = ((2, 2), (2, 1), (3, 3), (4, 4))
SUMMARY_KEYS = ("mismatch_white", "mismatch_psd_60Msun", "mismatch_psd_120Msun",
                "mismatch_pol60_60Msun", "mismatch_pol90_60Msun")


def _compact(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if k != "rows"}


def _worst_rows(rep: dict, test: WaveformSet, k: int = 5) -> list[dict]:
    rows = rep.get("rows", [])
    order = np.argsort([-r.get("mismatch_white", 0.0) for r in rows])[:k]
    out = []
    for i in order:
        r = rows[int(i)]
        out.append({"params": dict(zip(test.space.names, map(float, test.params[int(i)]))),
                    **{kk: float(r[kk]) for kk in SUMMARY_KEYS if kk in r}})
    return out


def _plot(report: dict, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = report["stages"]
    ns = [s["n_train"] for s in stages]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    styles = {"mismatch_white": ("#1f77b4", "(2,2) white"),
              "mismatch_psd_60Msun": ("#27ae60", "(2,2) aLIGO 60 M$_\\odot$"),
              "mismatch_pol90_60Msun": ("#8e44ad", "4-mode 90° 60 M$_\\odot$")}
    for key, (col, lbl) in styles.items():
        if key not in stages[0]["summary"]:
            continue
        ax.plot(ns, [s["summary"][key]["max"] for s in stages], "s-", color=col, lw=2, label=f"{lbl} max")
        ax.plot(ns, [s["summary"][key]["median"] for s in stages], "o--", color=col, lw=1.2, alpha=0.8,
                label=f"{lbl} median")
    ax.axhline(1e-3, color="#c0392b", ls=":", lw=1.2, label="1e-3")
    ax.set_yscale("log")
    ax.set_xlabel("Training waveforms $N$")
    ax.set_ylabel("Mismatch")
    ax.set_title("Convergence under LOO-adaptive enrichment")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    final = stages[-1]
    e = np.array(final["test_ecc"])
    mm = np.array(final["test_mm_white"])
    sc = ax.scatter(e, mm, c=np.array(final["test_q"]), cmap="viridis", s=14)
    fig.colorbar(sc, ax=ax, label="q")
    ax.axhline(1e-3, color="#c0392b", ls=":", lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("$e_{\\rm gw}$ at $t_{\\rm ref}$")
    ax.set_ylabel("(2,2) white mismatch")
    ax.set_title(f"Held-out test set (N={final['n_train']})")
    ax.grid(True, which="both", alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_spaces(args) -> tuple[ParamSpace, np.ndarray, dict, dict, float]:
    if args.backend == "toy":
        space = ParamSpace({"q": (1.0, 2.5), "ecc": (0.0, 0.18), "anomaly": (0.0, 2.0 * np.pi)},
                           {"chi1": 0.0, "chi2": 0.0}, periodic=("anomaly",))
        return (space, time_grid(-600.0, 0.0, 1.0), {"f0": 0.008, "dt": 0.5},
                {"t_ref": -600.0, "method": "residual_frequency"}, 0.14)
    space = ParamSpace(
        {"q": (1.0, args.q_max), "chi1": (-args.chi_max, args.chi_max), "chi2": (-args.chi_max, args.chi_max),
         "ecc": (0.0, args.ecc_gen_max), "anomaly": (0.0, 2.0 * np.pi)},
        periodic=("anomaly",),
    )
    grid = time_grid(args.t_ref, args.t_end, args.dt)
    gen_kwargs = {"f0": args.f0}
    if args.backend == "teob":
        gen_kwargs["ecc_freq"] = 3
    ref = {"t_ref": args.t_ref, "method": "residual_frequency"}
    return space, grid, gen_kwargs, ref, args.ecc_max


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["teob", "seobnr", "toy"], default="seobnr")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="checkpoint stem; default surrogate_v3_<backend>_5d_4mode")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--q-max", type=float, default=3.0)
    ap.add_argument("--chi-max", type=float, default=0.5)
    ap.add_argument("--ecc-max", type=float, default=0.20, help="max measured e_gw at t_ref kept in the box")
    ap.add_argument("--ecc-gen-max", type=float, default=0.30, help="max generator eccentricity at f0")
    ap.add_argument("--f0", type=float, default=0.004, help="generator start M f_GW")
    ap.add_argument("--t-ref", type=float, default=-4000.0)
    ap.add_argument("--t-end", type=float, default=50.0)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--n-base", type=int, default=1800)
    ap.add_argument("--n-add-round", type=int, default=450)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--tune-points", type=int, default=800)
    ap.add_argument("--min-sep", type=float, default=0.025)
    ap.add_argument("--save-sets", action="store_true", help="also save train/test WaveformSets (large)")
    ap.add_argument("--reuse-test", default=None, help="path of a saved test WaveformSet to reuse")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or f"surrogate_v3_{args.backend}_5d_4mode"
    t_wall = time.perf_counter()
    space, grid, gen_kwargs, ref, ecc_max = build_spaces(args)
    masses_val = [60.0, 120.0]
    tune_pts = args.tune_points if args.backend != "toy" else 200
    modes = MODES if args.backend != "toy" else ((2, 2),)

    if args.backend == "teob":
        from eccsur.generators import check_eccentric_support

        check_eccentric_support(0.004)

    if args.reuse_test:
        test = WaveformSet.load(args.reuse_test)
        print(f"=== [1/3] Reusing held-out test set {args.reuse_test} ({len(test)}) ===", flush=True)
    else:
        print(f"=== [1/3] Held-out test set ({args.n_test} uniform draws) ===", flush=True)
        X_test = space.sample(args.n_test, "uniform", seed=12345)
        test = generate_set(space, X_test, args.backend, grid, gen_kwargs, n_jobs=args.jobs,
                            reference=ref, ecc_max=ecc_max, modes=modes)
        if args.save_sets:
            test.save(out / f"{name}_test.npz")

    print(f"=== [2/3] Base Sobol training set ({args.n_base} + corners + circular) ===", flush=True)
    X_base = space.sample(args.n_base, "sobol", seed=1, include_corners=True)
    n_circ = max(4, int(round(0.05 * len(X_base))))
    Xc = space.sample(n_circ, "sobol", seed=1001)
    Xc[:, space.names.index("ecc")] = 0.0
    t0 = time.perf_counter()
    train = generate_set(space, np.vstack([X_base, Xc]), args.backend, grid, gen_kwargs,
                         n_jobs=args.jobs, reference=ref, ecc_max=ecc_max, modes=modes)
    gen_wall = time.perf_counter() - t0
    print(f"  base set: {len(train)} kept, {len(train.meta['failed'])} failed, "
          f"{train.meta['n_out_of_box']} above ecc_max, {gen_wall:.0f} s wall, "
          f"median model call {1e3 * train.meta['gen_seconds_median']:.1f} ms", flush=True)

    stages, diags = [], []

    def fit_and_validate(stage: str, tr: WaveformSet) -> Surrogate:
        t_fit = time.perf_counter()
        sur = Surrogate.fit(tr, feature_map="peters_pn", tune_scales=True, tune_points=tune_pts, hm_rtol=1e-4)
        fit_s = time.perf_counter() - t_fit
        rep = validate(sur, test, total_mass=masses_val if args.backend != "toy" else None)
        s = rep["summary"]
        line = " | ".join(f"{k.replace('mismatch_', '')} med={s[k]['median']:.2e} max={s[k]['max']:.2e}"
                          for k in SUMMARY_KEYS if k in s)
        print(f"--- {stage} (N={len(tr)}, fit {fit_s:.0f} s): {line}", flush=True)
        rows = rep.get("rows", [])
        stages.append({
            "stage": stage, "n_train": int(len(tr)), "fit_seconds": fit_s, **_compact(rep),
            "worst": _worst_rows(rep, test),
            "test_ecc": test.params[:, test.space.names.index("ecc")].tolist(),
            "test_q": test.params[:, test.space.names.index("q")].tolist(),
            "test_mm_white": [float(r["mismatch_white"]) for r in rows],
        })
        return sur

    sur = fit_and_validate("base", train)
    print(f"=== [3/3] {args.rounds} LOO-adaptive rounds (+{args.n_add_round} each) ===", flush=True)
    for r in range(1, args.rounds + 1):
        train, diag = refine_dataset(train, sur, args.n_add_round, n_jobs=args.jobs, beta=0.55,
                                     pool_size=24576, min_sep=args.min_sep, seed=100 + r)
        diags.append(diag)
        sur = fit_and_validate(f"adaptive_r{r}", train)

    ckpt = out / f"{name}.npz"
    sur.save(ckpt)
    if args.save_sets:
        train.save(out / f"{name}_train.npz")
    print(f"Saved {ckpt} ({ckpt.stat().st_size / 1e6:.1f} MB)", flush=True)

    model_versions = {}
    for mod in ("pyseobnr", "EOBRun_module", "numpy", "scipy"):
        try:
            m = __import__(mod)
            model_versions[mod] = str(getattr(m, "__version__", "built"))
        except ImportError:
            pass
    report = {
        "backend": args.backend,
        "args": vars(args),
        "platform": platform.platform(),
        "versions": model_versions,
        "n_test": int(len(test)),
        "gen_seconds_median": float(train.meta.get("gen_seconds_median", float("nan"))),
        "total_wall_seconds": time.perf_counter() - t_wall,
        "stages": stages,
        "adaptive_diagnostics": diags,
    }
    (out / f"{name}.json").write_text(json.dumps(report, indent=2, default=float))
    _plot(report, out / f"{name}.png",
          f"{name}: {args.backend}, q<={args.q_max:g}, |chi|<={args.chi_max:g}, e_gw<={ecc_max:g} at {args.t_ref:g} M")
    print(f"=== done in {time.perf_counter() - t_wall:.0f} s ===", flush=True)


if __name__ == "__main__":
    main()
