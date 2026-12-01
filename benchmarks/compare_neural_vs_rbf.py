"""Head-to-head benchmark: Polyharmonic Quintic RBF vs Learned Neural & FNO Surrogates.

Evaluates four surrogate families on the EXACT SAME training and held-out test sets
(TEOBResumS-Dalí 5-D aligned-spin by default, or toy for local smoke testing):
  1. SVD + Quintic Polyharmonic RBF (``--spin-basis eff --tune-scales``)
  2. SVD + Random Fourier Features (pure NumPy/SciPy baseline)
  3. SVD + PyTorch Fourier-Encoded Residual MLP (``NeuralSurrogate``)
  4. Direct 1-D Fourier Neural Operator (``FNOSurrogate``)

Usage:
    python benchmarks/compare_neural_vs_rbf.py --out results/neural_vs_rbf --jobs 4
    python benchmarks/compare_neural_vs_rbf.py --backend toy --out results/toy_ml --n-train 96 --n-test 24
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eccsur import ParamSpace, Surrogate, generate_set, time_grid, validate
from eccsur.generators import check_eccentric_support
from eccsur.neural import FNOSurrogate, NeuralSurrogate, RandomFourierSurrogate, torch_available


def _plot_comparison(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results.keys())
    wrapped = [n.replace(" + ", " +\n").replace(" (", "\n(") for n in names]
    meds = [results[k]["white_median"] for k in names]
    maxs = [results[k]["white_max"] for k in names]
    t_single = [results[k]["single_call_ms"] for k in names]
    t_batch = [results[k]["batched_call_ms"] for k in names]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    x = np.arange(len(names))
    w = 0.34
    axes[0].bar(x - w / 2, meds, w, label="Median mismatch", color="#2980b9", alpha=0.9)
    axes[0].bar(x + w / 2, maxs, w, label="Max mismatch", color="#c0392b", alpha=0.85)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(wrapped, fontsize=8.5)
    axes[0].set_ylabel("White-noise mismatch")
    axes[0].set_title("Accuracy on identical held-out waveforms")
    axes[0].grid(True, which="both", axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, frameon=False)

    axes[1].bar(x - w / 2, t_single, w, label="Single call [ms]", color="#27ae60", alpha=0.9)
    axes[1].bar(x + w / 2, t_batch, w, label="Batched per waveform [ms]", color="#8e44ad", alpha=0.85)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(wrapped, fontsize=8.5)
    axes[1].set_ylabel("CPU inference time [ms]")
    axes[1].set_title("Inference throughput")
    axes[1].grid(True, which="both", axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, frameon=False)

    fig.suptitle("Polyharmonic RBF vs Learned Neural & FNO Surrogates (5-D Aligned-Spin TEOBResumS-Dalí)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["teob", "toy"], default="teob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=1600)
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--mlp-epochs", type=int, default=650)
    ap.add_argument("--fno-epochs", type=int, default=220)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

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
        spin_basis = "eff"
    else:
        gen_space = ParamSpace(
            {"q": (1.0, 2.5), "ecc": (0.0, 0.16), "anomaly": (0.0, 2.0 * np.pi)},
            {"chi1": 0.0, "chi2": 0.0},
            periodic=("anomaly",),
        )
        grid = time_grid(-600.0, 0.0, 1.0)
        gen_kwargs = {"f0": 0.008, "dt": 0.5}
        ref = {"t_ref": -600.0, "method": "residual_frequency"}
        ecc_max = 0.12
        spin_basis = None

    print(f"=== Generating shared {args.backend} train ({args.n_train}) & test ({args.n_test}) sets ===", flush=True)
    X_tr = gen_space.sample(args.n_train, "sobol", seed=1, include_corners=True)
    n_circ = max(4, int(round(0.05 * len(X_tr))))
    Xc = gen_space.sample(n_circ, "sobol", seed=1001)
    Xc[:, gen_space.names.index("ecc")] = 0.0
    X_tr = np.vstack([X_tr, Xc])
    train = generate_set(gen_space, X_tr, args.backend, grid, gen_kwargs, n_jobs=args.jobs,
                         reference=ref, ecc_max=ecc_max)
    test = generate_set(gen_space, gen_space.sample(args.n_test, "uniform", seed=12345),
                        args.backend, grid, gen_kwargs, n_jobs=args.jobs,
                        reference=ref, ecc_max=ecc_max)

    summary = {}

    def record(label: str, model, fit_seconds: float):
        rep = validate(model, test, total_mass=[60.0, 120.0])
        s = rep["summary"]
        tm = rep["timing"]
        entry = {
            "n_train": len(train),
            "n_test": len(test),
            "fit_seconds": float(fit_seconds),
            "n_params": model.meta.get("n_params"),
            "white_median": s["mismatch_white"]["median"],
            "white_p95": s["mismatch_white"]["p95"],
            "white_max": s["mismatch_white"]["max"],
            "aligo_60_median": s["mismatch_psd_60Msun"]["median"],
            "aligo_60_max": s["mismatch_psd_60Msun"]["max"],
            "aligo_120_median": s["mismatch_psd_120Msun"]["median"],
            "aligo_120_max": s["mismatch_psd_120Msun"]["max"],
            "single_call_ms": tm["surrogate_seconds_single_call"] * 1e3,
            "batched_call_ms": tm["surrogate_seconds_per_waveform_batched"] * 1e3,
        }
        summary[label] = entry
        print(f"  {label:24s} fit={fit_seconds:5.1f}s | white med={entry['white_median']:.2e} "
              f"max={entry['white_max']:.2e} | aLIGO60 med={entry['aligo_60_median']:.2e} | "
              f"single={entry['single_call_ms']:.2f} ms, batch={entry['batched_call_ms']:.2f} ms",
              flush=True)

    # 1. Polyharmonic Quintic RBF (eccsur flagship)
    t0 = time.perf_counter()
    rbf = Surrogate.fit(train, spin_basis=spin_basis, tune_scales=True, tune_points=min(800, len(train)))
    record("SVD + Quintic RBF", rbf, time.perf_counter() - t0)

    # 2. Random Fourier Features (pure NumPy baseline)
    t0 = time.perf_counter()
    rff = RandomFourierSurrogate.fit(train, n_features=min(768, max(256, len(train) // 2)),
                                     gamma=2.5, reg=1e-6, spin_basis=spin_basis)
    record("SVD + Random Fourier", rff, time.perf_counter() - t0)

    if torch_available():
        # 3. PyTorch Fourier-Encoded Residual MLP on SVD coefficients
        t0 = time.perf_counter()
        mlp = NeuralSurrogate.fit(train, hidden_dim=256, n_blocks=4, n_fourier=32,
                                  epochs=args.mlp_epochs, spin_basis=spin_basis)
        record("SVD + ResMLP (PyTorch)", mlp, time.perf_counter() - t0)

        # 4. Direct 1-D Fourier Neural Operator
        t0 = time.perf_counter()
        fno = FNOSurrogate.fit(train, n_grid=256, modes=48, width=48, n_layers=3,
                               epochs=args.fno_epochs, spin_basis=spin_basis)
        record("Direct FNO-1D (PyTorch)", fno, time.perf_counter() - t0)
    else:
        print("  PyTorch not installed; skipping ResMLP and FNO-1D.", flush=True)

    report = {"backend": args.backend, "n_train": len(train), "n_test": len(test), "models": summary}
    (out / "neural_vs_rbf_report.json").write_text(json.dumps(report, indent=2))
    _plot_comparison(summary, out / "neural_vs_rbf.png")
    print("Saved:", out / "neural_vs_rbf_report.json")


if __name__ == "__main__":
    main()
