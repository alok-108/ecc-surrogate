"""Compare a surrogate against held-out waveforms from the underlying model."""

from __future__ import annotations

import time

import numpy as np

from .dataset import WaveformSet
from .metrics import aligo_psd_analytic, l2_error, mismatch_psd, mismatch_white, start_frequency_hz
from .surrogate import Surrogate


def _stats(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def validate(sur: Surrogate, test: WaveformSet, total_mass: float | None = None,
             f_low: float = 20.0, psd=aligo_psd_analytic) -> dict:
    """Per-point errors plus a summary. PSD mismatch is only computed if ``total_mass`` is given."""
    if len(sur.t) != len(test.t) or not np.allclose(sur.t, test.t):
        raise ValueError("test set and surrogate use different time grids")
    if test.space.names != sur.space.names:
        raise ValueError(f"parameter mismatch: {test.space.names} vs {sur.space.names}")

    t0 = time.perf_counter()
    amp, phase = sur.evaluate(test.params)
    batch_seconds = (time.perf_counter() - t0) / len(test)

    single = sur.space.as_dicts(test.params[:1])[0]
    single = {k: single[k] for k in sur.space.names}
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        sur(**single)
    single_seconds = (time.perf_counter() - t0) / reps

    dt = float(test.t[1] - test.t[0])
    rows = []
    for i in range(len(test)):
        h_true = test.amp[i] * np.exp(-1j * test.phase[i])
        h_sur = amp[i] * np.exp(-1j * phase[i])
        row = {
            "params": dict(zip(sur.space.names, map(float, test.params[i]))),
            "mismatch_white": mismatch_white(h_true, h_sur),
            "l2_error": l2_error(h_true, h_sur),
            "max_abs_phase_err": float(np.max(np.abs(phase[i] - test.phase[i]))),
            "max_rel_amp_err": float(np.max(np.abs(amp[i] - test.amp[i])) / np.max(test.amp[i])),
        }
        if total_mass is not None:
            row["mismatch_psd"] = mismatch_psd(h_true, h_sur, dt, total_mass, f_low=f_low, psd=psd)
        rows.append(row)

    metrics = [k for k in rows[0] if k != "params"]
    summary = {k: _stats([r[k] for r in rows]) for k in metrics}
    worst = int(np.argmax([r["mismatch_white"] for r in rows]))

    report = {
        "n_test": len(test),
        "n_train": sur.meta.get("n_train"),
        "amp_rank": sur.amp_basis.rank,
        "phase_rank": sur.phase_basis.rank,
        "rbf": sur.rbf_options,
        "summary": summary,
        "worst_index": worst,
        "worst": rows[worst],
        "timing": {
            "surrogate_seconds_single_call": single_seconds,
            "surrogate_seconds_per_waveform_batched": batch_seconds,
            "model_seconds_per_waveform": test.meta.get("gen_seconds_mean"),
        },
        "rows": rows,
        "notes": [],
    }
    gen = report["timing"]["model_seconds_per_waveform"]
    if gen:
        report["timing"]["speedup_single_call"] = gen / single_seconds
    if test.meta.get("backend") == "toy":
        report["notes"].append("Toy backend: these numbers test the pipeline, not the physics.")
    if total_mass is not None:
        f_start = start_frequency_hz(test.phase[0], test.t, total_mass)
        report["psd"] = {"total_mass": total_mass, "f_low": f_low, "f_start_hz": f_start}
        if f_start > f_low:
            report["notes"].append(
                f"Waveforms start at about {f_start:.1f} Hz, above f_low = {f_low} Hz at "
                f"M = {total_mass} Msun, so the PSD mismatch misses part of the band. "
                "Use a longer time window or a larger total mass."
            )
    return report


def plot_case(sur: Surrogate, test: WaveformSet, i: int, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    amp, phase = sur.evaluate(test.params[i : i + 1])
    t = test.t
    h_true = test.amp[i] * np.exp(-1j * test.phase[i])
    h_sur = amp[0] * np.exp(-1j * phase[0])
    label = ", ".join(f"{k}={v:.3g}" for k, v in zip(sur.space.names, test.params[i]))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(t, h_true.real, lw=1.0, label="model")
    axes[0].plot(t, h_sur.real, lw=1.0, ls="--", label="surrogate")
    axes[0].set_ylabel("Re h22")
    axes[0].legend(loc="upper left")
    axes[0].set_title(label)
    axes[1].plot(t, phase[0] - test.phase[i], lw=1.0)
    axes[1].set_ylabel("phase error [rad]")
    axes[2].plot(t, (amp[0] - test.amp[i]) / np.max(test.amp[i]), lw=1.0)
    axes[2].set_ylabel("amp error / max amp")
    axes[2].set_xlabel("t [M]")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
