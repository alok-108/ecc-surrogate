"""Compare a surrogate against held-out waveforms from the underlying model."""

from __future__ import annotations

import time

import numpy as np

from .dataset import WaveformSet
from .metrics import aligo_psd_analytic, l2_error, mismatch_psd, mismatch_real_psd, mismatch_white, start_frequency_hz
from .modes import mode_key, synthesize_polarizations
from .surrogate import Surrogate


def _stats(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def _mass_key(m: float) -> str:
    return f"mismatch_psd_{m:g}Msun"


def validate(sur: Surrogate, test: WaveformSet, total_mass=None,
             f_low: float = 20.0, psd=aligo_psd_analytic) -> dict:
    """Per-point errors plus a summary.

    ``total_mass`` (one value or a list, in Msun) turns on the PSD-weighted mismatch, reported
    as ``mismatch_psd_<M>Msun`` for each mass.
    """
    masses = [] if total_mass is None else [float(m) for m in np.atleast_1d(total_mass)]
    if len(sur.t) != len(test.t) or not np.allclose(sur.t, test.t):
        raise ValueError("test set and surrogate use different time grids")
    if test.space.names != sur.space.names:
        raise ValueError(f"parameter mismatch: {test.space.names} vs {sur.space.names}")

    shared_hm = [lm for lm in sur.modes if lm != (2, 2) and test.higher_modes and lm in test.higher_modes]

    t0 = time.perf_counter()
    amp, phase, hm_sur = sur._eval_all(test.params)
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
        for m in masses:
            row[_mass_key(m)] = mismatch_psd(h_true, h_sur, dt, m, f_low=f_low, psd=psd)
        if shared_hm and hm_sur is not None:
            true_modes = {(2, 2): h_true}
            pred_modes = {(2, 2): h_sur}
            for lm in shared_hm:
                ht_lm = test.higher_modes[lm][i]
                hs_lm = hm_sur[lm][i]
                true_modes[lm] = ht_lm
                pred_modes[lm] = hs_lm
                norm_t = float(np.sqrt(np.sum(np.abs(ht_lm) ** 2)))
                norm_s = float(np.sqrt(np.sum(np.abs(hs_lm) ** 2)))
                # Odd-m modes vanish identically at q=1, chi1=chi2; record NaN rather than 0/0.
                key = f"mismatch_mode_{mode_key(*lm)}"
                if norm_t < 1e-10 * np.sqrt(np.sum(np.abs(h_true) ** 2)) or norm_s == 0.0:
                    row[key] = float("nan")
                else:
                    row[key] = mismatch_white(ht_lm, hs_lm)
            # Multi-mode polarisation mismatches at inclined (60 deg) and edge-on (90 deg) orientations.
            for deg, iota in ((60, np.pi / 3.0), (90, np.pi / 2.0)):
                hp_t, hc_t = synthesize_polarizations(true_modes, iota)
                hp_s, hc_s = synthesize_polarizations(pred_modes, iota)
                row[f"mismatch_pol{deg}_white"] = mismatch_white(hp_t - 1j * hc_t, hp_s - 1j * hc_s)
                for m in masses:
                    row[f"mismatch_pol{deg}_{m:g}Msun"] = mismatch_real_psd(
                        hp_t, hp_s, dt, m, f_low=f_low, psd=psd
                    )
        rows.append(row)

    metrics = [k for k in rows[0] if k != "params"]
    summary = {k: _stats([r[k] for r in rows]) for k in metrics}
    worst = int(np.argmax([r["mismatch_white"] for r in rows]))

    report = {
        "n_test": len(test),
        "n_train": sur.meta.get("n_train"),
        "modes": [[int(l), int(m)] for l, m in sur.modes],
        "amp_rank": sur.amp_basis.rank,
        "phase_rank": sur.phase_basis.rank,
        "hm_ranks": sur.meta.get("hm_ranks", {}),
        "rbf": sur.rbf_options,
        "decomposition": sur.decomposition,
        "feature_opts": sur.feature_opts,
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
    if "reference" in test.meta:
        report["reference"] = test.meta["reference"]
    if masses:
        f_start = {m: max(start_frequency_hz(test.phase[i], test.t, m) for i in range(len(test)))
                   for m in masses}
        report["psd"] = {"masses": masses, "f_low": f_low,
                         "max_f_start_hz": {f"{m:g}": f for m, f in f_start.items()}}
        for m, f in f_start.items():
            if f > f_low:
                report["notes"].append(
                    f"At M = {m:g} Msun some waveforms start at {f:.1f} Hz, above f_low = {f_low} Hz, "
                    "so the PSD mismatch misses part of the band. Use a longer window or a larger mass."
                )
    return report


def plot_case(sur: Surrogate, test: WaveformSet, i: int, path) -> None:
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError('plotting needs matplotlib: pip install "ecc-surrogate[plot]"') from exc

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
