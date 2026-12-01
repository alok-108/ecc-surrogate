"""Generate, align and store sets of waveforms on a common time grid."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .eccentricity import measure
from .generators import Waveform, generate
from .sampling import ParamSpace


def time_grid(t_start: float, t_end: float, dt: float) -> np.ndarray:
    """Uniform grid from t_start to t_end (inclusive) in units of M; t = 0 is the alignment point."""
    n = int(round((t_end - t_start) / dt))
    return t_start + dt * np.arange(n + 1)


@dataclass
class WaveformSet:
    """Aligned waveforms: row i of ``amp`` / ``phase`` belongs to ``params[i]``."""

    space: ParamSpace
    params: np.ndarray  # (N, d), columns in space.names order
    t: np.ndarray  # (L,)
    amp: np.ndarray  # (N, L)
    phase: np.ndarray  # (N, L)
    meta: dict = field(default_factory=dict)
    # Quasi-circular twin of each row (same q and spins, ecc = 0), on the same grid. Filled in
    # reference mode; used by the circ_residual surrogate decomposition.
    circ_amp: np.ndarray | None = None
    circ_phase: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.params)

    def waveform(self, i: int) -> Waveform:
        return Waveform(self.t, self.amp[i], self.phase[i], 0.0,
                        self.space.as_dicts(self.params[i])[0])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.meta, "space": self.space.to_json()}
        extra = {} if self.circ_amp is None else {"circ_amp": self.circ_amp, "circ_phase": self.circ_phase}
        np.savez_compressed(path, params=self.params, t=self.t, amp=self.amp,
                            phase=self.phase, meta=json.dumps(meta), **extra)

    @classmethod
    def load(cls, path: str | Path) -> "WaveformSet":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            space = ParamSpace.from_json(meta.pop("space"))
            circ = (z["circ_amp"], z["circ_phase"]) if "circ_amp" in z.files else (None, None)
            return cls(space, z["params"], z["t"], z["amp"], z["phase"], meta, *circ)


def reference_values(pars: dict, wf: Waveform, circ: Waveform, reference: dict) -> tuple[float, float]:
    """Eccentricity and mean anomaly of ``wf`` at ``reference['t_ref']`` (in M, from alignment)."""
    if pars.get("ecc", 0.0) == 0.0:
        return 0.0, 0.0  # quasi-circular: no eccentricity, anomaly irrelevant
    method = reference.get("method", "residual_frequency")
    e, ell = measure(wf.t - wf.t_ref, wf.phase, reference["t_ref"], method,
                     circ.t - circ.t_ref, circ.phase, t_max=reference.get("t_max", -50.0))
    return float(e[0]), float(ell[0])


def _one(args):
    """Returns (waveform, circular twin, reference labels, error, seconds in the model call)."""
    backend, pars, t_grid, reference = args
    t0 = time.perf_counter()
    gen_seconds = float("nan")
    try:
        raw = generate(backend, **pars)
        gen_seconds = time.perf_counter() - t0  # model cost only, not labelling or resampling
        circ = ref = None
        if reference:
            circ_raw = raw if pars.get("ecc", 0.0) == 0.0 else generate(backend, **{**pars, "ecc": 0.0})
            ref = reference_values(pars, raw, circ_raw, reference)
            circ = circ_raw.resample(t_grid)
        wf = raw.resample(t_grid)
    except Exception as exc:  # keep going; one bad point should not kill a long run
        return None, None, None, f"{type(exc).__name__}: {exc}", gen_seconds
    return wf, circ, ref, None, gen_seconds


def generate_set(space: ParamSpace, X: np.ndarray, backend: str, t_grid: np.ndarray,
                 gen_kwargs: dict | None = None, n_jobs: int = 1, verbose: bool = True,
                 reference: dict | None = None, ecc_max: float | None = None) -> WaveformSet:
    """Run the generator at every row of ``X`` and resample onto ``t_grid``.

    Without ``reference`` the set is labelled by the generator inputs (``space``). With
    ``reference = {"t_ref": -4000.0, "method": "residual_frequency"}``, each waveform's
    eccentricity and mean anomaly are measured at t_ref (see ``eccsur.eccentricity``). These
    measured values replace the generator's ``ecc`` and ``anomaly`` as labels, and the
    returned set uses a polar (ecc, anomaly) parameter space. Points with a measured
    eccentricity above ``ecc_max`` are dropped.

    Failed points are dropped and listed in ``meta["failed"]``.
    """
    X = np.atleast_2d(X)
    gen_kwargs = dict(gen_kwargs or {})
    jobs = [(backend, {**gen_kwargs, **p}, t_grid, reference) for p in space.as_dicts(X)]

    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            results = list(pool.map(_one, jobs, chunksize=max(1, len(jobs) // (4 * n_jobs))))
    else:
        results = []
        for k, job in enumerate(jobs):
            results.append(_one(job))
            if verbose and (k + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  generated {k + 1}/{len(jobs)}", flush=True)

    keep, refs, amps, phases, times, failed = [], [], [], [], [], []
    circ_amps, circ_phases = [], []
    n_out_of_box = 0
    for i, (wf, circ, ref, err, sec) in enumerate(results):
        times.append(sec)
        if wf is None:
            failed.append({"params": jobs[i][1], "error": err})
            continue
        if ref is not None and ecc_max is not None and ref[0] > ecc_max:
            n_out_of_box += 1
            continue
        keep.append(i)
        refs.append(ref)
        amps.append(wf.amp)
        phases.append(wf.phase)
        if circ is not None:
            circ_amps.append(circ.amp)
            circ_phases.append(circ.phase)
    if not keep:
        raise RuntimeError("no usable waveforms" + (f"; first error: {failed[0]['error']}" if failed else ""))
    if verbose and failed:
        print(f"  {len(failed)} of {len(jobs)} points failed (see meta['failed'])")

    meta = {
        "backend": backend,
        "gen_kwargs": gen_kwargs,
        "failed": failed,
        "gen_seconds_mean": float(np.nanmean(times)),
        "gen_seconds_median": float(np.nanmedian(times)),
    }
    if reference is None:
        return WaveformSet(space, X[keep], np.asarray(t_grid, float), np.array(amps),
                           np.array(phases), meta)

    # Relabel by the measured reference eccentricity and anomaly.
    ecc_ref = np.array([r[0] for r in refs])
    ell_ref = np.array([r[1] for r in refs])
    other = [n for n in space.names if n not in ("ecc", "anomaly")]
    bounds = {n: space.bounds[n] for n in other}
    bounds["ecc"] = (0.0, float(ecc_max) if ecc_max is not None else float(ecc_ref.max()))
    bounds["anomaly"] = (0.0, 2.0 * np.pi)
    fixed = {k: v for k, v in space.fixed.items() if k not in ("ecc", "anomaly")}
    ref_space = ParamSpace(bounds, fixed, tuple(p for p in space.periodic if p in other),
                           polar=("ecc", "anomaly"))
    cols = [X[keep, space.names.index(n)] for n in other] + [ecc_ref, ell_ref]
    meta.update({
        "reference": dict(reference),
        "gen_space": space.to_json(),
        "gen_params": X[keep].tolist(),
        "n_out_of_box": n_out_of_box,
    })
    if verbose:
        print(f"  measured at t_ref = {reference['t_ref']} M: ecc in [{ecc_ref.min():.4f}, "
              f"{ecc_ref.max():.4f}]; {n_out_of_box} points above ecc_max dropped")
    return WaveformSet(ref_space, np.column_stack(cols), np.asarray(t_grid, float),
                       np.array(amps), np.array(phases), meta,
                       np.array(circ_amps), np.array(circ_phases))
