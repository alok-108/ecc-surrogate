"""Generate, align and store sets of waveforms on a common time grid."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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

    def __len__(self) -> int:
        return len(self.params)

    def waveform(self, i: int) -> Waveform:
        return Waveform(self.t, self.amp[i], self.phase[i], 0.0,
                        self.space.as_dicts(self.params[i])[0])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.meta, "space": self.space.to_json()}
        np.savez_compressed(path, params=self.params, t=self.t, amp=self.amp,
                            phase=self.phase, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "WaveformSet":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            space = ParamSpace.from_json(meta.pop("space"))
            return cls(space, z["params"], z["t"], z["amp"], z["phase"], meta)


def _one(args):
    backend, pars, t_grid = args
    t0 = time.perf_counter()
    try:
        wf = generate(backend, **pars).resample(t_grid)
    except Exception as exc:  # keep going; one bad point should not kill a long run
        return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0
    return wf, None, time.perf_counter() - t0


def generate_set(space: ParamSpace, X: np.ndarray, backend: str, t_grid: np.ndarray,
                 gen_kwargs: dict | None = None, n_jobs: int = 1,
                 verbose: bool = True) -> WaveformSet:
    """Run the generator at every row of ``X`` and resample onto ``t_grid``.

    Failed points are dropped and listed in ``meta["failed"]``.
    """
    X = np.atleast_2d(X)
    gen_kwargs = dict(gen_kwargs or {})
    jobs = [(backend, {**gen_kwargs, **p}, t_grid) for p in space.as_dicts(X)]

    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            results = list(pool.map(_one, jobs, chunksize=max(1, len(jobs) // (4 * n_jobs))))
    else:
        results = []
        for k, job in enumerate(jobs):
            results.append(_one(job))
            if verbose and (k + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  generated {k + 1}/{len(jobs)}", flush=True)

    keep, amps, phases, times, failed = [], [], [], [], []
    for i, (wf, err, sec) in enumerate(results):
        times.append(sec)
        if wf is None:
            failed.append({"params": jobs[i][1], "error": err})
            continue
        keep.append(i)
        amps.append(wf.amp)
        phases.append(wf.phase)
    if not keep:
        raise RuntimeError(f"every waveform failed; first error: {failed[0]['error']}")
    if verbose and failed:
        print(f"  {len(failed)} of {len(jobs)} points failed (see meta['failed'])")

    meta = {
        "backend": backend,
        "gen_kwargs": gen_kwargs,
        "failed": failed,
        "gen_seconds_mean": float(np.mean(times)),
        "gen_seconds_median": float(np.median(times)),
    }
    return WaveformSet(space, X[keep], np.asarray(t_grid, float), np.array(amps),
                       np.array(phases), meta)
