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
from .modes import parse_modes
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
    # Optional higher multipoles: (l, m) -> complex array of shape (N, L) on ``t``.
    higher_modes: dict[tuple[int, int], np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.params)

    @property
    def modes(self) -> tuple[tuple[int, int], ...]:
        if not self.higher_modes:
            return ((2, 2),)
        return ((2, 2),) + tuple(self.higher_modes.keys())

    def waveform(self, i: int) -> Waveform:
        hm = None if not self.higher_modes else {lm: arr[i] for lm, arr in self.higher_modes.items()}
        return Waveform(self.t, self.amp[i], self.phase[i], 0.0,
                        self.space.as_dicts(self.params[i])[0], higher_modes=hm)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.meta, "space": self.space.to_json()}
        extra: dict[str, np.ndarray] = {}
        if self.circ_amp is not None:
            extra["circ_amp"] = self.circ_amp
            extra["circ_phase"] = self.circ_phase
        if self.higher_modes:
            meta["higher_modes"] = [[int(l), int(m)] for l, m in self.higher_modes]
            for (l, m), arr in self.higher_modes.items():
                extra[f"hm_{l}_{m}_re"] = np.asarray(arr.real, dtype=float)
                extra[f"hm_{l}_{m}_im"] = np.asarray(arr.imag, dtype=float)
        np.savez_compressed(path, params=self.params, t=self.t, amp=self.amp,
                            phase=self.phase, meta=json.dumps(meta), **extra)

    @classmethod
    def load(cls, path: str | Path) -> "WaveformSet":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            space = ParamSpace.from_json(meta.pop("space"))
            circ = (z["circ_amp"], z["circ_phase"]) if "circ_amp" in z.files else (None, None)
            hm: dict[tuple[int, int], np.ndarray] | None = None
            if "higher_modes" in meta:
                hm_list = meta.pop("higher_modes")
                hm = {}
                for l, m in hm_list:
                    hm[(int(l), int(m))] = z[f"hm_{l}_{m}_re"] + 1j * z[f"hm_{l}_{m}_im"]
            return cls(space, z["params"], z["t"], z["amp"], z["phase"], meta, *circ, higher_modes=hm)

    @classmethod
    def concat(cls, sets: list["WaveformSet"]) -> "WaveformSet":
        """Merge multiple WaveformSets sharing the same grid, space, and mode list."""
        if not sets:
            raise ValueError("need at least one WaveformSet to concatenate")
        first = sets[0]
        for s in sets[1:]:
            if s.space.names != first.space.names or s.space.polar != first.space.polar:
                raise ValueError("cannot concatenate WaveformSets with different parameter spaces")
            if len(s.t) != len(first.t) or not np.allclose(s.t, first.t):
                raise ValueError("cannot concatenate WaveformSets with different time grids")
            if s.modes != first.modes:
                raise ValueError(f"mode mismatch: {s.modes} vs {first.modes}")

        bounds = {
            n: (min(s.space.bounds[n][0] for s in sets), max(s.space.bounds[n][1] for s in sets))
            for n in first.space.names
        }
        space = ParamSpace(bounds, dict(first.space.fixed), first.space.periodic, first.space.polar)
        params = np.vstack([s.params for s in sets])
        amp = np.vstack([s.amp for s in sets])
        phase = np.vstack([s.phase for s in sets])
        has_circ = all(s.circ_amp is not None and s.circ_phase is not None for s in sets)
        circ_amp = np.vstack([s.circ_amp for s in sets]) if has_circ else None
        circ_phase = np.vstack([s.circ_phase for s in sets]) if has_circ else None
        hm = None
        if first.higher_modes:
            hm = {lm: np.vstack([s.higher_modes[lm] for s in sets]) for lm in first.higher_modes}
        meta = dict(first.meta)
        meta["failed"] = [f for s in sets for f in s.meta.get("failed", [])]
        if all("gen_params" in s.meta for s in sets):
            meta["gen_params"] = [row for s in sets for row in s.meta["gen_params"]]
        meta["n_out_of_box"] = sum(int(s.meta.get("n_out_of_box", 0)) for s in sets)
        return cls(space, params, first.t.copy(), amp, phase, meta, circ_amp, circ_phase, higher_modes=hm)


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
            if pars.get("ecc", 0.0) == 0.0:
                circ_raw = raw
            else:
                # Circular twin only needs (2,2) for reference-time eccentricity measurement.
                circ_pars = {**pars, "ecc": 0.0, "modes": ((2, 2),)}
                circ_raw = generate(backend, **circ_pars)
            ref = reference_values(pars, raw, circ_raw, reference)
            circ = circ_raw.resample(t_grid)
        wf = raw.resample(t_grid)
    except Exception as exc:  # keep going; one bad point should not kill a long run
        return None, None, None, f"{type(exc).__name__}: {exc}", gen_seconds
    return wf, circ, ref, None, gen_seconds


def generate_set(space: ParamSpace, X: np.ndarray, backend: str, t_grid: np.ndarray,
                 gen_kwargs: dict | None = None, n_jobs: int = 1, verbose: bool = True,
                 reference: dict | None = None, ecc_max: float | None = None,
                 modes=None) -> WaveformSet:
    """Run the generator at every row of ``X`` and resample onto ``t_grid``.

    Without ``reference`` the set is labelled by the generator inputs (``space``). With
    ``reference = {"t_ref": -4000.0, "method": "residual_frequency"}``, each waveform's
    eccentricity and mean anomaly are measured at t_ref (see ``eccsur.eccentricity``). These
    measured values replace the generator's ``ecc`` and ``anomaly`` as labels, and the
    returned set uses a polar (ecc, anomaly) parameter space. Points with a measured
    eccentricity above ``ecc_max`` are dropped.

    ``modes`` requests additional ``(l, m)`` multipoles (e.g. ``"22,21,33,44"``) stored in
    ``WaveformSet.higher_modes``. Failed points are dropped and listed in ``meta["failed"]``.
    """
    X = np.atleast_2d(X)
    gen_kwargs = dict(gen_kwargs or {})
    if modes is not None:
        gen_kwargs["modes"] = parse_modes(modes)
    mode_list = parse_modes(gen_kwargs.get("modes"))
    hm_keys = [lm for lm in mode_list if lm != (2, 2)]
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
    hm_lists: dict[tuple[int, int], list[np.ndarray]] = {lm: [] for lm in hm_keys}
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
        for lm in hm_keys:
            hm_lists[lm].append(wf.higher_modes[lm])
    if not keep:
        raise RuntimeError("no usable waveforms" + (f"; first error: {failed[0]['error']}" if failed else ""))
    if verbose and failed:
        print(f"  {len(failed)} of {len(jobs)} points failed (see meta['failed'])")

    serializable_gen_kwargs = {
        k: ([[int(l), int(m)] for l, m in v] if k == "modes" else v)
        for k, v in gen_kwargs.items()
    }
    meta = {
        "backend": backend,
        "gen_kwargs": serializable_gen_kwargs,
        "modes": [[int(l), int(m)] for l, m in mode_list],
        "failed": failed,
        "gen_seconds_mean": float(np.nanmean(times)),
        "gen_seconds_median": float(np.nanmedian(times)),
    }
    higher_modes = {lm: np.array(arrs, dtype=np.complex128) for lm, arrs in hm_lists.items()} if hm_keys else None
    if reference is None:
        return WaveformSet(space, X[keep], np.asarray(t_grid, float), np.array(amps),
                           np.array(phases), meta, higher_modes=higher_modes)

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
                       np.array(circ_amps), np.array(circ_phases), higher_modes=higher_modes)
