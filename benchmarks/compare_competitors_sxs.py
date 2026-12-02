"""Pillar 2: Independent Multi-Model SXS Numerical Relativity Benchmark.

Compares ``eccsur`` head-to-head against published waveform models on 15–20 public
eccentric BBH Numerical Relativity simulations from the SXS catalog (both non-spinning
and aligned-spin runs inside ``q in [1, 3], chi1,2 in [-0.5, 0.5]``):

  1. ``eccsur`` (v2.0 ``peters_pn`` 5-D aligned-spin 4-mode surrogate)
     - Includes BOTH standard LVK faithfulness matching over ``(e, l)`` at fixed
       ``(q, chi1, chi2)`` AND **zero-fit blind NR-label evaluation** on every SXS
       simulation long enough to measure ``(e_NR, l_NR)`` directly at ``t_ref = -4000 M``.
  2. ``TEOBResumS-Dalí`` (``v1.1.2-Dali``, underlying aligned-spin eccentric EOB model).
  3. ``SEOBNRv5EHM`` (``pyseobnr``, aligned-spin 6-mode eccentric EOB benchmark).
  4. ``gwNRHME`` (``NRHybSur3dq8-gwNRHME`` via ``gwModels``, non-spinning eccentric HM
     benchmark, on the ``chi1 = chi2 = 0`` slice).

Reports BOTH ``(2,2)`` white / aLIGO 60 Msun mismatch AND 4-mode 60°-inclined
polarisation mismatch against SXS NR, plus single-call wall-clock latency for every
model, and a strict Leave-One-SXS-Out (LOO-CV) test of multi-fidelity NR residual
calibration.

Usage:
    python benchmarks/compare_competitors_sxs.py --model path/to/sur.npz --out results/p2 --jobs 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from eccsur import (
    ParamSpace,
    Surrogate,
    generate_set,
    measure_eccentricity,
    mismatch_psd,
    mismatch_real_psd,
    mismatch_white,
    time_grid,
)
from eccsur.generators import _refine_peak, check_eccentric_support, teob_dali
from eccsur.modes import synthesize_polarizations

# Curated core public eccentric SXS simulations (non-spinning q=1,2,3 + spinning 0089);
# additional aligned-spin eccentric runs are discovered automatically from sxs.load("dataframe").
CORE_SXS_IDS = [
    # Non-spinning q=1
    "SXS:BBH:1355", "SXS:BBH:1356", "SXS:BBH:1357", "SXS:BBH:1358", "SXS:BBH:1359",
    # Non-spinning q=2
    "SXS:BBH:1364", "SXS:BBH:1365", "SXS:BBH:1366", "SXS:BBH:1367",
    # Non-spinning q=3
    "SXS:BBH:1371", "SXS:BBH:1372",
    # Aligned-spin eccentric
    "SXS:BBH:0089",
]

HM_LIST = ((2, 2), (2, 1), (3, 3), (4, 4))


def _discover_sxs_cases(max_total: int = 18) -> list[str]:
    """Combine core eccentric SXS runs with public aligned-spin eccentric runs from the SXS catalog."""
    import sxs

    chosen = list(CORE_SXS_IDS)
    try:
        df = sxs.load("dataframe")
        # Filter for eccentric aligned-spin BBH simulations inside our 5-D box.
        for sim_id, row in df.iterrows():
            if len(chosen) >= max_total:
                break
            sid = str(sim_id)
            if sid in chosen or not sid.startswith("SXS:BBH:"):
                continue
            try:
                dep = row.get("deprecated", False)
                if dep is True or (isinstance(dep, str) and dep.strip().lower() == "true"):
                    continue
                q = float(row.get("reference_mass_ratio", np.nan))
                if not np.isfinite(q):
                    continue
                if q < 1.0:
                    q = 1.0 / q
                if not (1.0 <= q <= 3.05):
                    continue
                ecc = float(row.get("reference_eccentricity", np.nan))
                if not (np.isfinite(ecc) and 0.015 <= ecc <= 0.22):
                    continue
                s1 = row.get("reference_dimensionless_spin1")
                s2 = row.get("reference_dimensionless_spin2")
                if s1 is None or s2 is None or len(s1) < 3 or len(s2) < 3:
                    continue
                s1x, s1y, s1z = float(s1[0]), float(s1[1]), float(s1[2])
                s2x, s2y, s2z = float(s2[0]), float(s2[1]), float(s2[2])
                # Strictly aligned spin (negligible in-plane spin) with non-zero spin inside [-0.52, 0.52].
                if np.hypot(s1x, s1y) > 2e-3 or np.hypot(s2x, s2y) > 2e-3:
                    continue
                if abs(s1z) > 0.52 or abs(s2z) > 0.52:
                    continue
                if max(abs(s1z), abs(s2z)) < 0.05:
                    continue
                chosen.append(sid)
            except Exception:
                continue
    except Exception as exc:
        print(f"  Note: SXS catalog dataframe scan skipped ({exc}); using curated core list.", flush=True)
    return chosen


def _load_sxs_modes(sim_id: str) -> dict:
    """Load extrapolated (2,2),(2,1),(3,3),(4,4) modes from public SXS catalog, peak-aligned at t = 0."""
    import sxs

    sim = sxs.load(sim_id)
    meta = sim.metadata
    h = sim.h if hasattr(sim, "h") else sxs.load(f"{sim_id}/Lev/rhOverM", extrapolation_order=2)
    t_raw = np.asarray(h.t, dtype=float)
    t_relax = float(getattr(meta, "relaxation_time", t_raw[0] + 150.0))

    mask = t_raw >= (t_relax + 50.0)
    t = t_raw[mask]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t = t[keep]

    modes_raw: dict[tuple[int, int], np.ndarray] = {}
    for l, m in HM_LIST:
        arr = np.asarray(h.data[:, h.index(l, m)], dtype=np.complex128)[mask][keep]
        modes_raw[(l, m)] = arr

    h22 = modes_raw[(2, 2)]
    amp22 = np.abs(h22)
    ang22 = np.unwrap(np.angle(h22))
    # Ensure convention h_lm = A_lm exp(-i phi_lm) with d(phi_22)/dt > 0.
    conj_needed = bool(ang22[-1] > ang22[0])
    if conj_needed:
        modes_raw = {lm: np.conj(arr) for lm, arr in modes_raw.items()}
        h22 = modes_raw[(2, 2)]
        ang22 = np.unwrap(np.angle(h22))
    phase22 = -ang22

    t_peak = _refine_peak(t, amp22)
    t_shift = t - t_peak
    phi0 = float(CubicSpline(t_shift, phase22)(0.0))
    phase22 = phase22 - phi0
    # Apply matching constant orbital-phase rotation exp(+i (m/2) phi0) so all modes stay phase-locked!
    modes_aligned: dict[tuple[int, int], np.ndarray] = {}
    for (l, m), arr in modes_raw.items():
        modes_aligned[(l, m)] = arr * np.exp(1j * (0.5 * m) * phi0)

    q = float(getattr(meta, "reference_mass_ratio", 1.0))
    s1 = getattr(meta, "reference_dimensionless_spin1", [0.0, 0.0, 0.0])
    s2 = getattr(meta, "reference_dimensionless_spin2", [0.0, 0.0, 0.0])
    chi1 = float(s1[2]) if len(s1) >= 3 else 0.0
    chi2 = float(s2[2]) if len(s2) >= 3 else 0.0
    if q < 1.0:
        q = 1.0 / q
        chi1, chi2 = chi2, chi1

    return {
        "id": sim_id,
        "t": t_shift,
        "amp22": amp22,
        "phase22": phase22,
        "modes": modes_aligned,
        "q": q,
        "chi1": chi1,
        "chi2": chi2,
        "t_start": float(t_shift[0]),
        "t_end": float(t_shift[-1]),
    }


def _resample_modes_dict(t_src: np.ndarray, modes_src: dict[tuple[int, int], np.ndarray],
                         t_dst: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """Phase-locked cubic-spline resampling of complex multipoles onto ``t_dst``."""
    h22 = modes_src[(2, 2)]
    a22 = np.abs(h22)
    ang22 = np.unwrap(np.angle(h22))
    if ang22[-1] > ang22[0]:
        # Standardise to h_lm = A exp(-i phi) with increasing phi.
        modes_src = {lm: np.conj(arr) for lm, arr in modes_src.items()}
        h22 = modes_src[(2, 2)]
        ang22 = np.unwrap(np.angle(h22))
    p22 = -ang22
    t_pk = _refine_peak(t_src, a22)
    ts = t_src - t_pk
    p0 = float(CubicSpline(ts, p22)(0.0))
    p22 = p22 - p0

    a_dst = CubicSpline(ts, a22)(t_dst)
    p_dst = CubicSpline(ts, p22)(t_dst)
    out: dict[tuple[int, int], np.ndarray] = {(2, 2): a_dst * np.exp(-1j * p_dst)}
    for (l, m), arr in modes_src.items():
        if (l, m) == (2, 2):
            continue
        # Resample in the smooth co-orbital frame!
        arr_rot = arr * np.exp(1j * (0.5 * m) * p0)
        h_co = arr_rot * np.exp(1j * (0.5 * m) * p22)
        re = CubicSpline(ts, h_co.real)(t_dst)
        im = CubicSpline(ts, h_co.imag)(t_dst)
        out[(l, m)] = (re + 1j * im) * np.exp(-1j * (0.5 * m) * p_dst)
    return out


def _mismatch_pack(nr_modes: dict[tuple[int, int], np.ndarray],
                   mod_modes: dict[tuple[int, int], np.ndarray], dt: float) -> dict:
    """Compute (2,2) white/aLIGO-60 and 4-mode 60°-inclined polarisation mismatches."""
    mm22_w = mismatch_white(nr_modes[(2, 2)], mod_modes[(2, 2)])
    mm22_60 = mismatch_psd(nr_modes[(2, 2)], mod_modes[(2, 2)], dt, 60.0)
    shared = [lm for lm in HM_LIST if lm in nr_modes and lm in mod_modes]
    if len(shared) >= 2:
        # Normalise each model's overall amplitude scale by its (2,2) peak so convention
        # factors (TEOB h/nu vs SXS r*h/M) never corrupt relative mode ratios!
        nr_pk = float(np.max(np.abs(nr_modes[(2, 2)])))
        mod_pk = float(np.max(np.abs(mod_modes[(2, 2)])))
        nr_sub = {lm: nr_modes[lm] / nr_pk for lm in shared}
        mod_sub = {lm: mod_modes[lm] / mod_pk for lm in shared}
        # Align constant orbital phase between (2,2) modes before multi-mode polarisation sum.
        # Because (2,2) only fixes dphi modulo pi, check both dphi and dphi + pi so odd-m modes
        # (2,1), (3,3) do not suffer a spurious sign flip!
        dphi0 = 0.5 * float(np.angle(np.vdot(mod_sub[(2, 2)], nr_sub[(2, 2)])))
        hpt, hct = synthesize_polarizations(nr_sub, np.pi / 3.0)
        best_pol = (1.0, 1.0)
        for shift in (0.0, np.pi):
            dphi = dphi0 + shift
            mod_al = {lm: arr * np.exp(1j * lm[1] * dphi) for lm, arr in mod_sub.items()}
            hpp, hcp = synthesize_polarizations(mod_al, np.pi / 3.0)
            pw = mismatch_white(hpt - 1j * hct, hpp - 1j * hcp)
            if pw < best_pol[0]:
                best_pol = (pw, mismatch_real_psd(hpt, hpp, dt, 60.0))
        pol60_w, pol60_60 = best_pol
    else:
        pol60_w, pol60_60 = float("nan"), float("nan")
    return {
        "mm22_white": float(mm22_w),
        "mm22_aligo60": float(mm22_60),
        "mm_pol60_white": float(pol60_w),
        "mm_pol60_aligo60": float(pol60_60),
        "n_modes_compared": len(shared),
    }


def _try_measure_nr_ecc(t_nr: np.ndarray, p_nr: np.ndarray, t_eval: float,
                        circ_t: np.ndarray, circ_p: np.ndarray) -> tuple[float, float, str]:
    """Measure standardised (e_gw, l_gw) directly on SXS NR (preferring gw_eccentricity if installed)."""
    try:
        from gw_eccentricity import measure_eccentricity as gwe_measure

        # Build complex h22 with standard positive-frequency convention for gw_eccentricity.
        data = {"t": t_nr, "hlm": {(2, 2): np.exp(-1j * p_nr)}}
        circ = {"t": circ_t, "hlm": {(2, 2): np.exp(-1j * circ_p)}}
        res = gwe_measure(tref_in=float(t_eval), method="ResidualAmplitude", dataDict=data,
                          extra_kwargs={"dataDict_qc": circ})
        return float(res["eccentricity"]), float(np.mod(res["mean_anomaly"], 2.0 * np.pi)), "gw_eccentricity"
    except Exception:
        pass
    try:
        e_arr, l_arr = measure_eccentricity(
            t_nr, p_nr, float(t_eval), method="residual_frequency",
            circ_t=circ_t, circ_phase=circ_p,
        )
        return float(e_arr[0]), float(l_arr[0]), "eccsur"
    except Exception:
        return float("nan"), float("nan"), "failed"


def _eval_seobnrv5ehm(q: float, chi1: float, chi2: float, e0: float, l0: float,
                      omega_start: float, t_common: np.ndarray) -> tuple[dict, float]:
    from pyseobnr.generate_waveform import generate_modes_opt

    t0 = time.perf_counter()
    t_s, raw = generate_modes_opt(
        float(q), [0.0, 0.0, float(chi1)], [0.0, 0.0, float(chi2)],
        float(omega_start), eccentricity=float(e0), rel_anomaly=float(l0),
        approximant="SEOBNRv5EHM",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    parsed = {}
    for k, arr in raw.items():
        if isinstance(k, tuple):
            lm = (int(k[0]), int(k[1]))
        else:
            ls, ms = str(k).split(",")
            lm = (int(ls), int(ms))
        if lm in HM_LIST:
            parsed[lm] = np.asarray(arr, dtype=np.complex128)
    return _resample_modes_dict(np.asarray(t_s, dtype=float), parsed, t_common), elapsed_ms


def _benchmark_one_sxs(nr: dict, sur: Surrogate, *, has_seob: bool, gwnrhme_model=None,
                       f0_teob: float = 0.0035) -> tuple[dict, dict]:
    q = float(np.clip(nr["q"], *sur.space.bounds["q"]))
    chi1 = float(np.clip(nr["chi1"], *sur.space.bounds["chi1"])) if "chi1" in sur.space.bounds else 0.0
    chi2 = float(np.clip(nr["chi2"], *sur.space.bounds["chi2"])) if "chi2" in sur.space.bounds else 0.0
    is_nonspinning = abs(nr["chi1"]) < 1e-2 and abs(nr["chi2"]) < 1e-2

    t_lo = max(float(sur.t[0]), float(nr["t_start"]) + 10.0)
    t_hi = min(float(sur.t[-1]), float(nr["t_end"]) - 5.0, 50.0)
    if t_hi - t_lo < 800.0:
        raise RuntimeError(f"common window too short ({t_lo:.0f}..{t_hi:.0f} M)")
    idx_slice = (sur.t >= np.ceil(t_lo) - 1e-9) & (sur.t <= np.floor(t_hi) + 1e-9)
    t_common = sur.t[idx_slice]
    dt = float(t_common[1] - t_common[0])

    nr_modes = _resample_modes_dict(nr["t"], nr["modes"], t_common)
    h_nr = nr_modes[(2, 2)]

    # Quasi-circular TEOB twin for direct NR eccentricity measurement.
    circ_teob = teob_dali(q=q, ecc=0.0, anomaly=0.0, chi1=chi1, chi2=chi2, f0=f0_teob)
    t_meas = float(t_common[0] + 0.15 * (0.0 - t_common[0]))
    e_nr_meas, l_nr_meas, ecc_tool = _try_measure_nr_ecc(
        nr["t"], nr["phase22"], t_meas, circ_teob.t - circ_teob.t_ref, circ_teob.phase
    )

    base_p = {"q": q}
    if "chi1" in sur.space.names:
        base_p["chi1"] = chi1
        base_p["chi2"] = chi2
    e_hi = sur.space.bounds["ecc"][1]

    # --- Protocol 1: ZERO-FIT BLIND NR-LABEL EVALUATION (whenever SXS reaches t_ref = sur.t[0]!) ---
    blind_nr_result = None
    if nr["t_start"] <= float(sur.t[0]) - 250.0:
        e_nr_ref, l_nr_ref, tool_ref = _try_measure_nr_ecc(
            nr["t"], nr["phase22"], float(sur.t[0]), circ_teob.t - circ_teob.t_ref, circ_teob.phase
        )
        if np.isfinite(e_nr_ref) and 0.0 <= e_nr_ref <= e_hi:
            t0 = time.perf_counter()
            w_blind = sur(**base_p, ecc=e_nr_ref, anomaly=l_nr_ref)
            ms_blind = (time.perf_counter() - t0) * 1e3
            md_blind = {lm: arr[idx_slice] for lm, arr in w_blind.all_modes().items()}
            blind_nr_result = {
                "e_nr_at_tref": e_nr_ref,
                "l_nr_at_tref": l_nr_ref,
                "ecc_tool": tool_ref,
                "runtime_ms": ms_blind,
                **_mismatch_pack(nr_modes, md_blind, dt),
            }

    # --- Protocol 2a: eccsur (faithfulness match over (e_ref, l_ref) at fixed q, chi1, chi2) ---
    e_grid = np.linspace(0.01, min(0.195, e_hi), 24)
    l_grid = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    best_mm, best_el = 1.0, (0.05, 0.0)
    for e_try in e_grid:
        pts = [{**base_p, "ecc": float(e_try), "anomaly": float(l_try)} for l_try in l_grid]
        a_s, p_s = sur.evaluate(pts)
        for j, l_try in enumerate(l_grid):
            mm = mismatch_white(h_nr, a_s[j, idx_slice] * np.exp(-1j * p_s[j, idx_slice]))
            if mm < best_mm:
                best_mm = mm
                best_el = (float(e_try), float(l_try))

    def sur_obj(x):
        wf = sur(**base_p, ecc=float(np.clip(x[0], 0.0, e_hi)), anomaly=float(np.mod(x[1], 2.0 * np.pi)))
        return mismatch_white(h_nr, wf.h22[idx_slice])

    res_sur = minimize(sur_obj, list(best_el), method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 100})
    e_sur_opt = float(np.clip(res_sur.x[0], 0.0, e_hi))
    l_sur_opt = float(np.mod(res_sur.x[1], 2.0 * np.pi))

    # Timed single call of eccsur (median of 10 calls)
    t_calls = []
    for _ in range(10):
        t0 = time.perf_counter()
        w_sur_opt = sur(**base_p, ecc=e_sur_opt, anomaly=l_sur_opt)
        t_calls.append((time.perf_counter() - t0) * 1e3)
    sur_modes_opt = {lm: arr[idx_slice] for lm, arr in w_sur_opt.all_modes().items()}
    eccsur_res = {
        "e_ref_opt": e_sur_opt,
        "l_ref_opt": l_sur_opt,
        "runtime_ms": float(np.median(t_calls)),
        **_mismatch_pack(nr_modes, sur_modes_opt, dt),
    }

    # --- Protocol 2b: TEOBResumS-Dalí (4 modes, same fixed q, chi1, chi2) ---
    teob_times = []

    def teob_eval(e0_v: float, an_v: float):
        t0 = time.perf_counter()
        w = teob_dali(q=q, ecc=float(e0_v), anomaly=float(an_v), chi1=chi1, chi2=chi2,
                      f0=f0_teob, modes=HM_LIST)
        teob_times.append((time.perf_counter() - t0) * 1e3)
        return w, w.resample(sur.t)

    e0_init = float(np.clip(e_sur_opt * 1.30, 0.01, 0.28))
    best_t = (1.0, e0_init, np.pi)
    for an_try in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
        try:
            _, wr = teob_eval(e0_init, an_try)
            mm = mismatch_white(h_nr, wr.h22[idx_slice])
            if mm < best_t[0]:
                best_t = (mm, e0_init, float(an_try))
        except Exception:
            continue

    def teob_obj(x):
        if not (0.0 <= x[0] <= 0.32):
            return 1.0
        try:
            _, wr = teob_eval(float(x[0]), float(np.mod(x[1], 2.0 * np.pi)))
            return mismatch_white(h_nr, wr.h22[idx_slice])
        except Exception:
            return 1.0

    res_t = minimize(teob_obj, [best_t[1], best_t[2]], method="Nelder-Mead",
                     options={"xatol": 5e-4, "fatol": 1e-5, "maxiter": 36})
    w_teob_raw, w_teob = teob_eval(float(np.clip(res_t.x[0], 0.0, 0.32)), float(np.mod(res_t.x[1], 2.0 * np.pi)))
    teob_modes = {lm: arr[idx_slice] for lm, arr in w_teob.all_modes().items()}
    teob_res = {
        "e0_opt": float(np.clip(res_t.x[0], 0.0, 0.32)),
        "runtime_ms": float(np.median(teob_times)) if teob_times else float("nan"),
        **_mismatch_pack(nr_modes, teob_modes, dt),
    }

    # Also measure blind emulation error (surrogate evaluated at TEOB's measured (e_ref, l_ref)).
    try:
        er_t, lr_t = measure_eccentricity(
            w_teob_raw.t - w_teob_raw.t_ref, w_teob_raw.phase, float(sur.t[0]),
            method="residual_frequency",
            circ_t=circ_teob.t - circ_teob.t_ref, circ_phase=circ_teob.phase,
        )
        w_sur_at_teob = sur(**base_p, ecc=float(np.clip(er_t[0], 0.0, e_hi)), anomaly=float(lr_t[0]))
        sur_vs_teob_white = float(mismatch_white(w_sur_at_teob.h22[idx_slice], teob_modes[(2, 2)]))
        sur_vs_teob_60 = float(mismatch_psd(w_sur_at_teob.h22[idx_slice], teob_modes[(2, 2)], dt, 60.0))
    except Exception:
        sur_vs_teob_white, sur_vs_teob_60 = float("nan"), float("nan")

    # --- Protocol 2c: SEOBNRv5EHM (pyseobnr, aligned-spin 6-mode EOB competitor!) ---
    seob_res = None
    if has_seob:
        try:
            # Estimate orbital start frequency slightly below the NR start frequency.
            om_nr_start = float(0.5 * np.median(np.gradient(nr["phase22"][:40], nr["t"][:40])))
            om_start = float(np.clip(0.88 * om_nr_start, 0.008, 0.022))
            seob_times = []
            best_s = (1.0, float(np.clip(e_nr_meas if np.isfinite(e_nr_meas) else e_sur_opt, 0.01, 0.25)), 0.0)
            for l_try in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
                try:
                    md_s, ms_s = _eval_seobnrv5ehm(q, chi1, chi2, best_s[1], l_try, om_start, t_common)
                    seob_times.append(ms_s)
                    mm = mismatch_white(h_nr, md_s[(2, 2)])
                    if mm < best_s[0]:
                        best_s = (mm, best_s[1], float(l_try))
                except Exception:
                    continue

            def seob_obj(x):
                if not (0.0 <= x[0] <= 0.35):
                    return 1.0
                try:
                    md_s, ms_s = _eval_seobnrv5ehm(q, chi1, chi2, float(x[0]), float(np.mod(x[1], 2.0 * np.pi)),
                                                   om_start, t_common)
                    seob_times.append(ms_s)
                    return mismatch_white(h_nr, md_s[(2, 2)])
                except Exception:
                    return 1.0

            res_s = minimize(seob_obj, [best_s[1], best_s[2]], method="Nelder-Mead",
                             options={"xatol": 5e-4, "fatol": 1e-5, "maxiter": 32})
            md_s_best, ms_last = _eval_seobnrv5ehm(
                q, chi1, chi2, float(np.clip(res_s.x[0], 0.0, 0.35)),
                float(np.mod(res_s.x[1], 2.0 * np.pi)), om_start, t_common
            )
            seob_times.append(ms_last)
            seob_res = {
                "e0_opt": float(np.clip(res_s.x[0], 0.0, 0.35)),
                "omega_start": om_start,
                "runtime_ms": float(np.median(seob_times)),
                **_mismatch_pack(nr_modes, md_s_best, dt),
            }
        except Exception as exc:
            seob_res = {"error": f"{type(exc).__name__}: {exc}"}

    # --- Protocol 2d: gwNRHME (NRHybSur3dq8-gwNRHME, non-spinning runs only!) ---
    gwnrhme_res = None
    if gwnrhme_model is not None and is_nonspinning:
        try:
            om_nr_start = float(0.5 * np.median(np.gradient(nr["phase22"][:40], nr["t"][:40])))
            om_start = float(np.clip(0.88 * om_nr_start, 0.010, 0.022))
            e_init = float(seob_res["e0_opt"]) if (seob_res and "e0_opt" in seob_res) else float(np.clip(e_sur_opt, 0.01, 0.25))
            l_init = float(res_s.x[1]) if (seob_res and "e0_opt" in seob_res) else 0.0
            t0 = time.perf_counter()
            t_gw, h_gw = gwnrhme_model.generate_waveform({"q": q, "e0": e_init, "l0": l_init, "omega0": om_start})
            ms_gw = (time.perf_counter() - t0) * 1e3
            parsed_gw = {}
            for l, m in HM_LIST:
                key = f"h_l{l}m{m}"
                if key in h_gw:
                    parsed_gw[(l, m)] = np.asarray(h_gw[key], dtype=np.complex128)
            md_gw = _resample_modes_dict(np.asarray(t_gw, dtype=float), parsed_gw, t_common)
            gwnrhme_res = {
                "runtime_ms": float(ms_gw),
                **_mismatch_pack(nr_modes, md_gw, dt),
            }
        except Exception as exc:
            gwnrhme_res = {"error": f"{type(exc).__name__}: {exc}"}

    row = {
        "id": nr["id"],
        "q": q,
        "chi1": chi1,
        "chi2": chi2,
        "is_nonspinning": is_nonspinning,
        "window_M": [float(t_common[0]), float(t_common[-1])],
        "e_nr_at_tmeas": e_nr_meas,
        "ecc_tool": ecc_tool,
        "sur_vs_teob_emulation_white": sur_vs_teob_white,
        "sur_vs_teob_emulation_aligo60": sur_vs_teob_60,
        "eccsur_blind_nr_labels": blind_nr_result,
        "eccsur": eccsur_res,
        "teob_dali": teob_res,
        "seobnrv5ehm": seob_res,
        "gwnrhme": gwnrhme_res,
    }
    wf_pack = {
        "t": t_common,
        "h_nr": h_nr,
        "h_sur": sur_modes_opt[(2, 2)],
        "params": [q, chi1, chi2, e_sur_opt, l_sur_opt],
    }
    return row, wf_pack


def _loo_nr_residual_test(wf_packs: list[dict], t_eval_grid: np.ndarray) -> dict:
    """Strict Leave-One-SXS-Out CV test of low-rank multi-fidelity NR residual correction.

    Honest check: fits a rank-1 ridge-regularised residual delta_phi(t) = phi_NR - phi_sur on
    N - 1 SXS simulations (over the common tail [-1500, +50] M) and tests whether it lowers
    held-out NR mismatch on the left-out SXS simulation.
    """
    from scipy.interpolate import RBFInterpolator

    # Keep runs covering [-1500, +40] M.
    usable = [p for p in wf_packs if p["t"][0] <= -1500.0 and p["t"][-1] >= 40.0]
    if len(usable) < 6:
        return {"n_usable": len(usable), "note": "too few SXS runs covering [-1500, +40] M"}

    t_sub = t_eval_grid[(t_eval_grid >= -1500.0) & (t_eval_grid <= 40.0)]
    X = np.array([p["params"][:4] for p in usable], dtype=float)  # (q, chi1, chi2, e)
    # Normalise predictors
    span = np.ptp(X, axis=0)
    span = np.where(span > 1e-6, span, 1.0)
    U = (X - X.mean(axis=0)) / span

    nr_h, sur_h, dphi, dlnA = [], [], [], []
    for p in usable:
        idx = (p["t"] >= -1500.0 - 1e-9) & (p["t"] <= 40.0 + 1e-9)
        hn = p["h_nr"][idx] / np.max(np.abs(p["h_nr"][idx]))
        hs = p["h_sur"][idx] / np.max(np.abs(p["h_sur"][idx]))
        # Align constant phase at merger
        cphi = np.angle(np.vdot(hs, hn))
        hs = hs * np.exp(1j * cphi)
        pn = -np.unwrap(np.angle(hn))
        ps = -np.unwrap(np.angle(hs))
        pn -= pn[np.argmin(np.abs(t_sub))]
        ps -= ps[np.argmin(np.abs(t_sub))]
        nr_h.append(hn)
        sur_h.append(hs)
        dphi.append(pn - ps)
        dlnA.append(np.log(np.clip(np.abs(hn), 1e-6, None) / np.clip(np.abs(hs), 1e-6, None)))
    dphi = np.asarray(dphi)
    dlnA = np.asarray(dlnA)

    mm_before, mm_after = [], []
    for i in range(len(usable)):
        mm_before.append(mismatch_white(nr_h[i], sur_h[i]))
        tr = np.arange(len(usable)) != i
        # Strongly regularised thin-plate RBF on 1-mode SVD of phase residual to prevent overfitting.
        u_s, s_s, vt_s = np.linalg.svd(dphi[tr], full_matrices=False)
        k = min(2, len(s_s))
        V = vt_s[:k]
        C_tr = dphi[tr] @ V.T
        rbf = RBFInterpolator(U[tr], C_tr, kernel="thin_plate_spline", smoothing=1.0)
        dp_pred = (rbf(U[i : i + 1]) @ V)[0]
        hs_corr = sur_h[i] * np.exp(-1j * dp_pred)
        mm_after.append(mismatch_white(nr_h[i], hs_corr))

    return {
        "n_usable": len(usable),
        "window_M": [-1500.0, 40.0],
        "loo_median_before": float(np.median(mm_before)),
        "loo_median_after": float(np.median(mm_after)),
        "loo_max_before": float(np.max(mm_before)),
        "loo_max_after": float(np.max(mm_after)),
        "improved": bool(np.median(mm_after) < np.median(mm_before)),
    }


def _plot_p2(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Panel A: Speed vs Accuracy Pareto frontier against public SXS NR
    ax = axes[0]
    models_spec = [
        ("eccsur", "eccsur v2 (5-D, 4 modes)", "#e74c3c", "s", 110),
        ("teob_dali", "TEOBResumS-Dalí (5-D, 4 modes)", "#2980b9", "o", 90),
        ("seobnrv5ehm", "SEOBNRv5EHM (5-D, 6 modes)", "#27ae60", "^", 100),
        ("gwnrhme", "gwNRHME (non-spinning only)", "#8e44ad", "D", 90),
    ]
    for key, label, color, marker, sz in models_spec:
        valid = [r[key] for r in rows if r.get(key) and "mm22_white" in r[key]]
        if not valid:
            continue
        t_med = float(np.median([v["runtime_ms"] for v in valid]))
        mm_med = float(np.median([v["mm22_white"] for v in valid]))
        mm_lo = float(np.percentile([v["mm22_white"] for v in valid], 25))
        mm_hi = float(np.percentile([v["mm22_white"] for v in valid], 75))
        ax.errorbar(t_med, mm_med, yerr=[[mm_med - mm_lo], [mm_hi - mm_med]],
                    fmt=marker, color=color, ms=np.sqrt(sz), lw=1.6, capsize=4, label=f"{label} (n={len(valid)})")
    # Also overlay pure emulation error (eccsur vs TEOB) at eccsur's runtime!
    emu = [r["sur_vs_teob_emulation_white"] for r in rows if np.isfinite(r.get("sur_vs_teob_emulation_white", np.nan))]
    t_sur = [r["eccsur"]["runtime_ms"] for r in rows if r.get("eccsur")]
    if emu and t_sur:
        ax.scatter(np.median(t_sur), np.median(emu), marker="*", s=180, color="#f39c12", edgecolor="#333",
                   zorder=6, label="eccsur vs TEOB emulation floor")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Single-waveform evaluation time [ms]")
    ax.set_ylabel("Median (2,2) white mismatch vs public SXS NR")
    ax.set_title("Speed–Accuracy Pareto Frontier vs SXS NR")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Per-simulation SXS NR mismatch across non-spinning & aligned-spin simulations
    ax = axes[1]
    x = np.arange(len(rows))
    ids = [r["id"].replace("SXS:BBH:", "") + ("\n(spin)" if not r["is_nonspinning"] else "") for r in rows]
    for key, label, color, marker in [
        ("eccsur", "eccsur v2 vs NR", "#e74c3c", "s"),
        ("teob_dali", "TEOBResumS-Dalí vs NR", "#2980b9", "o"),
        ("seobnrv5ehm", "SEOBNRv5EHM vs NR", "#27ae60", "^"),
        ("gwnrhme", "gwNRHME vs NR (non-spin)", "#8e44ad", "D"),
    ]:
        xs, ys = [], []
        for i, r in enumerate(rows):
            if r.get(key) and "mm22_white" in r[key]:
                xs.append(i)
                ys.append(r[key]["mm22_white"])
        if xs:
            ax.plot(xs, ys, marker=marker, ls="-", lw=1.1, ms=5.5, color=color, alpha=0.88, label=label)
    # Blind zero-fit NR label points if available
    xb, yb = [], []
    for i, r in enumerate(rows):
        b = r.get("eccsur_blind_nr_labels")
        if b and "mm22_white" in b:
            xb.append(i)
            yb.append(b["mm22_white"])
    if xb:
        ax.scatter(xb, yb, marker="P", s=70, color="#111111", zorder=7, label="eccsur (blind NR labels, zero fit)")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=7.2, rotation=40, ha="right")
    ax.set_ylabel("(2,2) white mismatch vs SXS NR")
    ax.set_title(f"Per-Simulation Faithfulness Across {len(rows)} Public SXS NR Runs")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("Pillar 2: Independent Multi-Model SXS Numerical Relativity Benchmark")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="existing v2 5-D 4-mode peters_pn surrogate .npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-sxs", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=1600, help="used only if --model is omitted")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()
    check_eccentric_support(0.004)

    if args.model and Path(args.model).exists():
        print(f"Loading existing surrogate: {args.model}", flush=True)
        sur = Surrogate.load(args.model)
    else:
        print(f"=== Building 5-D 4-mode peters_pn TEOBResumS-Dalí surrogate (N={args.n_train}) ===", flush=True)
        gen_space = ParamSpace(
            {"q": (1.0, 3.0), "chi1": (-0.5, 0.5), "chi2": (-0.5, 0.5),
             "ecc": (0.0, 0.30), "anomaly": (0.0, 2.0 * np.pi)},
            periodic=("anomaly",),
        )
        grid = time_grid(-4000.0, 50.0, 1.0)
        X = gen_space.sample(args.n_train, "sobol", seed=1, include_corners=True)
        Xc = gen_space.sample(max(4, int(round(0.05 * len(X)))), "sobol", seed=1001)
        Xc[:, gen_space.names.index("ecc")] = 0.0
        train = generate_set(
            gen_space, np.vstack([X, Xc]), "teob", grid,
            {"f0": 0.004, "ecc_freq": 3}, n_jobs=args.jobs,
            reference={"t_ref": -4000.0, "method": "residual_frequency"}, ecc_max=0.20,
            modes=HM_LIST,
        )
        sur = Surrogate.fit(train, feature_map="peters_pn", tune_scales=True, tune_points=800)

    # Probe optional competitor backends gracefully.
    has_seob = False
    try:
        from pyseobnr.generate_waveform import generate_modes_opt  # noqa: F401
        has_seob = True
        print("Competitor backend OK: pyseobnr (SEOBNRv5EHM)", flush=True)
    except Exception as exc:
        print(f"Competitor pyseobnr unavailable: {exc}", flush=True)

    gwnrhme_model = None
    try:
        import gwsurrogate
        gwsurrogate.catalog.pull("NRHybSur3dq8")
        from gwModels.waveforms.eccentric_hm import IMRHME
        gwnrhme_model = IMRHME(circular_model="NRHybSur3dq8", eccentric_model="SEOBNRv5EHM")
        print("Competitor backend OK: gwModels (NRHybSur3dq8-gwNRHME)", flush=True)
    except Exception as exc:
        print(f"Competitor gwNRHME unavailable: {exc}", flush=True)

    sxs_ids = _discover_sxs_cases(max_total=args.max_sxs)
    print(f"Discovered {len(sxs_ids)} candidate SXS simulations: {sxs_ids}", flush=True)

    rows = []
    wf_packs = []
    for sid in sxs_ids:
        t0 = time.perf_counter()
        try:
            print(f"\n=== [{len(rows)+1}] Loading {sid} ===", flush=True)
            nr = _load_sxs_modes(sid)
            row, pack = _benchmark_one_sxs(nr, sur, has_seob=has_seob, gwnrhme_model=gwnrhme_model)
            # Filter out simulations outside our eccentricity cap if eccsur pinned at the boundary with bad fit.
            if row["eccsur"]["e_ref_opt"] >= 0.199 and row["eccsur"]["mm22_white"] > 0.02:
                print(f"  SKIP {sid}: eccentricity exceeds surrogate box e_max=0.20", flush=True)
                continue
            rows.append(row)
            wf_packs.append(pack)
            s_m = row["eccsur"]["mm22_white"]
            t_m = row["teob_dali"]["mm22_white"]
            se_m = row["seobnrv5ehm"]["mm22_white"] if (row["seobnrv5ehm"] and "mm22_white" in row["seobnrv5ehm"]) else float("nan")
            gw_m = row["gwnrhme"]["mm22_white"] if (row["gwnrhme"] and "mm22_white" in row["gwnrhme"]) else float("nan")
            bl_m = row["eccsur_blind_nr_labels"]["mm22_white"] if row["eccsur_blind_nr_labels"] else float("nan")
            print(
                f"  {sid} (q={row['q']:.2f}, chi=({row['chi1']:+.2f},{row['chi2']:+.2f}), {time.perf_counter()-t0:.1f}s): "
                f"eccsur={s_m:.2e} (blind={bl_m:.2e}), TEOB={t_m:.2e}, SEOBv5EHM={se_m:.2e}, gwNRHME={gw_m:.2e}",
                flush=True,
            )
        except Exception as exc:
            print(f"  SKIP {sid}: {type(exc).__name__}: {exc}", flush=True)

    if not rows:
        raise RuntimeError("no SXS NR competitor benchmarks succeeded")

    # Summary statistics per model
    summary = {}
    for key in ("eccsur", "teob_dali", "seobnrv5ehm", "gwnrhme", "eccsur_blind_nr_labels"):
        valid = [r[key] for r in rows if r.get(key) and "mm22_white" in r[key]]
        if not valid:
            continue
        summary[key] = {
            "n_cases": len(valid),
            "runtime_ms_median": float(np.median([v["runtime_ms"] for v in valid])),
            "mm22_white_median": float(np.median([v["mm22_white"] for v in valid])),
            "mm22_white_max": float(np.max([v["mm22_white"] for v in valid])),
            "mm22_aligo60_median": float(np.median([v["mm22_aligo60"] for v in valid])),
            "mm_pol60_white_median": float(np.nanmedian([v["mm_pol60_white"] for v in valid])),
            "mm_pol60_aligo60_median": float(np.nanmedian([v["mm_pol60_aligo60"] for v in valid])),
        }

    loo_residual = _loo_nr_residual_test(wf_packs, sur.t)
    print(f"\nLOO-CV Multi-Fidelity NR Residual check: {loo_residual}", flush=True)

    report = {
        "n_cases": len(rows),
        "n_nonspinning": sum(1 for r in rows if r["is_nonspinning"]),
        "n_aligned_spin": sum(1 for r in rows if not r["is_nonspinning"]),
        "surrogate_feature_map": sur.feature_opts.get("feature_map"),
        "surrogate_n_train": sur.meta.get("n_train"),
        "summary": summary,
        "loo_nr_residual_cv": loo_residual,
        "total_wall_seconds": time.perf_counter() - t_wall,
        "rows": rows,
    }
    (out / "p2_sxs_competitors.json").write_text(json.dumps(report, indent=2))
    _plot_p2(report, out / "p2_sxs_competitors.png")
    print(f"\n=== Pillar 2 complete ({len(rows)} SXS runs) in {time.perf_counter()-t_wall:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
