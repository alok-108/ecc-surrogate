"""v3.0: NR fidelity of the SEOBNRv5EHM-trained surrogate vs the v2 TEOB-trained one on public SXS runs.

Same protocol and metrics as Pillar 2 (``compare_competitors_sxs.py``, "Protocol 2a"): at the
NR values of ``(q, chi1, chi2)``, fit ``(e_ref, l_ref)`` of each surrogate to the SXS (2,2) mode
(24 x 24 grid + Nelder-Mead on the white mismatch), then report (2,2) white / aLIGO-60 Msun
mismatches and the 4-mode 60-degree polarisation mismatch on the common window. Only surrogate
calls are made, so the cost is dominated by downloading the SXS data.

Usage::

    python benchmarks/compare_sxs_v3.py --model v2=models/surrogate_v2_teob_dali_5d_4mode.npz \
        --model v3_seobnr=results/v3/seobnr_e020/surrogate_v3_seobnr_5d_4mode.npz --out results/v3/sxs
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from eccsur import Surrogate, mismatch_white

_P2 = Path(__file__).with_name("compare_competitors_sxs.py")
_spec = importlib.util.spec_from_file_location("p2", _P2)
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)


def fit_surrogate(nr: dict, sur: Surrogate) -> dict:
    q = float(np.clip(nr["q"], *sur.space.bounds["q"]))
    base = {"q": q}
    for c in ("chi1", "chi2"):
        if c in sur.space.names:
            base[c] = float(np.clip(nr[c], *sur.space.bounds[c]))
    t_lo = max(float(sur.t[0]), float(nr["t_start"]) + 10.0)
    t_hi = min(float(sur.t[-1]), float(nr["t_end"]) - 5.0, 50.0)
    if t_hi - t_lo < 800.0:
        raise RuntimeError(f"common window too short ({t_lo:.0f}..{t_hi:.0f} M)")
    sl = (sur.t >= np.ceil(t_lo) - 1e-9) & (sur.t <= np.floor(t_hi) + 1e-9)
    t_common = sur.t[sl]
    dt = float(t_common[1] - t_common[0])
    nr_modes = p2._resample_modes_dict(nr["t"], nr["modes"], t_common)
    h_nr = nr_modes[(2, 2)]
    e_hi = sur.space.bounds["ecc"][1]
    best = (1.0, 0.05, 0.0)
    l_grid = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    for e_try in np.linspace(0.005, min(0.195, e_hi), 24):
        a, p = sur.evaluate([{**base, "ecc": float(e_try), "anomaly": float(l)} for l in l_grid])
        for j, l in enumerate(l_grid):
            mm = mismatch_white(h_nr, a[j, sl] * np.exp(-1j * p[j, sl]))
            if mm < best[0]:
                best = (mm, float(e_try), float(l))

    def obj(x):
        w = sur(**base, ecc=float(np.clip(x[0], 0.0, e_hi)), anomaly=float(np.mod(x[1], 2 * np.pi)))
        return mismatch_white(h_nr, w.h22[sl])

    res = minimize(obj, [best[1], best[2]], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 120})
    e_opt, l_opt = float(np.clip(res.x[0], 0.0, e_hi)), float(np.mod(res.x[1], 2 * np.pi))
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        w = sur(**base, ecc=e_opt, anomaly=l_opt)
        ts.append(1e3 * (time.perf_counter() - t0))
    modes = {lm: h[sl] for lm, h in w.all_modes().items()}
    return {"e_ref_opt": e_opt, "l_ref_opt": l_opt, "runtime_ms": float(np.median(ts)),
            **p2._mismatch_pack(nr_modes, modes, dt)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sxs", type=int, default=18)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    surs = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        surs[name] = Surrogate.load(path)
        print(f"loaded {name}: backend={surs[name].meta.get('train_meta', {}).get('backend')} "
              f"N={surs[name].meta.get('n_train')}", flush=True)
    ids = p2._discover_sxs_cases(args.max_sxs)
    rows = []
    for sid in ids:
        try:
            nr = p2._load_sxs_modes(sid)
        except Exception as exc:
            print(f"{sid}: load failed ({exc})", flush=True)
            continue
        row = {"sxs_id": sid, "q": nr["q"], "chi1": nr["chi1"], "chi2": nr["chi2"]}
        for name, sur in surs.items():
            try:
                row[name] = fit_surrogate(nr, sur)
            except Exception as exc:
                row[name] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"{sid} q={nr['q']:.2f} chi=({nr['chi1']:+.2f},{nr['chi2']:+.2f}): " + " | ".join(
            f"{n} (2,2) {row[n].get('mm22_white', float('nan')):.2e} pol60 {row[n].get('mm_pol60_white', float('nan')):.2e}"
            for n in surs), flush=True)
        rows.append(row)

    summary = {}
    for name in surs:
        for key in ("mm22_white", "mm22_aligo60", "mm_pol60_white", "mm_pol60_aligo60", "runtime_ms"):
            v = np.array([r[name][key] for r in rows if key in r.get(name, {}) and np.isfinite(r[name][key])])
            if len(v):
                summary.setdefault(name, {})[key] = {"median": float(np.median(v)), "max": float(v.max()), "n": int(len(v))}
    report = {"models": {n: str(p) for n, p in (s.split("=", 1) for s in args.model)}, "summary": summary, "rows": rows}
    (out / "sxs_v3.json").write_text(json.dumps(report, indent=2, default=float))
    for name, s in summary.items():
        print(f"== {name}: " + ", ".join(f"{k} med={v['median']:.2e} max={v['max']:.2e} (n={v['n']})" for k, v in s.items()))


if __name__ == "__main__":
    main()
