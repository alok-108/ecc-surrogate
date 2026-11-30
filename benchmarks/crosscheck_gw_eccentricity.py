"""Compare eccsur.eccentricity with the reference gw_eccentricity package on TEOBResumS-Dali waveforms.

Needs EOBRun_module (Dali build) and `pip install gw_eccentricity` (pulls lalsuite), so run on Linux.
Usage: python benchmarks/crosscheck_gw_eccentricity.py <out.json>
Exit code 1 if any case differs by more than 1% in e or 0.05 rad in mean anomaly.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from gw_eccentricity import measure_eccentricity
from scipy.interpolate import CubicSpline

from eccsur.eccentricity import measure
from eccsur.generators import teob_dali

T_REF = -4000.0
CASES = [  # q, e0 at f0, anomaly0, chi1, chi2
    (1.0, 0.05, 1.0, 0.0, 0.0),
    (1.0, 0.20, 4.0, 0.0, 0.0),
    (2.0, 0.10, 2.0, 0.0, 0.0),
    (3.0, 0.30, 5.5, 0.0, 0.0),
    (1.5, 0.01, 0.5, 0.0, 0.0),
    (2.5, 0.15, 3.0, 0.0, 0.0),
    (2.0, 0.10, 2.0, 0.5, -0.3),
    (1.2, 0.25, 1.5, -0.4, 0.4),
]


def uniform(w, dt=0.1):
    t = w.t - w.t_ref
    tu = np.arange(t[0], t[-1], dt)
    return tu, CubicSpline(t, w.amp)(tu), CubicSpline(t, w.phase)(tu)


def main(out_path: str) -> int:
    rows, bad = [], 0
    for q, e0, l0, c1, c2 in CASES:
        w = teob_dali(q=q, ecc=e0, anomaly=l0, chi1=c1, chi2=c2)
        c = teob_dali(q=q, ecc=0.0, chi1=c1, chi2=c2)
        t, a, p = uniform(w)
        tc, ac, pc = uniform(c)
        e_ours, l_ours = measure(t, p, T_REF, "residual_frequency", tc, pc)
        res = measure_eccentricity(
            tref_in=T_REF, method="ResidualFrequency",
            dataDict={"t": t, "amplm": {(2, 2): a}, "phaselm": {(2, 2): p},
                      "t_zeroecc": tc, "amplm_zeroecc": {(2, 2): ac}, "phaselm_zeroecc": {(2, 2): pc}},
        )
        e_ref = float(np.atleast_1d(res["eccentricity"])[0])
        l_ref = float(np.atleast_1d(res["mean_anomaly"])[0])
        de = abs(e_ours[0] - e_ref) / max(e_ref, 1e-12)
        dl = abs(np.angle(np.exp(1j * (l_ours[0] - l_ref))))
        ok = bool(de < 1e-2 and dl < 0.05)
        bad += not ok
        rows.append({"q": q, "e0": e0, "chi1": c1, "chi2": c2, "e_eccsur": float(e_ours[0]),
                     "e_gw_eccentricity": e_ref, "rel_diff_e": float(de), "l_eccsur": float(l_ours[0]),
                     "l_gw_eccentricity": l_ref, "abs_diff_l": float(dl), "ok": ok})
        print(f"q={q} e0={e0} chi=({c1},{c2}): e {e_ours[0]:.6f} vs {e_ref:.6f} (rel {de:.1e}), "
              f"l {l_ours[0]:.4f} vs {l_ref:.4f} (diff {dl:.1e}) {'OK' if ok else 'DIFF'}")
    # Continuity diagnostic: does the eccentric code path tend to the ecc = 0 waveform as e0 -> 0?
    # (Not a pass/fail check; it tells how the surrogate should treat the e = 0 anchor points.)
    from eccsur.metrics import mismatch_white

    continuity = []
    for q in (1.0, 2.5):
        c = teob_dali(q=q, ecc=0.0)
        grid = np.arange(-4000.0, 50.0, 1.0)
        hc = c.resample(grid).h22
        for e0 in (1e-5, 1e-4, 1e-3, 1e-2):
            he = teob_dali(q=q, ecc=e0).resample(grid).h22
            mm = mismatch_white(hc, he)
            continuity.append({"q": q, "e0": e0, "mismatch_vs_ecc0": float(mm)})
            print(f"continuity q={q} e0={e0:.0e}: mismatch vs ecc=0 waveform {mm:.2e}")

    with open(out_path, "w") as f:
        json.dump({"t_ref": T_REF, "rows": rows, "continuity": continuity}, f, indent=2)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "crosscheck.json"))
