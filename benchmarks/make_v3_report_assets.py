"""Build the v3.0 report figures and compact JSON archives from ``results/v3``.

Usage::

    python benchmarks/make_v3_report_assets.py --results results/v3 --date 2026-12-04

Writes ``docs/figures/v30_*.png`` and ``docs/results/v30_*_<date>.json``. Only reads result
files; no waveform model is needed.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_sxs(sxs: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    rows = sxs["rows"]
    names = list(sxs["models"])
    labels = {"v2_teob": "v2 (trained on TEOBResumS-Dalí)", "v3_seobnr": "v3 (trained on SEOBNRv5EHM)"}
    colors = {"v2_teob": ORANGE, "v3_seobnr": BLUE}
    ids = [r["sxs_id"].replace("SXS:BBH:", "") for r in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.32 * len(rows) + 1.6), sharey=True)
    for ax, key, title in ((axes[0], "mm22_white", "(2,2) mode, white noise"),
                           (axes[1], "mm_pol60_white", "4-mode strain at 60° inclination")):
        for n in names:
            v = np.array([r[n].get(key, np.nan) for r in rows])
            ax.scatter(v, y, s=36, color=colors.get(n, INK), edgecolor="white", linewidth=1.2,
                       zorder=3, label=labels.get(n, n))
        for i, r in enumerate(rows):
            vals = [r[n].get(key, np.nan) for n in names]
            ax.plot(vals, [i, i], color=GRID, lw=1.5, zorder=1)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("mismatch against SXS NR", fontsize=9, color=INK2)
        _style(ax)
    axes[0].set_yticks(y, [f"{i}  q={r['q']:.1f}" for i, r in zip(ids, rows)], fontsize=8)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(0.005, 0.965), ncol=2)
    s = sxs["summary"]
    fig.suptitle(f"Same protocol, {len(rows)} public SXS eccentric simulations: median (2,2) "
                 f"{s['v2_teob']['mm22_white']['median']:.1e} -> {s['v3_seobnr']['mm22_white']['median']:.1e}",
                 fontsize=10.5, color=INK, x=0.01, y=0.985, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_ecc(teob: dict, seob: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for rep, col, lbl in ((teob, ORANGE, "TEOBResumS-Dalí surrogate, e ≤ 0.4"),
                          (seob, BLUE, "SEOBNRv5EHM surrogate, e ≤ 0.2")):
        st = rep["stages"][-1]
        e, m = np.array(st["test_ecc"]), np.array(st["test_mm_white"])
        ax.scatter(e, m, s=22, color=col, edgecolor="white", linewidth=0.8, alpha=0.9,
                   label=f"{lbl} (N = {st['n_train']:,})")
    ax.axhline(1e-3, color=INK2, ls=":", lw=1)
    ax.text(-0.012, 1.1e-3, "1e-3", fontsize=8, color=INK2, va="bottom", ha="left")
    ax.set_yscale("log")
    ax.set_xlabel("eccentricity $e_{gw}$ at $t_{ref} = -4000\\,M$", fontsize=9, color=INK2)
    ax.set_ylabel("(2,2) white mismatch vs. its own model", fontsize=9, color=INK2)
    ax.set_title("Held-out test waveforms: error grows with eccentricity", fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _compact_training(rep: dict) -> dict:
    out = {k: v for k, v in rep.items() if k != "adaptive_diagnostics"}
    return out


def _compact_precessing(rep: dict) -> dict:
    out = dict(rep)
    stages = []
    for i, s in enumerate(rep["stages"]):
        s = dict(s)
        if i < len(rep["stages"]) - 1:
            s.pop("rows", None)
        stages.append(s)
    out["stages"] = stages
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/v3")
    ap.add_argument("--date", required=True)
    ap.add_argument("--docs", default="docs")
    args = ap.parse_args()
    R, D = Path(args.results), Path(args.docs)
    (D / "figures").mkdir(parents=True, exist_ok=True)
    (D / "results").mkdir(parents=True, exist_ok=True)

    teob = json.loads((R / "teob_e040/surrogate_v3_teob_5d_4mode_e040.json").read_text())
    seob = json.loads((R / "seobnr_e020/surrogate_v3_seobnr_5d_4mode.json").read_text())
    prec = json.loads((R / "precessing/precessing_report.json").read_text())
    sxs = json.loads((R / "sxs/sxs_v3.json").read_text())

    fig_sxs(sxs, D / "figures/v30_sxs_seobnr_vs_teob.png")
    fig_ecc(teob, seob, D / "figures/v30_eccentricity_reach.png")
    shutil.copyfile(R / "seobnr_e020/surrogate_v3_seobnr_5d_4mode.png", D / "figures/v30_seobnr_training.png")
    shutil.copyfile(R / "teob_e040/surrogate_v3_teob_5d_4mode_e040.png", D / "figures/v30_teob_e040_training.png")
    shutil.copyfile(R / "precessing/precessing_report.png", D / "figures/v30_precessing.png")

    dump = lambda obj, name: (D / "results" / f"{name}_{args.date}.json").write_text(  # noqa: E731
        json.dumps(obj, indent=1, default=float))
    dump(_compact_training(seob), "v30_seobnr_5d_e020")
    dump(_compact_training(teob), "v30_teob_5d_e040")
    dump(_compact_precessing(prec), "v30_precessing_7d")
    dump(sxs, "v30_sxs_nr")
    print("wrote", sorted(p.name for p in (D / "figures").glob("v30_*")),
          sorted(p.name for p in (D / "results").glob(f"v30_*_{args.date}.json")))


if __name__ == "__main__":
    main()
