"""Collect convergence reports (<exp>_N<size>.json) into a markdown table and a plot.

Usage: python benchmarks/summarize.py <results_dir> [<results_dir> ...] --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LABELS = {
    "f0": "labels at f0, anomaly fixed (2-D)",
    "reference": "labels at t_ref = -4000 M, anomaly free (3-D)",
    "spin": "labels at t_ref + aligned spins (5-D)",
}


def load(dirs):
    rows = []
    for d in dirs:
        for p in sorted(Path(d).rglob("*_N*.json")):
            m = re.match(r"(.+)_N(\d+)\.json$", p.name)
            if not m:
                continue
            rep = json.loads(p.read_text())
            s = rep["summary"]
            psd = {k: v for k, v in s.items() if k.startswith("mismatch_psd_")}
            rows.append({
                "exp": m.group(1),
                "n_requested": int(m.group(2)),
                "n_train": rep["n_train"],
                "n_test": rep["n_test"],
                "ranks": f"{rep['amp_rank']}/{rep['phase_rank']}",
                "white": s["mismatch_white"],
                "psd": psd,
                "t_sur_ms": rep["timing"]["surrogate_seconds_single_call"] * 1e3,
                "t_model_ms": (rep["timing"].get("model_seconds_per_waveform") or 0) * 1e3,
                "backend": "toy" if any("Toy" in n for n in rep.get("notes", [])) else "teob",
            })
    return sorted(rows, key=lambda r: (r["exp"], r["n_train"]))


def table(rows) -> str:
    psd_keys = sorted({k for r in rows for k in r["psd"]}, key=lambda k: float(re.findall(r"[\d.]+", k)[0]))
    head = ["experiment", "N train", "N test", "SVD ranks", "white median", "white max"]
    head += [f"{k.replace('mismatch_psd_', 'aLIGO ').replace('Msun', ' Msun')} median / max" for k in psd_keys]
    head += ["surrogate [ms]", "model [ms]"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["exp"], str(r["n_train"]), str(r["n_test"]), r["ranks"],
                 f"{r['white']['median']:.1e}", f"{r['white']['max']:.1e}"]
        cells += [f"{r['psd'][k]['median']:.1e} / {r['psd'][k]['max']:.1e}" if k in r["psd"] else "-" for k in psd_keys]
        cells += [f"{r['t_sur_ms']:.2f}", f"{r['t_model_ms']:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _label(exp: str) -> str:
    base, _, variant = exp.partition("-")
    return LABELS.get(base, base) + (f" [{variant}]" if variant else "")


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exps = sorted({r["exp"] for r in rows}, key=lambda e: (e.partition("-")[0] != "f0", e))
    families = {  # one colour family per experiment, shades for its variants
        "f0": ["#c0392b", "#e6550d"],
        "reference": ["#1f77b4", "#6baed6", "#08306b", "#4292c6"],
        "spin": ["#74c476", "#006d2c", "#31a354", "#a1d99b", "#00441b"],
    }
    used: dict[str, int] = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True, sharey=True)
    for exp in exps:
        rs = [r for r in rows if r["exp"] == exp]
        n = [r["n_train"] for r in rs]
        base = exp.partition("-")[0]
        shades = families.get(base, ["#9467bd", "#8c564b", "#7f7f7f"])
        c = shades[used.get(base, 0) % len(shades)]
        used[base] = used.get(base, 0) + 1
        axes[0].loglog(n, [r["white"]["median"] for r in rs], "o-", color=c, label=_label(exp))
        axes[1].loglog(n, [r["white"]["max"] for r in rs], "s--", color=c)
    for ax, title in zip(axes, ("median over test points", "worst test point")):
        ax.set_title(title)
        ax.set_xlabel("training waveforms")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("mismatch (white noise, time/phase optimised)")
    backend = rows[0]["backend"] if rows else ""
    fig.suptitle(f"Surrogate convergence ({'TEOBResumS-Dali' if backend == 'teob' else 'toy model'})")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--include", default=None, help="comma-separated experiment names to keep")
    ap.add_argument("--name", default="summary", help="basename of the outputs")
    args = ap.parse_args()
    rows = load(args.dirs)
    if args.include:
        rows = [r for r in rows if r["exp"] in set(args.include.split(","))]
    if not rows:
        raise SystemExit("no reports found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = table(rows)
    (out / f"{args.name}.md").write_text(md + "\n")
    (out / f"{args.name}.json").write_text(json.dumps(rows, indent=2))
    plot(rows, out / f"{args.name}.png")
    print(md)


if __name__ == "__main__":
    main()
