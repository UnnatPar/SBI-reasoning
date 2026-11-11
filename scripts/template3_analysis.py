"""Summarize outputs/template3/template3_closure_s*.json: closure (bias per truth), σ_corr, scan σ and pull width,
for the 3-template (400/500/600) and 9-template grids.

    python scripts/template3_analysis.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEST = [437.5, 487.5, 537.5]


def main():
    rows = []
    for p in sorted((ROOT / "outputs" / "template3").glob("template3_closure_s*.json")):
        rows += json.loads(p.read_text())["rows"]
    seeds = sorted({r["seed"] for r in rows})
    summary = {}
    for s in sorted({r["source"] for r in rows}):
        for g in ("g9", "g3"):
            sel = [r for r in rows if r["source"] == s and r["grid"] == g]
            per_seed = []
            for seed in seeds:
                e = {t: np.array([r["estimate"] for r in sel if r["seed"] == seed and r["truth"] == t]) for t in TEST}
                slope = np.polyfit(TEST, [e[t].mean() for t in TEST], 1)[0]
                per_seed.append((np.sqrt(np.mean([e[t].var(ddof=1) for t in TEST])) / slope, slope))
            truths = sorted({r["truth"] for r in sel})
            bias = {t: float(np.mean([r["estimate"] for r in sel if r["truth"] == t]) - t) for t in truths}
            pulls = np.array([(r["estimate"] - r["truth"]) / r["scan_sigma"] for r in sel])
            # pull about each (seed, truth) mean: coverage of the stated width, separate from closure bias
            centred = np.concatenate([
                [(r["estimate"] - m) / r["scan_sigma"] for r in grp]
                for grp in ([r for r in sel if r["seed"] == seed and r["truth"] == t] for seed in seeds for t in truths)
                for m in [np.mean([r["estimate"] for r in grp])]])
            summary[f"{s}/{g}"] = {
                "sigma_corr": float(np.mean([x[0] for x in per_seed])),
                "slope": float(np.mean([x[1] for x in per_seed])),
                "scan_sigma": float(np.mean([r["scan_sigma"] for r in sel if r["truth"] in TEST])),
                "bias": bias, "pull_mean": float(pulls.mean()), "pull_sd": float(pulls.std(ddof=1)),
                "pull_sd_centred": float(centred.std(ddof=1)),
                "coverage_1sigma": float(np.mean(np.abs(pulls) <= 1.0)),
            }
            v = summary[f"{s}/{g}"]
            print(f"{s:11s} {g}: σ_corr {v['sigma_corr']:.3f} GeV (slope {v['slope']:.3f}), scan σ {v['scan_sigma']:.3f}, "
                  f"pull sd {v['pull_sd']:.2f} (about mean {v['pull_sd_centred']:.2f}), 1σ coverage {v['coverage_1sigma']:.2f}, "
                  f"bias " + " ".join(f"{t:g}:{b:+.2f}" for t, b in bias.items()))
    (ROOT / "outputs" / "template3" / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
