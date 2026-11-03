"""Table and figure from scripts/reco_inference.py runs.

    python scripts/reco_inference_figures.py outputs/reco_inference results/reco_inference

Writes summary.csv and fig_sigma.png. sigma is the sd of the estimate over pseudo-datasets at one
truth mass, pooled over truth masses (root mean variance). An estimator that responds to the mass
with slope b != 1 has its sd scaled by b, so the comparable uncertainty is sigma / b, with b fitted
through the mean estimate at each truth mass (sigma_corr). Averaged over seeds; ratio is
sigma_corr / sigma_corr(visible) for the same inference method.
"""

from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCES = [("visible", "Visible only"), ("noise", "Random ν (control)"), ("oracle", "True ν"),
           ("sft", "Supervised flow"), ("truth_dgpo", "Truth-reward DGPO"),
           ("cond_sft", "Mass-conditioned flow"), ("sbi_dgpo", "SBI-DGPO")]
METHODS = [("sbi_lin", "SBI, linear classifier", "#2a78d6", "o"),
           ("sbi_mlp", "SBI, MLP classifier", "#eb6834", "s"),
           ("hist", "Template fit (visible: MT2; reco: mean ℓ+ν mass)", "#1baf7a", "^")]
GRAY = "#52514e"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY, "legend.frameon": False})


def per_seed(rows):
    """{(source, method): [(sigma_corr, bias, |bias|, scan_sigma, slope) per seed]}"""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["seed"], r["source"], r["method"], r["truth"])].append(r)
    out = collections.defaultdict(list)
    for seed in sorted({k[0] for k in groups}):
        for source, _ in SOURCES:
            for method, *_ in METHODS:
                cells = [v for (s, so, me, t), v in sorted(groups.items()) if (s, so, me) == (seed, source, method)]
                if not cells:
                    continue
                est = [np.array([r["estimate"] for r in c]) for c in cells]
                truths = [c[0]["truth"] for c in cells]
                slope = float(np.polyfit(truths, [e.mean() for e in est], 1)[0])
                sigma = float(np.sqrt(np.mean([e.var(ddof=1) for e in est]))) / slope
                bias = float(np.mean([e.mean() - t for e, t in zip(est, truths)]))
                abs_bias = float(np.mean([abs(e.mean() - t) for e, t in zip(est, truths)]))
                scan = [r.get("scan_sigma") for c in cells for r in c]
                out[(source, method)].append((sigma, bias, abs_bias,
                                              float(np.mean(scan)) if scan[0] is not None else np.nan, slope))
    return out


def main():
    source_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(p.read_text()) for p in sorted(source_dir.glob("reco_inference_s*.json"))]
    rows = [r for run in runs for r in run["rows"]]
    stats = per_seed(rows)
    n_seeds, args = len(runs), runs[0]["args"]
    summary = []
    for source, _ in SOURCES:
        for method, *_ in METHODS:
            v = np.array(stats[(source, method)])
            ref = np.array(stats[("visible", method)])
            ratio = v[:, 0] / ref[:, 0]
            summary.append({"source": source, "method": method, "sigma": v[:, 0].mean(),
                            "sigma_sd_seeds": v[:, 0].std(ddof=1) if n_seeds > 1 else np.nan,
                            "ratio_to_visible": ratio.mean(),
                            "ratio_sd_seeds": ratio.std(ddof=1) if n_seeds > 1 else np.nan,
                            "signed_bias": v[:, 1].mean(), "abs_bias": v[:, 2].mean(), "scan_sigma": v[:, 3].mean(),
                            "slope": v[:, 4].mean()})
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"N = {args['chunk']} events per pseudo-dataset, {args['pseudo']} per truth at {args['truths']}, "
          f"{n_seeds} seeds")
    print(f"{'source':11} {'method':8} {'σ_corr':>14} {'/visible':>12} {'slope':>6} {'bias':>7} {'|bias|':>7} {'scan σ':>7}")
    for e in summary:
        print(f"{e['source']:11} {e['method']:8} {e['sigma']:8.2f}±{e['sigma_sd_seeds']:4.2f} "
              f"{e['ratio_to_visible']:6.2f}±{e['ratio_sd_seeds']:4.2f} {e['slope']:6.3f} {e['signed_bias']:+7.2f} "
              f"{e['abs_bias']:7.2f} {e['scan_sigma']:7.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(SOURCES))
    for (method, label, colour, marker), dx in zip(METHODS, (-0.18, 0.0, 0.18)):
        for ax, column in zip(axes, (0, 2)):
            values = np.array([[s[column] for s in stats[(src, method)]] for src, _ in SOURCES])
            ax.errorbar(x + dx, values.mean(1), yerr=values.std(1, ddof=1) if n_seeds > 1 else None, fmt=marker,
                        color=colour, ms=5, elinewidth=1, capsize=0, label=label)
        ref = np.mean([s[0] for s in stats[("visible", method)]])
        axes[0].axhline(ref, color=colour, lw=0.8, ls=":")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("σ(m̂) / response slope (GeV)")
    axes[0].set_title("Measurement uncertainty (dotted: visible-only, same method)", fontsize=8)
    axes[1].set_ylabel("|mean m̂ − truth| (GeV)")
    axes[1].set_title("Bias", fontsize=8)
    for ax in axes:
        ax.set_xticks(x, [label for _, label in SOURCES], rotation=35, ha="right")
    axes[0].legend(fontsize=6.5, loc="lower left")
    fig.text(0.5, 0.005, f"{args['chunk']:,} events per pseudo-dataset, {args['pseudo']} per truth mass at "
             f"{', '.join(format(t, 'g') for t in args['truths'])} GeV; mean ± sd over {n_seeds} full re-runs.",
             ha="center", fontsize=6.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig_sigma.png", dpi=200)


if __name__ == "__main__":
    main()
