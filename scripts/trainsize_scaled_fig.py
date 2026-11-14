"""Bias vs true mass: 3-anchor quadratic vs energy-scaling-prior curve (outputs/trainsize_scaled -> results/trainsize/fig_scaled.png)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
runs = [json.loads(p.read_text()) for p in sorted((ROOT / "outputs" / "trainsize_scaled").glob("trainsize_s*_n*.json"))]
sizes = sorted({d["n"] for d in runs})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
cmap = plt.get_cmap("viridis")
for ax, (base, title) in zip(axes, [("sbi_mlp", "SBI MLP"), ("sbi_lin", "SBI linear")]):
    for i, n in enumerate(sizes):
        c = cmap(i / max(1, len(sizes) - 1))
        for method, ls, mk in ((base, "--", "x"), (base + "_scaled", "-", "o")):
            per = []
            for d in (d for d in runs if d["n"] == n):
                e = {}
                for r in d["rows"]:
                    if r["method"] == method:
                        e.setdefault(r["truth"], []).append(r["estimate"])
                per.append({t: np.mean(v) - t for t, v in e.items()})
            ts = sorted(per[0])
            ax.plot(ts, [np.mean([p[t] for p in per]) for t in ts], ls, marker=mk, ms=3, color=c,
                    label=f"{n:,}/template, {'scaling prior' if method.endswith('scaled') else 'quadratic'}")
    for m in (400, 500, 600):
        ax.axvline(m, color="0.88", lw=0.8, zorder=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("true parent mass (GeV)")
axes[0].set_ylabel("mean estimate − truth (GeV), 10k-event datasets")
axes[0].legend(fontsize=7, ncol=2)
fig.suptitle(f"Replacing the 3-point quadratic with an energy-scaling prior (template events rescaled by m/m_k); "
             f"{len({d['seed'] for d in runs})} seeds", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "results" / "trainsize" / "fig_scaled.png", dpi=150)
