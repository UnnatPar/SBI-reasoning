"""Measured E_m[u] vs the quadratic through the 3 anchors, per training size (seeds with u_mean saved).

    python scripts/trainsize_curves.py     # -> results/trainsize/fig_curves.png
u is normalised per component as (u(m) - u(400)) / (u(600) - u(400)) of the measured curve, as in
results/toy_mass/fig_diagnosis.png. The lower panels show measured - quadratic in the same units.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
runs = [json.loads(p.read_text()) for p in sorted((ROOT / "outputs" / "trainsize").glob("trainsize_s*_n*.json"))]
runs = [d for d in runs if "u_mean" in d["info"]["sbi_mlp"]]
sizes = sorted({d["n"] for d in runs})
fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
cmap = plt.get_cmap("viridis")
for col, (method, j) in enumerate([("sbi_mlp", 0), ("sbi_mlp", 1), ("sbi_lin", 0), ("sbi_lin", 1)]):
    ax, rx = axes[0, col], axes[1, col]
    for i, n in enumerate(sizes):
        meas, quad = [], []
        for d in (d for d in runs if d["n"] == n):
            um, uc = d["info"][method]["u_mean"], d["info"][method]["u_curve"]
            ts = sorted(float(t) for t in um)
            m = np.array([um[str(t)][j] for t in ts]); q = np.array([uc[str(t)][j] for t in ts])
            lo, hi = m[ts.index(400.0)], m[ts.index(600.0)]
            meas.append((m - lo) / (hi - lo)); quad.append((q - lo) / (hi - lo))
        meas, quad, c = np.mean(meas, 0), np.mean(quad, 0), cmap(i / max(1, len(sizes) - 1))
        ax.plot(ts, meas, "o", color=c, ms=4, label=f"{n:,}/template")
        ax.plot(ts, quad, "-", color=c, lw=1)
        rx.plot(ts, meas - quad, "o-", color=c, ms=3)
        if col in (0, 2):
            k = ts.index(437.5)
            print(f"{method} u{j + 1} n={n:>6}: raw span {hi - lo:7.3f}, measured - quadratic at 437.5 = {meas[k] - quad[k]:+.4f} of span")
    ax.set_title(f"{'MLP' if method == 'sbi_mlp' else 'linear'}: u{j + 1} = <log p{500 + 100 * j} − log p{400 + 100 * j}>")
    rx.axhline(0, color="k", lw=0.8)
    rx.set_xlabel("true parent mass (GeV)")
    for a in (ax, rx):
        for t in (400, 500, 600):
            a.axvline(t, color="0.88", lw=0.8, zorder=0)
axes[0, 0].set_ylabel("measured u (dots) and quadratic through 400/500/600 (lines)\nnormalised to the template span")
axes[1, 0].set_ylabel("measured − quadratic")
axes[0, 0].legend(fontsize=8, title="training events")
fig.suptitle("Why the MLP bias grows with training size: the measured curve leaves the 3-point quadratic between templates "
             f"({len({d['seed'] for d in runs})} seeds, 200k test events per mass)", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "results" / "trainsize" / "fig_curves.png", dpi=150)
