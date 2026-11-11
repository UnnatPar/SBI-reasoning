"""Figures for the 3-template study: closure (bias vs mass) and true vs interpolated templates.

    python scripts/template3_figures.py      # -> results/template3/fig_*.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "template3"
NAMES = {"visible": "visible only (MT2)", "sft": "supervised reconstruction", "truth_dgpo": "truth-DGPO",
         "sbi_dgpo": "SBI-DGPO"}
COLORS = {"visible": "#1f77b4", "sft": "#ff7f0e", "truth_dgpo": "#2ca02c", "sbi_dgpo": "#d62728"}


def closure():
    rows = []
    for p in sorted((ROOT / "outputs" / "template3").glob("template3_closure_s*.json")):
        rows += json.loads(p.read_text())["rows"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, s in zip(axes, NAMES):
        for g, style, label in (("g9", "o--", "9 templates (every 25 GeV)"), ("g3", "s-", "3 templates (400/500/600)")):
            sel = [r for r in rows if r["source"] == s and r["grid"] == g]
            ts = sorted({r["truth"] for r in sel})
            mean = [np.mean([r["estimate"] - t for r in sel if r["truth"] == t]) for t in ts]
            sem = [np.std([r["estimate"] for r in sel if r["truth"] == t], ddof=1) / np.sqrt(sum(r["truth"] == t for r in sel)) for t in ts]
            ax.errorbar(ts, mean, yerr=sem, fmt=style, color=COLORS[s], alpha=1.0 if g == "g3" else 0.45, ms=5, capsize=2, label=label)
        for m in (400, 500, 600):
            ax.axvline(m, color="0.6", lw=0.8, ls=":")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(NAMES[s], fontsize=11)
        ax.set_xlabel("true mass (GeV)")
        ax.set_xlim(390, 610)
    axes[0].set_ylabel("fitted − true mass (GeV)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Interpolation closure: dotted lines mark the 3 template masses", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_closure.png", dpi=150)


def morph(a, b, w, n=100000, seed=0):
    rng = np.random.default_rng(seed)
    qa, qb = np.sort(rng.choice(a, n, replace=False)), np.sort(rng.choice(b, n, replace=False))
    return (1 - w) * qa + w * qb


def templates():
    z = np.load(ROOT / "outputs" / "reco_inference" / "reco_inference_raw_s0.npz")
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), gridspec_kw={"height_ratios": [3, 1.3]}, sharex="col")
    for col, (s, lo, hi, bins) in enumerate([("visible", 0, 650, np.arange(0, 650, 5)),
                                             ("sft", 150, 900, np.arange(150, 900, 5)),
                                             ("truth_dgpo", 150, 900, np.arange(150, 900, 5))]):
        ax, rx = axes[0, col], axes[1, col]
        c = 0.5 * (bins[1:] + bins[:-1])
        for m, color in ((450.0, "#9467bd"), (550.0, "#8c564b")):
            k = 400.0 if m < 500 else 500.0
            true = z[f"{s}_template_{m:g}"]
            interp = morph(z[f"{s}_template_{k:g}"], z[f"{s}_template_{k + 100:g}"], (m - k) / 100)
            ht, _ = np.histogram(true, bins=bins, density=True)
            hi_, _ = np.histogram(interp, bins=bins, density=True)
            ax.step(c, ht, where="mid", color=color, lw=1.8, label=f"simulated at {m:g}")
            ax.step(c, hi_, where="mid", color=color, lw=1.2, ls="--", label=f"interpolated from {k:g} and {k + 100:g}")
            with np.errstate(divide="ignore", invalid="ignore"):
                rx.plot(c, np.where(ht > 2e-4, hi_ / ht, np.nan), color=color, lw=1.2)
        for m in (400.0, 500.0, 600.0):
            ax.step(c, np.histogram(z[f"{s}_template_{m:g}"], bins=bins, density=True)[0], where="mid", color="0.75", lw=0.8)
        ax.set_title(f"{NAMES[s]}" + ("  (variable: MT2)" if s == "visible" else "  (variable: mean reconstructed ℓν mass)"), fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
        rx.axhline(1, color="k", lw=0.8)
        rx.set_ylim(0.7, 1.3)
        rx.set_ylabel("interpolated / simulated", fontsize=8)
        rx.set_xlabel("GeV")
        ax.set_xlim(lo, hi)
    axes[0, 0].set_ylabel("density (grey: the 400/500/600 templates)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_templates_interp.png", dpi=150)


def shape_summary():
    """Quantiles of each variable vs mass: linear in m means 3-template morphing is exact."""
    z = np.load(ROOT / "outputs" / "reco_inference" / "reco_inference_raw_s0.npz")
    ms = np.arange(400.0, 600.1, 25.0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, s in zip(axes, ("visible", "sft", "truth_dgpo")):
        for q, color in ((0.1, "#aec7e8"), (0.5, "#1f77b4"), (0.9, "#08306b")):
            v = np.array([np.quantile(z[f"{s}_template_{m:g}"], q) for m in ms])
            lin = np.interp(ms, [400, 500, 600], v[[0, 4, 8]])
            ax.plot(ms, v - lin, "o-", color=color, label=f"{int(q * 100)}th percentile")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(NAMES[s], fontsize=10)
        ax.set_xlabel("true mass (GeV)")
    axes[0].set_ylabel("quantile − straight line\nthrough 400/500/600 (GeV)")
    axes[0].legend(fontsize=8)
    fig.suptitle("How far each distribution's quantiles bend away from the 3-template interpolation", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_quantile_bend.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    closure()
    templates()
    shape_summary()
