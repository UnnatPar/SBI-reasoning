"""Low-statistics study: σ_corr vs SBI training-set size, per input arm and estimator.

    python scripts/lowstat_analysis.py [results_dir]     # default outputs/lowstat -> results/lowstat/

σ_corr per (seed, size, arm, method) = sqrt(mean over truths of the variance over pseudo-datasets) / OLS slope.
Ratio to `visible` is taken per seed, then averaged; t-interval over seeds (n=3, t=4.30).
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"visible_raw": ("visible, raw 10 observables", "#9ecae1"), "visible": ("visible + 10 physics summaries", "#1f77b4"),
        "sft": ("+ supervised-flow neutrinos", "#ff7f0e"), "truth_dgpo": ("+ truth-DGPO neutrinos", "#2ca02c"),
        "oracle": ("+ true neutrinos (ceiling)", "0.5")}
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78}


def sigma(rows):
    truths = sorted({r["truth"] for r in rows})
    e = {t: np.array([r["estimate"] for r in rows if r["truth"] == t]) for t in truths}
    slope = np.polyfit(truths, [e[t].mean() for t in truths], 1)[0]
    return float(np.sqrt(np.mean([e[t].var(ddof=1) for t in truths])) / slope), float(slope), \
        {t: float(e[t].mean() - t) for t in truths}


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "lowstat"
    out = ROOT / "results" / "lowstat"
    out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(p.read_text()) for p in sorted(src.glob("reco_inference_s*_n*.json"))]
    table = {}
    for d in runs:
        seed, n = d["seed"], d["args"]["n_sbi_template"]
        for arm in ARMS:
            for method in ("sbi_lin", "sbi_mlp"):
                sel = [r for r in d["rows"] if r["source"] == arm and r["method"] == method]
                if not sel:
                    continue
                s, slope, bias = sigma(sel)
                steps = [x["steps"] for x in d.get("training", {}).get(f"{arm}/{method}", [])]
                table.setdefault((method, arm, n), []).append({"seed": seed, "sigma": s, "slope": slope, "bias": bias,
                                                                "steps": float(np.mean(steps)) if steps else None})
    summary = []
    sizes = sorted({k[2] for k in table})
    for method in ("sbi_mlp", "sbi_lin"):
        print(f"\n{method}: σ_corr GeV (mean over seeds) | ratio to visible [95% t-interval] | mean early-stop steps")
        for n in sizes:
            vis = {x["seed"]: x["sigma"] for x in table.get((method, "visible", n), [])}
            line = [f"n={n:>6}"]
            for arm in ARMS:
                xs = table.get((method, arm, n), [])
                if not xs:
                    continue
                ratios = np.array([x["sigma"] / vis[x["seed"]] for x in xs if x["seed"] in vis])
                k = len(ratios)
                half = T95.get(k - 1, 2.0) * ratios.std(ddof=1) / np.sqrt(k) if k > 1 else float("nan")
                m_sigma = float(np.mean([x["sigma"] for x in xs]))
                steps = [x["steps"] for x in xs if x["steps"] is not None]
                summary.append({"method": method, "arm": arm, "n": n, "sigma": m_sigma,
                                "sigma_seeds": [x["sigma"] for x in xs], "ratio": float(ratios.mean()) if k else None,
                                "ratio_ci": [float(ratios.mean() - half), float(ratios.mean() + half)] if k > 1 else None,
                                "bias": {str(t): float(np.mean([x["bias"][t] for x in xs])) for t in xs[0]["bias"]},
                                "steps": float(np.mean(steps)) if steps else None, "seeds": k})
                line.append(f"{arm} {m_sigma:.3f} ({ratios.mean():.2f}" + (f" [{ratios.mean() - half:.2f},{ratios.mean() + half:.2f}]" if k > 1 else "") +
                            (f", {np.mean(steps):.0f} st" if steps else "") + ")")
            print("  ".join(line))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for col, method in enumerate(("sbi_mlp", "sbi_lin")):
        ax, rx = axes[0, col], axes[1, col]
        for arm, (label, color) in ARMS.items():
            pts = [x for x in summary if x["method"] == method and x["arm"] == arm]
            if not pts:
                continue
            ns = [x["n"] for x in pts]
            ys = [x["sigma"] for x in pts]
            err = [np.std(x["sigma_seeds"], ddof=1) / np.sqrt(len(x["sigma_seeds"])) if len(x["sigma_seeds"]) > 1 else 0 for x in pts]
            ax.errorbar(ns, ys, yerr=err, fmt="o-", color=color, label=label, capsize=2, ms=4)
            if arm != "visible" and all(x["ratio"] is not None for x in pts):
                r = [x["ratio"] for x in pts]
                lo = [x["ratio"] - x["ratio_ci"][0] if x["ratio_ci"] else 0 for x in pts]
                hi = [x["ratio_ci"][1] - x["ratio"] if x["ratio_ci"] else 0 for x in pts]
                rx.errorbar(ns, r, yerr=[lo, hi], fmt="o-", color=color, capsize=2, ms=4)
        ax.axhline(0.337, color="purple", ls=":", lw=1)
        ax.text(sizes[0], 0.36, "Cramér–Rao floor (visible)", color="purple", fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title({"sbi_mlp": "SBI MLP (moment curve)", "sbi_lin": "SBI linear (moment curve)"}[method])
        ax.set_ylabel("σ of fitted mass, 10k events (GeV)")
        rx.axhline(1, color="#1f77b4", lw=1)
        rx.set_ylabel("σ / σ(visible)")
        rx.set_xlabel("SBI training events per template (400/500/600 GeV)")
        rx.set_xscale("log")
        rx.set_ylim(0, 1.6)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Does reconstruction help when the SBI classifier has little simulation? (3 seeds, 95% t-intervals)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_lowstat.png", dpi=150)
    print(f"\nwrote {out / 'fig_lowstat.png'}")


if __name__ == "__main__":
    main()
