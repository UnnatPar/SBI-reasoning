"""Figures for the results slides, from saved outputs only (no training, seconds on a laptop).

    python scripts/slides_figures.py outputs/slides

Inputs: outputs/reco_inference (v2, 3 seeds, raw arrays), outputs/reco_inference_ft (control and replicas),
outputs/reco_score (score_dgpo), outputs/learned_summary, outputs/me_floor, outputs/slides/slides_scans.json
(scripts/slides_scans.py). Writes PNGs sized for a 16:9 slide.
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID_C, BG = "#1a1a19", "#6b6a64", "#e4e3dd", "#fbfbf8"
COL = {"visible": INK, "sft": "#2a78d6", "truth_dgpo": "#1baf7a", "cond_sft": "#eda100", "sbi_dgpo": "#eb6834",
       "score_dgpo": "#e87ba4", "oracle": "#6250d6", "noise": "#a8a7a0", "sft_ft": "#008300", "learned": "#e34948",
       "mt2": INK}
NAME = {"visible": "Visible only", "sft": "Supervised flow", "truth_dgpo": "Truth-reward DGPO",
        "cond_sft": "Mass-conditioned flow", "sbi_dgpo": "SBI-DGPO", "score_dgpo": "Scoring-rule DGPO",
        "oracle": "True ν", "noise": "Random ν", "sft_ft": "Supervised fine-tune (per dataset)",
        "learned": "Learned 1D summary", "mt2": "mT2"}
METHOD = {"sbi_lin": "SBI, linear", "sbi_mlp": "SBI, MLP", "hist": "Template fit"}
TRUTHS = [437.5, 487.5, 537.5]
FLOOR = {437.5: 0.310, 487.5: 0.340, 537.5: 0.362}
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "legend.fontsize": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "legend.frameon": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print(name)


def rows_of(path):
    return json.loads(Path(path).read_text())["rows"]


def sigma_corr(est):
    """est: {truth: array} -> slope-corrected sd, slope, per-truth mean bias."""
    slope = np.polyfit(TRUTHS, [est[t].mean() for t in TRUTHS], 1)[0]
    return (np.sqrt(np.mean([est[t].var(ddof=1) for t in TRUTHS])) / slope, slope,
            {t: est[t].mean() - t for t in TRUTHS})


def table(rows, source, method):
    return {t: np.array([r["estimate"] for r in rows if r["source"] == source and r["method"] == method
                         and r["truth"] == t]) for t in TRUTHS}


V2 = [rows_of(O / f"reco_inference/reco_inference_s{s}.json") for s in range(3)]
SC = [rows_of(O / f"reco_score/reco_inference_s{s}.json") for s in range(3)]
scans = json.loads((OUT / "slides_scans.json").read_text())
raw = np.load(O / "reco_inference/reco_inference_raw_s0.npz")
raw_sc = np.load(O / "reco_score/reco_inference_raw_s0.npz")

# 1. headline: sigma per source x method, with floor
src_order = ["visible", "noise", "sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "score_dgpo"]
fig, ax = plt.subplots(figsize=(12.8, 6.4))
y = np.arange(len(src_order))[::-1]
for (m, lab), dy, mk, c in zip(METHOD.items(), (-0.22, 0, 0.22), ("o", "s", "^"), ("#2a78d6", "#eb6834", "#1baf7a")):
    vals = []
    for s in src_order:
        rr = SC if s == "score_dgpo" else V2
        vals.append([sigma_corr(table(r, s, m))[0] for r in rr])
    vals = np.array(vals)
    ax.errorbar(vals.mean(1), y + dy, xerr=vals.std(1, ddof=1), fmt=mk, color=c, ms=9, capsize=0, label=lab, lw=1.5)
ax.axvspan(0.0, 0.337, color="#d9d6f5", alpha=0.6, lw=0)
ax.text(0.215, y[0] + 0.45, "best possible\n(ME floor)", color="#4b3fb0", fontsize=12, va="top")
ax.set_xscale("log")
ax.set_xlim(0.2, 40)
ax.set_yticks(y, [NAME[s] for s in src_order])
ax.set_xlabel("σ of the mass estimate, slope-corrected (GeV, log scale)  ·  mean ± sd over 3 seeds")
ax.legend(loc="upper right", ncol=3)
ax.grid(axis="y", visible=False)
save(fig, "fig_headline")

# 2. ratio heatmap-style table data (sigma / visible) kept as json for an HTML table
ratio = {}
for s in src_order + ["oracle"]:
    for m in METHOD:
        rr = SC if s == "score_dgpo" else V2
        vs = [sigma_corr(table(r, s, m))[0] / sigma_corr(table(r, "visible", m))[0] for r in rr]
        ss = [sigma_corr(table(r, s, m))[0] for r in rr]
        ratio[f"{s}/{m}"] = (float(np.mean(ss)), float(np.mean(vs)))
(OUT / "ratio_table.json").write_text(json.dumps(ratio, indent=1))

# 3. visible templates (MT2), sequential by mass
sv = scans["sources"]["visible"]
cen = np.array(sv["centers"])
cmap = plt.get_cmap("Blues")
fig, ax = plt.subplots(figsize=(12.8, 6.0))
for i, m in enumerate(scans["grid"]):
    h = np.array(sv["raw_hists"][f"{m:g}"], float)
    ax.step(cen, h / h.sum() / 5.0, where="mid", color=cmap(0.3 + 0.7 * i / 8), lw=2)
    k = np.argmax(h)
ax.set_xlim(0, 700)
ax.set_xlabel("mT2 (GeV)")
ax.set_ylabel("events / GeV (normalised)")
sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", [cmap(0.3), cmap(1.0)]),
                           norm=plt.Normalize(400, 600))
cb = fig.colorbar(sm, ax=ax, pad=0.01)
cb.set_label("template mass (GeV)")
ax.set_title("Visible-only templates: mT2 at 9 masses, 100k events each (5 GeV bins)", loc="left")
save(fig, "fig_templates_visible")

# 4. reconstructed-mass templates, small multiples
recos = ["oracle", "sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "score_dgpo"]
fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.6), sharex=True)
for ax, s in zip(axes.ravel(), recos):
    d = scans["sources"][s]
    c = np.array(d["centers"])
    for i, m in enumerate(scans["grid"]):
        if m not in (400.0, 500.0, 600.0):
            continue
        h = np.array(d["raw_hists"][f"{m:g}"], float)
        ax.step(c, h / h.sum() / 5.0, where="mid", color=cmap(0.4 + 0.6 * (m - 400) / 200), lw=2,
                label=f"{m:g} GeV")
    ax.set_title(NAME[s], loc="left", color=COL[s], fontweight="bold")
    ax.set_xlim(250, 800)
for ax in axes[1]:
    ax.set_xlabel("mean reconstructed ℓ+ν mass (GeV)")
axes[0, 0].legend(loc="upper right")
axes[0, 0].set_ylabel("events / GeV")
axes[1, 0].set_ylabel("events / GeV")
save(fig, "fig_templates_reco")

# 5. morphing illustration (visible)
fig, ax = plt.subplots(figsize=(12.8, 5.6))
for m, c, lab in ((425.0, cmap(0.45), "template 425 (simulated)"), (450.0, cmap(0.95), "template 450 (simulated)")):
    h = np.array(sv["raw_hists"][f"{m:g}"], float)
    ax.step(cen, h / h.sum() / 5.0, where="mid", color=c, lw=2, label=lab)
mor = np.array(sv["templates"]["437.5"])
ax.plot(cen, mor / 5.0, color="#eb6834", lw=2.5, ls="--", label="437.5, morphed + 1.25 GeV kernel")
ax.set_xlim(150, 520)
ax.set_xlabel("mT2 (GeV)")
ax.set_ylabel("events / GeV (normalised)")
ax.legend(loc="upper left")
save(fig, "fig_morphing")

# 6. example fits at 487.5, chunk 0
show = ["visible", "sft", "sbi_dgpo", "score_dgpo"]
fig, axes = plt.subplots(2, 2, figsize=(12.8, 6.8))
for ax, s in zip(axes.ravel(), show):
    d = scans["sources"][s]
    c = np.array(d["centers"])
    ex = [e for e in d["examples"] if e["truth"] == 487.5][0]
    cnt = np.array(ex["counts"], float)
    ax.errorbar(c, cnt, yerr=np.sqrt(cnt), fmt="o", ms=3.5, color=INK, elinewidth=0.8, label="pseudo-data (10k events)")
    ax.step(c, ex["best_template"], where="mid", color=COL[s] if s != "visible" else "#2a78d6", lw=2,
            label=f"best fit m̂ = {ex['estimate']:.2f} ± {ex['half_width']:.2f}")
    lo, hi = (150, 560) if s == "visible" else (300, 720)
    ax.set_xlim(lo, hi)
    ax.set_title(NAME[s] + (" (mT2)" if s == "visible" else " (mean ℓ+ν mass)"), loc="left", fontsize=14)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_ylabel("events / bin")
save(fig, "fig_example_fits")

# 7. likelihood scans, small multiples
srcs = ["visible", "sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "score_dgpo"]
fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.6), sharey=True)
for ax, s in zip(axes.ravel(), srcs):
    d = scans["sources"][s]
    for e in [e for e in d["examples"] if e["truth"] == 487.5]:
        ax.plot(e["scan_m"], e["scan_nll"], color=COL[s] if s != "visible" else "#2a78d6", lw=1.8, alpha=0.9)
    ax.axhline(1.0, color=MUTED, lw=1, ls="--")
    ax.axvline(487.5, color=MUTED, lw=1, ls=":")
    ax.set_ylim(0, 8)
    ax.set_xlim(475, 500)
    ax.set_title(NAME[s], loc="left", color=COL[s] if s != "visible" else INK, fontweight="bold", fontsize=14)
for ax in axes[1]:
    ax.set_xlabel("m (GeV)")
axes[0, 0].set_ylabel("−2 Δ ln L")
axes[1, 0].set_ylabel("−2 Δ ln L")
save(fig, "fig_scans")

# 8. estimate distributions (m_hat - truth), seed 0 + score seed 0, template fit and SBI MLP
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), sharey=True)
order = ["visible", "sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "score_dgpo"]
for ax, m in zip(axes, ("sbi_mlp", "hist")):
    for i, s in enumerate(order):
        rr = SC[0] if s == "score_dgpo" else V2[0]
        tb = table(rr, s, m)
        d = np.concatenate([tb[t] - t for t in TRUTHS])
        jitter = np.random.default_rng(i).uniform(-0.25, 0.25, len(d))
        ax.scatter(d, np.full(len(d), len(order) - 1 - i) + jitter, s=14, color=COL[s], alpha=0.65, lw=0)
        ax.plot([np.median(d)] * 2, [len(order) - 1 - i - 0.35, len(order) - 1 - i + 0.35], color=INK, lw=2)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_title(METHOD[m] + "   (90 pseudo-datasets: 30 × 3 truths)", loc="left", fontsize=14)
    ax.set_xlabel("m̂ − true mass (GeV)")
    ax.set_xlim(-25, 15) if m == "sbi_mlp" else ax.set_xlim(-12, 12)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(order))[::-1], [NAME[s] for s in order])
save(fig, "fig_estimates")

# 9. response: mean m_hat vs truth (3 seeds), for SBI MLP and template fit
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
for ax, m in zip(axes, ("sbi_mlp", "hist")):
    for s in ["visible", "sft", "cond_sft", "sbi_dgpo"]:
        means = np.array([[table(r, s, m)[t].mean() - t for t in TRUTHS] for r in V2])
        ax.errorbar(TRUTHS, means.mean(0), yerr=means.std(0, ddof=1), fmt="-o", color=COL[s], ms=7, capsize=3,
                    label=NAME[s], lw=2)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(TRUTHS)
    ax.set_xlabel("true mass (GeV)")
    ax.set_title(METHOD[m], loc="left")
axes[0].set_ylabel("mean m̂ − truth (GeV)")
axes[0].legend(loc="lower right")
save(fig, "fig_response")

# 10. coverage of the template-fit scan width: pulls
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), gridspec_kw={"width_ratios": [1.3, 1]})
srcs = ["visible", "sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "score_dgpo"]
pull_sd, cover = [], []
for s in srcs:
    rr = SC if s == "score_dgpo" else V2
    p = np.concatenate([[(r_["estimate"] - r_["truth"]) / max(r_["scan_sigma"], 0.125) for r_ in rows
                         if r_["source"] == s and r_["method"] == "hist"] for rows in rr])
    pull_sd.append(np.std(p))
    cover.append(np.mean(np.abs(p) < 1))
yy = np.arange(len(srcs))[::-1]
shown = np.minimum(pull_sd, 30)
axes[0].barh(yy, shown, color=[COL[s] for s in srcs], height=0.6)
axes[0].axvline(1, color=INK, lw=1.5, ls="--")
axes[0].set_xscale("log")
axes[0].set_yticks(yy, [NAME[s] for s in srcs])
axes[0].set_xlabel("sd of pull = (m̂ − truth) / scan σ   (1 = calibrated)")
axes[0].set_xlim(0.5, 60)
for yv, v, sh in zip(yy, pull_sd, shown):
    axes[0].text(sh * 1.08, yv, f"{v:.1f}" if v < 30 else "> 30 (scan σ ≈ 0)", va="center", fontsize=13)
axes[0].grid(axis="y", visible=False)
axes[1].barh(yy, cover, color=[COL[s] for s in srcs], height=0.6)
axes[1].axvline(0.683, color=INK, lw=1.5, ls="--")
axes[1].set_xlim(0, 1)
axes[1].set_yticks(yy, [""] * len(srcs))
axes[1].set_xlabel("coverage of ±1 scan σ   (target 0.68)")
for yv, v in zip(yy, cover):
    axes[1].text(v + 0.02, yv, f"{v:.2f}", va="center", fontsize=13)
axes[1].grid(axis="y", visible=False)
save(fig, "fig_coverage")

# 11. per-event reconstructed mass at truth 487.5 vs true-nu mass
fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.6), sharex=True, sharey=True)
bins = np.arange(300, 800, 5.0)
truth_m = raw["oracle_test_487.5"]
for ax, s in zip(axes.ravel(), ["sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "score_dgpo", "noise"]):
    v = raw_sc[f"{s}_test_487.5"] if s == "score_dgpo" else raw[f"{s}_test_487.5"]
    ax.hist(truth_m, bins=bins, density=True, histtype="stepfilled", color="#d9d6f5", label="true ν")
    ax.hist(v, bins=bins, density=True, histtype="step", color=COL[s], lw=2.2, label=NAME[s])
    ax.axvline(487.5, color=MUTED, lw=1, ls=":")
    med = np.median(v)
    ax.set_title(NAME[s], loc="left", fontsize=14, color=COL[s] if s != "noise" else MUTED, fontweight="bold")
    ax.text(0.98, 0.95, f"median {med:.0f}\nIQR {np.subtract(*np.percentile(v, [75, 25])):.0f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=12, color=INK)
    ax.set_ylim(0, 0.03)
fig.supxlabel("mean reconstructed ℓ+ν mass per event (GeV), true mass 487.5; true-ν peak (shaded) truncated at ≈ 0.1", fontsize=14)
axes[0, 0].legend(loc="upper left", fontsize=11)
save(fig, "fig_mass_distributions")

# 12. matrix-element floor and closure
me = json.loads((O / "me_floor/me_floor_s0.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
I = [me["truths"][str(t)]["fisher_score2"] for t in TRUTHS]
Ise = [me["truths"][str(t)]["fisher_score2_se"] for t in TRUTHS]
fl = [1 / np.sqrt(1e4 * i) for i in I]
fle = [0.5 * f * e / i for f, e, i in zip(fl, Ise, I)]
ax.errorbar(TRUTHS, fl, yerr=fle, fmt="-o", color="#6250d6", ms=8, lw=2, capsize=3, label="Cramér–Rao floor 1/√(N·I)")
for t, dx in zip(TRUTHS, (0, 0, 0)):
    c = json.loads((O / f"me_floor/me_closure_{t:g}_n500_s0.json").read_text())
    k = np.sqrt(500 / 1e4)
    ax.errorbar(t + 3, c["sd"] * k, yerr=c["sd_se"] * k, fmt="s", color="#eb6834", ms=8, capsize=3,
                label="maximum-likelihood fit, measured spread" if t == TRUTHS[0] else None)
mlp = [np.mean([np.std(table(r, "visible", "sbi_mlp")[t], ddof=1) / sigma_corr(table(r, "visible", "sbi_mlp"))[1]
                for r in V2]) for t in TRUTHS]
ax.plot(TRUTHS, mlp, "--", color="#2a78d6", lw=2, label="SBI MLP (visible), for scale")
ax.set_ylim(0, 0.9)
ax.set_xticks(TRUTHS)
ax.set_xlabel("true mass (GeV)")
ax.set_ylabel("σ for N = 10,000 events (GeV)")
ax.legend(loc="lower center", fontsize=12)
ax = axes[1]
for t, c_ in zip(TRUTHS, ("#9ec5f0", "#2a78d6", "#123e7a")):
    c = json.loads((O / f"me_floor/me_closure_{t:g}_n500_s0.json").read_text())
    e = np.array(c["estimates"]) - t
    ax.hist(e, bins=np.arange(-6, 6.01, 0.75), histtype="step", lw=2.2, color=c_, label=f"truth {t:g}")
xs = np.linspace(-6, 6, 200)
s500 = np.mean(fl) * np.sqrt(1e4 / 500)
ax.plot(xs, 40 * 0.75 * np.exp(-0.5 * (xs / s500) ** 2) / (s500 * np.sqrt(2 * np.pi)), color="#6250d6", lw=2, ls="--",
        label=f"floor prediction (σ = {s500:.2f})")
ax.set_xlabel("MLE − true mass, N = 500 events (GeV)")
ax.set_ylabel("pseudo-datasets")
ax.legend(loc="upper left", fontsize=12)
save(fig, "fig_floor")

# 13. noise decomposition
nd = json.loads((O / "reco_inference_ft/noise_decomposition.json").read_text())["across_seeds"]
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
ax = axes[0]
for m, c in (("sbi_mlp", "#eb6834"), ("sbi_lin", "#2a78d6")):
    vis = nd[m]["visible"][0]
    obs = [nd[m][f"K{k}_obs"] for k in range(1, 5)]
    pred = [nd[m][f"K{k}_pred"][0] for k in range(1, 5)]
    ax.errorbar(range(1, 5), [o[0] / vis for o in obs], yerr=[[(o[0] - o[1]) / vis for o in obs],
                [(o[2] - o[0]) / vis for o in obs]], fmt="o", color=c, ms=9, capsize=3, label=f"{METHOD[m]}: measured")
    kk = np.linspace(1, 12, 100)
    vseed = nd[m]["seed_sd"][0] ** 2
    vdata = nd[m]["sigma_inf"][0] ** 2
    ax.plot(kk, np.sqrt(vdata + vseed / kk) / vis, color=c, lw=2, label=f"{METHOD[m]}: √(V_data + V_seed/K)")
    ax.axhline(nd[m]["sigma_inf"][0] / vis, color=c, lw=1, ls=":")
ax.axhline(1, color=INK, lw=1.5, ls="--")
ax.text(11.8, 1.02, "visible only", ha="right", fontsize=12)
ax.set_xlabel("K = SBI-DGPO fine-tunes averaged per dataset")
ax.set_ylabel("σ / σ(visible only)")
ax.legend(loc="upper right", fontsize=11.5)
ax.set_ylim(0.8, 2.1)
ax = axes[1]
labels = ["Supervised\nfine-tune", "SBI-DGPO\n1 seed", "SBI-DGPO\nK → ∞"]
for j, (m, c) in enumerate((("sbi_mlp", "#eb6834"), ("sbi_lin", "#2a78d6"))):
    vals = [nd[m]["sft_ft_ratio"], nd[m]["ratio_1seed"], nd[m]["ratio_inf"]]
    x = np.arange(3) + (j - 0.5) * 0.36
    ax.bar(x, [v[0] for v in vals], width=0.34, color=c, label=METHOD[m])
    ax.errorbar(x, [v[0] for v in vals], yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], fmt="none",
                color=INK, capsize=4, lw=1.5)
ax.axhline(1, color=INK, lw=1.5, ls="--")
ax.set_xticks(range(3), labels)
ax.set_ylabel("σ / σ(visible only), 95% interval")
ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)
save(fig, "fig_noise")

# 14. score-DGPO training curve vs references, and learned-summary comparison
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes[0]
for s, c in zip(range(3), ("#e87ba4", "#c4527d", "#f2a9c5")):
    it, val = [], []
    for line in (O / f"reco_score/run_s{s}.log").read_text().splitlines():
        g = re.search(r"score-dgpo (\d+)/\d+ E log q\(m\|y\)=(-?[\d.]+)", line)
        if g:
            it.append(int(g.group(1)))
            val.append(float(g.group(2)))
    ax.plot(it, val, color=c, lw=1.8, label=f"scoring-rule DGPO, seed {s}")
for yv, lab, c in ((-0.17, "prior only (y carries no information)", MUTED), (0.10, "learned 1D summary (direct)", "#e34948")):
    ax.axhline(yv, color=c, lw=1.5, ls="--")
    ax.text(200, yv + 0.012, lab, color=c, fontsize=12)
ax.set_ylim(-0.25, 0.2)
ax.set_xlabel("DGPO iteration")
ax.set_ylabel("E log q(m_true | y)   (100-GeV units)")
ax.legend(loc="lower right", fontsize=11)
ax = axes[1]
ls_rows = [rows_of(O / f"learned_summary/learned_summary_s{s}.json") for s in range(3)]
vals = {}
for v in ("mt2", "learned"):
    vals[v] = [sigma_corr({t: np.array([r["estimate"] for r in rows if r["variable"] == v and r["truth"] == t])
                           for t in TRUTHS})[0] for rows in ls_rows]
vals["score_dgpo"] = [sigma_corr(table(r, "score_dgpo", "hist"))[0] for r in SC]
vals["sft"] = [sigma_corr(table(r, "sft", "hist"))[0] for r in SC]
keys = ["sft", "score_dgpo", "mt2", "learned"]
x = np.arange(len(keys))
for i, k in enumerate(keys):
    ax.bar(i, np.mean(vals[k]), width=0.6, color=COL[k] if k != "mt2" else "#52514e")
    ax.scatter(np.full(3, i), vals[k], color=INK, s=22, zorder=3)
    ax.text(i + 0.33, np.mean(vals[k]) + 0.03, f"{np.mean(vals[k]):.2f}", ha="left", fontsize=13, fontweight="bold")
ax.axhspan(0, 0.337, color="#d9d6f5", alpha=0.7, lw=0)
ax.text(3.45, 0.2, "floor", ha="right", color="#4b3fb0", fontsize=12)
ax.set_xticks(x, ["Supervised\nflow", "Scoring-\nrule DGPO", "mT2", "Learned\n1D summary"], fontsize=13)
ax.set_xlim(-0.5, 3.9)
ax.set_ylabel("template-fit σ (GeV), dots = seeds")
ax.grid(axis="x", visible=False)
save(fig, "fig_score")
print("done")
