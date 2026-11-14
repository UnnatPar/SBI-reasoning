"""Training-set-size scan for the visible-only SBI estimators, with fixed validation sets (mentor, 2026-11-13).

Question: is the MLP's mass-dependent bias (-12/-2/+3 GeV at 437.5/487.5/537.5 with 100k events per template) a
function of how much / how long the classifier trains? The low-stat study showed ~0 bias at 3k, but there the
early-stopping validation set and the moment-curve anchor set were carved out of the training data, so their size
scaled with n too. Here only the training data changes:

  training   first n of 300k events per template (stream 7), so the sets are nested
  early stop fixed 20k per template (stream 10)
  anchors    fixed 50k per template (stream 11): the moment curve is measured here
  test       20 pseudo-datasets x 10k events at 400..600 GeV, step 25 (stream 9, the same test stream as before)

One classifier per (n, model), no cross-fitting. Everything except n is identical across the scan for a seed.

    python scripts/trainsize_scan.py run --seed 0 --n 1000 --out outputs/trainsize   # one point
    python scripts/trainsize_scan.py analyze [outputs/trainsize]                     # -> results/trainsize/
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbi_reasoning.moment_curve import MomentCurve, visible_features  # noqa: E402
from sbi_reasoning.physics import generate_events  # noqa: E402

N_MAX = 300000
N_ES, N_ANCHOR = 20000, 50000
TRUTHS = [float(t) for t in np.arange(400.0, 600.0 + 1e-9, 25.0)]
TEST_MID = [437.5, 487.5, 537.5]  # the off-grid test masses used everywhere else
CHUNK, PSEUDO = 10000, 20


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def run(args):
    config = yaml.safe_load((ROOT / "config" / "toy.yaml").read_text())
    physics = config["physics"]
    masses = [float(m) for m in config["data"]["template_masses_gev"]]
    hidden = tuple(int(h) for h in config["model"]["hidden_dims"])
    seed, n = args.seed, args.n
    assert n <= N_MAX

    def simulate(mass, count, stream):
        return generate_events(mass, count, physics, np.random.default_rng([seed, stream, int(round(mass * 10))]))["observables"]

    train = np.concatenate([simulate(m, N_MAX, 7)[:n] for m in masses])
    es = np.concatenate([simulate(m, N_ES, 10) for m in masses])
    anchor = np.concatenate([simulate(m, N_ANCHOR, 11) for m in masses])
    lab = lambda k: np.repeat(np.arange(3, dtype=np.int64), k)  # noqa: E731
    truths = sorted(set(TRUTHS + TEST_MID))
    tests = {t: simulate(t, PSEUDO * CHUNK, 9) for t in truths}
    assert train.shape == (3 * n, 10) and es.shape == (3 * N_ES, 10) and anchor.shape == (3 * N_ANCHOR, 10)
    log(f"seed {seed} n {n}: simulated")

    rows, info = [], {}
    for method, h, s in (("sbi_lin", (), 20), ("sbi_mlp", hidden, 21)):
        mc = MomentCurve(visible_features, masses, 50.0, h).fit_fixed(
            (train,), lab(n), (es,), lab(N_ES), (anchor,), lab(N_ANCHOR), seed=seed * 1000 + s,
            max_steps=args.max_steps, eval_every=args.eval_every, patience=args.patience)
        info[method] = {"training": mc.training_info, "anchors": mc.anchors.tolist(),
                        # E_m[u] on all test events at each truth vs the quadratic the estimator interpolates with
                        "u_mean": {str(t): mc.statistic(obs).tolist() for t, obs in tests.items()},
                        "u_curve": {str(t): mc.curve[np.argmin(np.abs(mc.window - t))].tolist() for t in tests}}
        for t, obs in tests.items():
            for c in range(PSEUDO):
                rows.append({"truth": t, "chunk": c, "method": method,
                             "estimate": mc.estimate(obs[c * CHUNK:(c + 1) * CHUNK])})
        if args.scaled:
            # energy-scaling prior: E_m[u] between templates from the anchor events of the two neighbouring templates,
            # every GeV-valued observable multiplied by m / m_k, blended linearly in m; exact at the templates
            grid = np.arange(masses[0] - 50.0, masses[-1] + 50.0 + 1e-9, 5.0)
            per = {k: anchor[c * N_ANCHOR:(c + 1) * N_ANCHOR] for c, k in enumerate(masses)}
            u_of = lambda k, m: mc.statistic(per[k] * (m / k))  # noqa: E731
            curve = []
            for m in grid:
                lo = max([k for k in masses if k <= m], default=masses[0])
                hi = min([k for k in masses if k >= m], default=masses[-1])
                w = 0.0 if hi == lo else (m - lo) / (hi - lo)
                curve.append((1 - w) * u_of(lo, m) + w * u_of(hi, m) if w > 0 else u_of(lo, m))
            curve = np.array(curve)
            fine = np.stack([np.interp(mc.window, grid, curve[:, j]) for j in range(2)], axis=1)
            info[method]["u_scaled"] = {str(t): [float(np.interp(t, grid, curve[:, j])) for j in range(2)] for t in tests}
            for t, obs in tests.items():
                for c in range(PSEUDO):
                    u = mc.statistic(obs[c * CHUNK:(c + 1) * CHUNK])
                    rows.append({"truth": t, "chunk": c, "method": method + "_scaled",
                                 "estimate": float(mc.window[np.argmin(np.sum((u[None, :] - fine) ** 2, axis=1))])})
        log(f"{method}: {mc.training_info[0]}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"trainsize_s{seed}_n{n}.json").write_text(json.dumps({"seed": seed, "n": n, "rows": rows, "info": info}))
    log("done")


def analyze(src):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "results" / "trainsize"
    out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(p.read_text()) for p in sorted(Path(src).glob("trainsize_s*_n*.json"))]
    sizes, seeds = sorted({d["n"] for d in runs}), sorted({d["seed"] for d in runs})
    summary = []
    methods = [m for m in ("sbi_mlp", "sbi_mlp_scaled", "sbi_lin", "sbi_lin_scaled") if any(r["method"] == m for r in runs[0]["rows"])]
    for method in methods:
        print(f"\n{method}: n | steps | bias at 437.5/487.5/537.5 (mean over seeds, ± seed sd) | max |bias| 400-600 | "
              f"slope (437.5-537.5) | sd per 10k dataset")
        for n in sizes:
            per = []
            for d in (d for d in runs if d["n"] == n):
                e = {}
                for r in d["rows"]:
                    if r["method"] == method:
                        e.setdefault(r["truth"], []).append(r["estimate"])
                mean = {t: float(np.mean(v)) for t, v in e.items()}
                sd = float(np.sqrt(np.mean([np.var(e[t], ddof=1) for t in TEST_MID])))
                slope = float(np.polyfit(TEST_MID, [mean[t] for t in TEST_MID], 1)[0])
                per.append({"seed": d["seed"], "bias": {t: mean[t] - t for t in mean}, "sd": sd, "slope": slope,
                            "steps": d["info"][method.replace("_scaled", "")]["training"][0]["steps"],
                            "val_ce": d["info"][method.replace("_scaled", "")]["training"][0]["best_val_ce"]})
            truths = sorted(per[0]["bias"])
            b = {t: [p["bias"][t] for p in per] for t in truths}
            row = {"method": method, "n": n, "seeds": len(per),
                   "bias": {str(t): float(np.mean(b[t])) for t in truths},
                   "bias_seed_sd": {str(t): float(np.std(b[t], ddof=1)) if len(per) > 1 else None for t in truths},
                   "max_abs_bias_400_600": float(max(abs(np.mean(b[t])) for t in TRUTHS)),
                   "slope": float(np.mean([p["slope"] for p in per])), "sd": float(np.mean([p["sd"] for p in per])),
                   "steps": float(np.mean([p["steps"] for p in per])), "val_ce": float(np.mean([p["val_ce"] for p in per]))}
            summary.append(row)
            print(f"n={n:>6} {row['steps']:5.0f} st  " +
                  " ".join(f"{np.mean(b[t]):+6.2f}±{np.std(b[t], ddof=1) if len(per) > 1 else 0:.2f}" for t in TEST_MID) +
                  f"  max {row['max_abs_bias_400_600']:5.2f}  slope {row['slope']:.3f}  sd {row['sd']:.3f}  val CE {row['val_ce']:.4f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    cmap = plt.get_cmap("viridis")
    for col, method in enumerate(("sbi_mlp", "sbi_lin")):
        ax = axes[col]
        for i, n in enumerate(sizes):
            row = next(r for r in summary if r["method"] == method and r["n"] == n)
            ts = [float(t) for t in row["bias"]]
            err = [row["bias_seed_sd"][t] / np.sqrt(row["seeds"]) if row["bias_seed_sd"][t] else 0 for t in row["bias"]]
            ax.errorbar(ts, list(row["bias"].values()), yerr=err, fmt="o-", ms=3, capsize=2,
                        color=cmap(i / max(1, len(sizes) - 1)), label=f"{n:,} / template")
        for m in (400, 500, 600):
            ax.axvline(m, color="0.85", lw=0.8, zorder=0)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("true parent mass (GeV)")
        ax.set_ylabel("mean estimate − truth (GeV), 10k-event datasets")
        ax.set_title({"sbi_mlp": "SBI MLP", "sbi_lin": "SBI linear"}[method])
    axes[0].legend(fontsize=8, title="training events")
    ax = axes[2]
    for method, color in (("sbi_mlp", "#1f77b4"), ("sbi_lin", "#ff7f0e")):
        rows = [r for r in summary if r["method"] == method]
        ax.plot([r["n"] for r in rows], [r["max_abs_bias_400_600"] for r in rows], "o-", color=color,
                label=f"{method}: max |bias|, 400–600")
        ax.plot([r["n"] for r in rows], [r["sd"] for r in rows], "s--", color=color, label=f"{method}: sd per dataset")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training events per template")
    ax.set_ylabel("GeV")
    ax.legend(fontsize=8)
    ax.set_title("bias vs spread")
    fig.suptitle(f"Training-set-size scan, fixed early-stop (20k) and anchor (50k) sets per template; "
                 f"{len(seeds)} seeds, error bars = seed s.e.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_trainsize.png", dpi=150)
    print(f"\nwrote {out / 'fig_trainsize.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["run", "analyze"])
    p.add_argument("src", nargs="?", default=str(ROOT / "outputs" / "trainsize"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--out", default=str(ROOT / "outputs" / "trainsize"))
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--scaled", action="store_true", help="also estimate with the energy-scaling-prior curve")
    a = p.parse_args()
    run(a) if a.mode == "run" else analyze(a.src)
