"""Upper-bound check for the scoring-rule reward, without DGPO: a 1D summary y = NN(visible) trained directly to
maximise log q(m | y) on simulation with a continuous mass prior, then used as the template-fit variable.

    python scripts/learned_summary.py --seed 0          # ~15 min on a T4

If this y beats MT2 in the template fit (0.87-0.95 GeV) and approaches the matrix-element floor (~0.34), the
scoring-rule target is right and the DGPO optimizer is what failed in score_dgpo. If even this y cannot beat MT2,
the target itself is the problem. Same histogram templates (stream 8) and test datasets (stream 9) as
scripts/reco_inference.py, so the numbers are directly comparable; MT2 is refitted here as the reference.
"""

from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "scripts"))
from reco_inference import TemplateFit, MassPosterior  # noqa: E402
from sbi_dgpo import log  # noqa: E402
from sbi_reasoning.models import Standardizer  # noqa: E402
from sbi_reasoning.physics import generate_events, mt2_massless  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--per-mass", type=int, default=4000)
    a.add_argument("--steps", type=int, default=30000)
    a.add_argument("--batch", type=int, default=4096)
    a.add_argument("--chunk", type=int, default=10000)
    a.add_argument("--pseudo", type=int, default=30)
    a.add_argument("--n-hist-template", type=int, default=100000)
    a.add_argument("--truths", type=lambda v: [float(x) for x in v.split(",")], default=[437.5, 487.5, 537.5])
    a.add_argument("--out", default=str(ROOT / "outputs" / "learned_summary"))
    args = a.parse_args()
    physics = yaml.safe_load((ROOT / "config" / "toy.yaml").read_text())["physics"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = args.seed
    torch.manual_seed(seed)

    def simulate(mass, n, stream):  # identical to sbi_dgpo.train_models.simulate
        return generate_events(mass, n, physics, np.random.default_rng([seed, stream, int(round(mass * 10))]))

    start = time.time()
    grid = np.arange(375.0, 625.0 + 1e-9, 1.0)
    pool = [simulate(float(m), args.per_mass, 20) for m in grid]
    obs = np.concatenate([d["observables"] for d in pool])
    scaler = Standardizer.fit(obs)
    x = torch.from_numpy(scaler.transform(obs)).to(device)
    m = torch.from_numpy(np.repeat(grid, args.per_mass).astype(np.float32)).to(device)
    summary = torch.nn.Sequential(torch.nn.Linear(10, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(),
                                  torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 1)).to(device)
    posterior = MassPosterior().to(device)
    params = list(summary.parameters()) + list(posterior.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(args.steps):
        idx = torch.randint(0, len(x), (args.batch,), device=device)
        y = 500.0 + 100.0 * summary(x[idx])[:, 0]  # in GeV-like units so MassPosterior's scaling applies
        loss = -posterior.log_prob(y, m[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == args.steps - 1:
            log(f"summary {step + 1}/{args.steps} E log q(m|y)={-float(loss):.4f}")
    summary.eval()

    @torch.no_grad()
    def y_of(o):
        t = torch.from_numpy(scaler.transform(o)).to(device)
        return np.concatenate([(500.0 + 100.0 * summary(t[i:i + 65536])[:, 0]).cpu().numpy()
                               for i in range(0, len(t), 65536)])

    hgrid = [float(v) for v in np.arange(400.0, 600.0 + 1e-9, 25.0)]
    hist_templates = {mm: simulate(mm, args.n_hist_template, 8) for mm in hgrid}
    tests = {t: simulate(t, args.pseudo * args.chunk, 9) for t in args.truths}
    variables = {"learned": y_of, "mt2": lambda o: mt2_massless(o, device=str(device))}
    rows = []
    for name, fn in variables.items():
        samples = {mm: fn(d["observables"]) for mm, d in hist_templates.items()}
        lo, hi = np.percentile(np.concatenate(list(samples.values())), [0.05, 99.95])
        bins = np.arange(np.floor(lo) - 5.0, np.ceil(hi) + 5.0 + 1e-9, 5.0 if name == "mt2" else 1.0)
        fit = TemplateFit(samples, bins, device=str(device))
        for t, d in tests.items():
            v = fn(d["observables"])
            for c in range(args.pseudo):
                est, width = fit.fit(v[c * args.chunk:(c + 1) * args.chunk])
                rows.append({"seed": seed, "truth": t, "chunk": c, "variable": name, "estimate": est, "scan_sigma": width})
        log(f"{name}: template fit done ({time.time() - start:.0f} s)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in variables:
        e = [np.array([r["estimate"] for r in rows if r["variable"] == name and r["truth"] == t]) for t in args.truths]
        slope = np.polyfit(args.truths, [v.mean() for v in e], 1)[0]
        sigma = np.sqrt(np.mean([v.var(ddof=1) for v in e])) / slope
        scan = np.mean([r["scan_sigma"] for r in rows if r["variable"] == name])
        log(f"{name}: sigma_corr {sigma:.3f} GeV, slope {slope:.3f}, bias {[round(v.mean() - t, 2) for v, t in zip(e, args.truths)]}, "
            f"mean scan sigma {scan:.3f}")
    (out / f"learned_summary_s{seed}.json").write_text(json.dumps({"args": vars(args), "rows": rows}))


if __name__ == "__main__":
    main()
