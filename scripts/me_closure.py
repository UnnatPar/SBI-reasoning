"""Closure test for the matrix-element likelihood: maximum-likelihood mass on pseudo-datasets.

    python scripts/me_closure.py --truth 487.5 --datasets 40 --n 1000

If the likelihood is right, the MLE is unbiased and its spread over pseudo-datasets equals the Cramér-Rao
floor 1/sqrt(N I) from scripts/me_floor.py (asymptotically). This tests the same quantity the SBI and
template-fit comparisons report: the sd of m_hat over pseudo-datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from me_floor import VisibleLikelihood  # noqa: E402
from sbi_reasoning.physics import generate_events  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--truth", type=float, default=487.5)
    a.add_argument("--datasets", type=int, default=40)
    a.add_argument("--n", type=int, default=1000)
    a.add_argument("--half-width", type=float, default=15.0)
    a.add_argument("--step", type=float, default=1.5)
    a.add_argument("--p-grid", type=int, default=6000)
    a.add_argument("--samples", type=int, default=128)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default=str(ROOT / "outputs" / "me_floor"))
    args = a.parse_args()
    physics = yaml.safe_load((ROOT / "config" / "toy.yaml").read_text())["physics"]
    lik = VisibleLikelihood(physics, args.samples, args.p_grid, seed=args.seed + 1)
    grid = np.arange(args.truth - args.half_width, args.truth + args.half_width + 1e-9, args.step)
    ev = generate_events(args.truth, args.datasets * args.n, physics, np.random.default_rng([args.seed, 51, int(args.truth * 10)]))
    t0 = time.time()
    ll = lik.log_likelihood(lik.prepare(ev["observables"]), list(grid))
    bad = ~np.isfinite(ll).all(1)
    print(f"log-likelihood on {len(grid)} masses for {len(ll)} events in {time.time() - t0:.0f} s; non-finite events: {bad.sum()}")
    ll[bad] = 0.0  # an event with zero likelihood at some grid mass is excluded from every dataset's sum
    est = []
    for d in range(args.datasets):
        total = ll[d * args.n:(d + 1) * args.n].sum(0)
        k = int(np.clip(np.argmax(total), 2, len(grid) - 3))
        c = np.polyfit(grid[k - 2:k + 3], total[k - 2:k + 3], 2)
        est.append(-c[1] / (2 * c[0]))
    est = np.array(est)
    sd, se_sd = est.std(ddof=1), est.std(ddof=1) / np.sqrt(2 * (len(est) - 1))
    print(f"MLE over {args.datasets} datasets of {args.n}: bias {est.mean() - args.truth:+.3f} ± {sd / np.sqrt(len(est)):.3f}, "
          f"sd {sd:.3f} ± {se_sd:.3f} GeV  (scaled to N=10000: {sd * np.sqrt(args.n / 10000):.3f} ± {se_sd * np.sqrt(args.n / 10000):.3f})")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"me_closure_{args.truth:g}_n{args.n}_s{args.seed}.json").write_text(json.dumps(
        {"args": vars(args), "estimates": est.tolist(), "sd": sd, "sd_se": se_sd, "nonfinite_events": int(bad.sum())}))


if __name__ == "__main__":
    main()
