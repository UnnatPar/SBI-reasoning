"""Matrix-element (exact visible-only) likelihood for the toy, and the Cramér-Rao floor on the mass uncertainty.

    python scripts/me_floor.py --events 3000            # Fisher information at the test truths

The toy (config/toy.yaml, physics.generate_events): back-to-back parents of momentum p ~ pi(p) (truncated
double exponential) along a uniform axis n, massless two-body decays isotropic in each parent frame, lepton
momentum scaled by s_i ~ N(1, 0.02) (direction exact), MET = true neutrino pT + N(0, 5^2 I).

Reduction. Lepton directions l_i are measured exactly. For a massless lepton from parent i, the lab energy is
E_i = m^2 / (2 (E_P - P_i . l_i)), with P_1 = p n, P_2 = -p n, E_P = sqrt(p^2 + m^2), and the rest-to-lab
solid-angle Jacobian is (2 E_i / m)^2. Since P_1 + P_2 = 0, the true MET is -(E_1 l_1 + E_2 l_2)_T. Changing
variables from n to (c_1, c_2) = (n.l_1, n.l_2) (density 1 / (2 pi sqrt(D)), D = 1 + 2 g c_1 c_2 - g^2 - c_1^2 -
c_2^2, g = l_1.l_2) and then from c_i to E_i at fixed p, the Jacobians cancel to 2/p per lepton:

    p(x | m)  oc  int dp pi(p) / p^2  int dE_1 dE_2  G(E_1, E_2)  f(c_1(E_1, p, m), c_2(E_2, p, m))

with G the measurement density of (|x_1|, |x_2|, MET) given (E_1, E_2), which does not depend on m.
G is sampled by importance sampling from its Gaussian approximation (common samples for every m), and the
p integral is done on a grid. Factors that do not depend on m are dropped.

Floor: the per-event Fisher information I(m) = E[(d/dm log p(x|m))^2]; for N events, sigma >= 1/sqrt(N I).
Checks printed: mean score at the true mass (must be 0: first Bartlett identity) and E[-d2 log p] vs E[score^2]
(second identity).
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
from sbi_reasoning.physics import generate_events  # noqa: E402

torch.set_default_dtype(torch.float64)


class VisibleLikelihood:
    def __init__(self, physics, samples=128, p_grid=3000, p_max=3000.0, seed=0):
        mom = physics["parent_momentum"]
        self.center, self.scale = float(mom["center_gev"]), float(mom["scale_gev"])
        self.res, self.met_res = float(physics["lepton_relative_resolution"]), float(physics["met_resolution_gev"])
        edges = torch.linspace(0.0, p_max, p_grid + 1)
        self.p = 0.5 * (edges[1:] + edges[:-1])  # midpoints
        self.dp = float(edges[1] - edges[0])
        self.log_prior_p = -torch.abs(self.p - self.center) / self.scale - 2.0 * torch.log(self.p)
        self.samples = samples
        self.gen = torch.Generator().manual_seed(seed)

    def prepare(self, obs):
        """Per event: lepton directions, importance samples of (E1, E2) and their log weights."""
        x = torch.from_numpy(obs.astype(np.float64))
        lep = x[:, :8].reshape(-1, 2, 4)[..., 1:]
        mag = lep.norm(dim=-1)  # measured |x_i|
        u = lep / mag[..., None]  # exact directions
        met = x[:, 8:10]
        # Gaussian approximation of G: y = H E + noise, y = (|x1|, |x2|, MET_x, MET_y)
        n = len(x)
        H = torch.zeros(n, 4, 2)
        H[:, 0, 0] = H[:, 1, 1] = 1.0
        H[:, 2:, :] = -u[..., :2].transpose(1, 2)
        y = torch.cat([mag, met], 1)
        var = torch.cat([(self.res * mag) ** 2, torch.full((n, 2), self.met_res**2)], 1)
        Hw = H / var[..., None]
        cov = torch.linalg.inv(H.transpose(1, 2) @ Hw)
        mean = (cov @ (Hw.transpose(1, 2) @ y[..., None]))[..., 0]
        prop_cov = 4.0 * cov  # proposal sd doubled
        chol = torch.linalg.cholesky(prop_cov)
        z = torch.randn(n, self.samples, 2, generator=self.gen)
        E = mean[:, None] + (chol[:, None] @ z[..., None])[..., 0]  # (n, S, 2)
        logq = (-0.5 * (z**2).sum(-1) - torch.log(torch.diagonal(chol, dim1=1, dim2=2)).sum(-1)[:, None])
        # exact log G(E): |x_i| = s_i E_i, s_i ~ N(1, res); MET ~ N(-(E1 u1 + E2 u2)_T, met_res^2)
        Epos = E.clamp_min(1e-6)
        logG = (-0.5 * ((mag[:, None] / Epos - 1.0) / self.res) ** 2 - torch.log(Epos)).sum(-1)
        met_pred = -(E[..., :1] * u[:, None, 0, :2] + E[..., 1:] * u[:, None, 1, :2])
        logG = logG - 0.5 * ((met[:, None] - met_pred) ** 2).sum(-1) / self.met_res**2
        logG = torch.where((E > 0).all(-1), logG, torch.tensor(-torch.inf))
        logw = logG - logq
        g = (u[:, 0] * u[:, 1]).sum(-1)
        return {"E": E, "logw": logw, "g": g}

    def log_likelihood(self, prep, masses, chunk=64):
        """log p(x | m) up to an m-independent constant, for each event and each mass: (n, len(masses))."""
        out = []
        n = len(prep["g"])
        for s in range(0, n, chunk):
            E, logw, g = (prep[k][s:s + chunk] for k in ("E", "logw", "g"))
            rows = []
            for m in masses:
                EP = torch.sqrt(self.p**2 + m**2)  # (P,)
                c1 = (EP[None, None] - m**2 / (2.0 * E[..., :1])) / self.p[None, None]  # (b, S, P)
                c2 = (m**2 / (2.0 * E[..., 1:]) - EP[None, None]) / self.p[None, None]
                D = 1.0 + 2.0 * g[:, None, None] * c1 * c2 - g[:, None, None] ** 2 - c1**2 - c2**2
                ok = (D > 0) & (c1.abs() < 1) & (c2.abs() < 1)
                logf = torch.where(ok, -0.5 * torch.log(D.clamp_min(1e-300)) - np.log(2 * np.pi), torch.tensor(-torch.inf))
                inner = torch.logsumexp(logf + self.log_prior_p, -1) + np.log(self.dp)  # (b, S)
                rows.append(torch.logsumexp(inner + logw, -1) - np.log(self.samples))
            out.append(torch.stack(rows, -1))
        return torch.cat(out).numpy()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--events", type=int, default=3000)
    a.add_argument("--truths", type=lambda v: [float(t) for t in v.split(",")], default=[437.5, 487.5, 537.5])
    a.add_argument("--delta", type=float, default=1.0)
    a.add_argument("--samples", type=int, default=128)
    a.add_argument("--p-grid", type=int, default=3000)
    a.add_argument("--n", type=int, default=10000, help="dataset size for the quoted floor")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default=str(ROOT / "outputs" / "me_floor"))
    args = a.parse_args()
    physics = yaml.safe_load((ROOT / "config" / "toy.yaml").read_text())["physics"]
    lik = VisibleLikelihood(physics, args.samples, args.p_grid, seed=args.seed)
    result = {"args": vars(args), "truths": {}}
    for t in args.truths:
        t0 = time.time()
        ev = generate_events(t, args.events, physics, np.random.default_rng([args.seed, 50, int(t * 10)]))
        prep = lik.prepare(ev["observables"])
        ll = lik.log_likelihood(prep, [t - args.delta, t, t + args.delta])
        finite = np.isfinite(ll).all(1)
        ll = ll[finite]
        score = (ll[:, 2] - ll[:, 0]) / (2 * args.delta)
        curv = -(ll[:, 2] - 2 * ll[:, 1] + ll[:, 0]) / args.delta**2
        info = float(np.mean(score**2))
        se_info = float(np.std(score**2, ddof=1) / np.sqrt(len(score)))
        floor = 1.0 / np.sqrt(args.n * info)
        # effective sample size of the importance weights
        w = torch.softmax(prep["logw"], -1)
        ess = float((1.0 / (w**2).sum(-1)).median())
        r = {"n_events": int(len(score)), "dropped_nonfinite": int((~finite).sum()),
             "mean_score": float(score.mean()), "mean_score_z": float(score.mean() / (score.std(ddof=1) / np.sqrt(len(score)))),
             "fisher_score2": info, "fisher_score2_se": se_info, "fisher_curvature": float(curv.mean()),
             "fisher_curvature_se": float(curv.std(ddof=1) / np.sqrt(len(curv))),
             f"floor_sigma_N{args.n}": floor,
             f"floor_sigma_N{args.n}_range": [1 / np.sqrt(args.n * (info + 2 * se_info)), 1 / np.sqrt(args.n * max(info - 2 * se_info, 1e-12))],
             "median_ess": ess, "seconds": time.time() - t0}
        result["truths"][t] = r
        print(f"m={t}: I={info:.5f}±{se_info:.5f} (curvature {r['fisher_curvature']:.5f}±{r['fisher_curvature_se']:.5f}) "
              f"floor σ(N={args.n})={floor:.3f} GeV  mean score z={r['mean_score_z']:+.2f}  ESS={ess:.0f}/{args.samples} "
              f"dropped={r['dropped_nonfinite']}  {r['seconds']:.0f}s", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"me_floor_s{args.seed}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
