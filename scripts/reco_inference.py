"""Does neutrino reconstruction add information about the parent mass?

The mass is measured on pseudo-datasets of N events, from the visible particles alone and from the
visible particles plus each method's reconstructed neutrinos, with two inference methods each:

  sbi   moment-curve SBI, trained on 400/500/600 templates (linear classifier and MLP);
        for a reconstruction, the classifier is retrained on reconstructed template events
  hist  binned profile-likelihood template fit: visible = MT2, reconstructed = the per-event mean
        of the two reconstructed parent masses; templates every 25 GeV from 400 to 600, with
        horizontal (quantile) morphing in between and a 1.25 GeV kernel so -2 ln L is smooth in m

The quantity of interest is the spread (sd) of the estimate over pseudo-datasets at a fixed truth
mass: the measurement uncertainty. Every reconstruction is applied to template and test events by
the same procedure at the same dataset size N. For the dataset-adaptive methods (cond_sft and
sbi_dgpo) each N-event chunk is adapted on its own visible events only, so no information from
other events enters a chunk's reconstruction.

Reconstructions: noise (random neutrinos independent of the event: a control that must not beat
visible-only), oracle (true neutrinos), sft, truth_dgpo, cond_sft (mass-conditioned flow at the
chunk's visible estimate), sbi_dgpo (moment-curve SBI-DGPO, unshifted: the retrained classifier
absorbs the offset), sft_ft (control for sbi_dgpo's per-chunk randomness: per chunk, a fresh copy
of the supervised flow fine-tuned with its own flow-matching objective for the same number of steps,
batch size and learning rate as sbi_dgpo, on freshly simulated labeled events from the 400/500/600
templates, so it carries no information about the chunk), score_dgpo (one model, trained once on
simulation and then fixed: DGPO with a proper-scoring-rule reward, see train_score_dgpo).

    python scripts/reco_inference.py --seed 0      # ~1 h on a T4
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from sbi_dgpo import Reward, log, reconstruct, train_models, train_truth_dgpo  # noqa: E402
from sbi_reasoning.models import sample_flow, train_flow  # noqa: E402
from sbi_reasoning.moment_curve import MomentCurve, full_features, visible_features  # noqa: E402
from sbi_reasoning.pipeline import independent_dgpo_seed  # noqa: E402
from sbi_reasoning.physics import mt2_massless, reconstruct_parent_masses  # noqa: E402

RECONSTRUCTIONS = ["noise", "oracle", "sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "sft_ft", "score_dgpo"]
ADAPTIVE = {"cond_sft", "sbi_dgpo", "sft_ft"}  # reconstructions adapted per pseudo-dataset chunk
HIST_BINS = {"visible": np.arange(0.0, 800.0 + 1e-9, 5.0), "reco": np.arange(0.0, 1200.0 + 1e-9, 5.0)}


class TemplateFit:
    """Binned Poisson likelihood in one variable. Template samples at grid masses; between grid
    points the distribution is the quantile interpolation of its two neighbours (Read's horizontal
    morphing), so shifting narrow peaks are interpolated correctly. Each morphed sample is spread by
    a Gaussian kernel of width `kernel_gev`: histogramming the samples directly makes -2 ln L jagged
    in m (samples jump between bins), which inflates the spread and makes the scan width undercover."""

    def __init__(self, samples: dict[float, np.ndarray], bins: np.ndarray, step_gev: float = 0.25,
                 kernel_gev: float = 1.25, device: str = "cpu"):
        grid = np.array(sorted(samples))
        n = min(len(v) for v in samples.values())
        rng = np.random.default_rng(0)
        quantiles = {m: torch.from_numpy(np.sort(rng.choice(samples[m], n, replace=False)).astype(np.float64)).to(device)
                     for m in grid}
        self.scan = np.arange(grid[0], grid[-1] + 1e-9, step_gev)
        self.bins = bins
        edges = torch.from_numpy(bins.astype(np.float64)).to(device)
        log_p = []
        for m in self.scan:
            k = min(np.searchsorted(grid, m, side="right") - 1, len(grid) - 2)
            w = (m - grid[k]) / (grid[k + 1] - grid[k])
            values = (1.0 - w) * quantiles[grid[k]] + w * quantiles[grid[k + 1]]
            cdf = torch.special.ndtr((edges[None, :] - values[:, None]) / kernel_gev).sum(0)
            counts = (cdf[1:] - cdf[:-1]).cpu().numpy() + 0.5
            log_p.append(np.log(counts / counts.sum()))
        self.log_p = np.array(log_p)

    def fit(self, values: np.ndarray) -> tuple[float, float]:
        """Best-fit mass and the half-width of the Delta(-2 ln L) = 1 interval."""
        nll = -2.0 * self.log_p @ np.histogram(values, bins=self.bins)[0]
        nll -= nll.min()
        inside = self.scan[nll <= 1.0]
        return float(self.scan[np.argmin(nll)]), float(0.5 * (inside.max() - inside.min()))


class MassPosterior(torch.nn.Module):
    """q(m | y): a Gaussian in m whose mean and width are an MLP of y, the per-event reconstructed mass."""

    def __init__(self, hidden=64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.SiLU(), torch.nn.Linear(hidden, 2))

    def log_prob(self, y, m):
        """y, m in GeV, same shape; log density of m (in units of 100 GeV)."""
        out = self.net(((y - 500.0) / 100.0).clamp(-5.0, 5.0)[..., None])
        mu, log_s = out[..., 0], out[..., 1].clamp(-6.0, 2.0)
        return -0.5 * (((m - 500.0) / 100.0 - mu) / log_s.exp()) ** 2 - log_s


def mean_mass_torch(obs, nu):
    """Per-event mean of the two reconstructed lepton+neutrino masses; obs (..., 10), nu (..., 6), GeV."""
    lep = obs[..., :8].reshape(*obs.shape[:-1], 2, 4)
    nu = nu.reshape(*nu.shape[:-1], 2, 3)
    energy = lep[..., 0] + nu.norm(dim=-1)
    mass2 = energy**2 - ((lep[..., 1:] + nu) ** 2).sum(-1)
    return mass2.clamp_min(0.0).sqrt().mean(-1)


def train_score_dgpo(policy, reference, simulate, condition_scaler, target_scaler, dgpo, sampling, iterations,
                     device, rng, mass_range=(375.0, 625.0), mass_step=1.0, per_mass=4000, warmup=300):
    """DGPO on simulation with a proper scoring rule: per event, reward = log q(m_true | y) for each of the K
    candidate reconstructions, y = mean reconstructed lepton+neutrino mass and q a Gaussian posterior fitted
    online to the policy's own (y, m) pairs. Maximising E log q(m | y) maximises the mutual information between
    y and m, which over a smooth mass prior is E[0.5 log I_y(m)] + const (Clarke-Barron): it rewards a sharp
    AND calibrated 1D variable for the template fit, and cannot be won by a narrow but misplaced peak.
    Masses are drawn from a continuous grid; truth is used only here, on simulation; the policy is then fixed."""
    grid = np.arange(mass_range[0], mass_range[1] + 1e-9, mass_step)
    pool = [simulate(float(m), per_mass, 20) for m in grid]
    obs_raw = np.concatenate([d["observables"] for d in pool])
    m_true = np.repeat(grid, per_mass).astype(np.float32)
    conditions = condition_scaler.transform(obs_raw)
    t_mean = torch.from_numpy(target_scaler.mean).to(device)
    t_scale = torch.from_numpy(target_scaler.scale).to(device)
    reference = copy.deepcopy(reference).to(device).eval().requires_grad_(False)
    policy.to(device)
    posterior = MassPosterior().to(device)
    opt_q = torch.optim.Adam(posterior.parameters(), lr=1e-3)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=float(dgpo["learning_rate"]))
    batch, group = int(dgpo["batch_size"]), int(dgpo["group_size"])
    beta, kl_beta, t_min = float(dgpo["beta"]), float(dgpo["kl_beta"]), float(dgpo["minimum_timestep"])
    for iteration in range(-warmup, iterations):
        index = rng.integers(0, len(conditions), size=batch)
        condition = torch.from_numpy(conditions[index]).to(device).repeat(group, 1)
        obs = torch.from_numpy(obs_raw[index]).to(device)
        m = torch.from_numpy(m_true[index]).to(device)
        with torch.no_grad():
            candidates = sample_flow(policy, condition, int(sampling["ode_steps"]),
                                     float(sampling["output_clip_sigma"])).view(group, batch, -1)
            y = mean_mass_torch(obs[None].expand(group, -1, -1), candidates * t_scale + t_mean)
        q_loss = -posterior.log_prob(y, m[None].expand_as(y)).mean()  # q tracks the current policy
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        opt_q.step()
        if iteration < 0:
            continue
        with torch.no_grad():
            reward = posterior.log_prob(y, m[None].expand_as(y))
            advantage = ((reward - reward.mean(0)) / (reward.std(0, unbiased=False) + 1e-6)).clamp(-3.0, 3.0)
        policy.train()
        flat = candidates.reshape(group * batch, -1)
        t = (t_min + (1.0 - t_min) * torch.rand((batch, 1), device=device)).repeat(group, 1)
        noise = torch.randn((batch, flat.shape[1]), device=device).repeat(group, 1)
        noisy = (1.0 - t) * flat + t * noise
        velocity = policy(noisy, t, condition)
        with torch.no_grad():
            reference_velocity = reference(noisy, t, condition)
        loss_model = ((velocity - (noise - flat)) ** 2).mean(1).view(group, batch)
        loss_reference = ((reference_velocity - (noise - flat)) ** 2).mean(1).view(group, batch)
        preference = -F.logsigmoid(-beta * (advantage * (loss_model - loss_reference)).mean(0)).mean()
        loss = preference + kl_beta * F.mse_loss(velocity, reference_velocity)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), float(dgpo["gradient_clip"]))
        optimizer.step()
        if iteration % 200 == 0 or iteration == iterations - 1:
            log(f"score-dgpo {iteration + 1}/{iterations} E log q(m|y)={float(reward.mean()):.4f} "
                f"(q loss {float(q_loss):.4f})")
    return policy.eval()


def run(args):
    start = time.time()
    s = train_models(args)
    device, seed, masses, simulate = s.device, s.seed, s.masses, s.simulate
    chunk = args.chunk

    truth_policy = copy.deepcopy(s.flow)
    train_truth_dgpo(truth_policy, s.flow, s.condition_scaler.transform(s.train["observables"]),
                     s.target_scaler.transform(s.train["neutrino_target"]), s.dgpo, s.sampling,
                     s.dgpo["iterations"], device, np.random.default_rng([seed, 99]))
    reward = Reward(s.visible_mc.estimate, s.full_mc.estimate)
    score_policy = None
    if "score_dgpo" in args.sources:
        score_policy = train_score_dgpo(copy.deepcopy(s.flow), s.flow, simulate, s.condition_scaler, s.target_scaler,
                                        s.dgpo, s.sampling, args.score_iterations, device,
                                        np.random.default_rng([seed, 21]), per_mass=args.score_per_mass)
    # sft_ft: flow matching at sbi_dgpo's step count, batch size and learning rate
    ft_batch = int(s.dgpo["batch_size"])
    ft_config = {"flow_learning_rate": float(s.dgpo["learning_rate"]), "weight_decay": 1e-4,
                 "batch_size": ft_batch, "flow_epochs": max(1, round(int(s.dgpo["iterations"]) * ft_batch / chunk))}

    def supervised_finetune(key, c):
        """A fresh copy of the supervised flow, fine-tuned on new labeled template simulation."""
        stream = 100000 + 100 * key + c
        sim = [simulate(m, -(-chunk // len(masses)), stream) for m in masses]
        obs = np.concatenate([d["observables"] for d in sim])
        nu = np.concatenate([d["neutrino_target"] for d in sim])
        torch.manual_seed(independent_dgpo_seed(seed * 1000 + key, c))
        policy = copy.deepcopy(s.flow)
        train_flow(policy, s.condition_scaler.transform(obs), s.target_scaler.transform(nu), ft_config, device,
                   np.random.default_rng([seed, 12, key, c]))
        return policy.eval()

    def reconstruct_dataset(name, events, key):
        """Reconstruct `events` chunk by chunk; adaptive methods see one chunk at a time."""
        obs, n = events["observables"], len(events["observables"])
        size = chunk if n % chunk == 0 else n  # fixed flows: chunking is irrelevant, so one chunk of n is fine
        assert size == chunk or name not in ADAPTIVE, (name, n, chunk)
        if name == "oracle":
            return events["neutrino_target"]
        if name == "noise":
            z = np.random.default_rng([seed, 11, key]).standard_normal((n, 6)).astype(np.float32)
            return s.target_scaler.inverse(z)
        out = []
        for c in range(n // size):
            part = {k: v[c * size:(c + 1) * size] for k, v in events.items()}
            noise = np.random.default_rng([seed, 10, key, c]).standard_normal((size, 6)).astype(np.float32)
            mass = None
            if name in ("sft", "truth_dgpo", "score_dgpo"):
                flow = {"sft": s.flow, "truth_dgpo": truth_policy, "score_dgpo": score_policy}[name]
            elif name == "cond_sft":
                flow, mass = s.cond_flow, s.visible_mc.estimate(part["observables"])
            elif name == "sft_ft":
                flow = supervised_finetune(key, c)
            else:
                flow = s.sbi_dgpo(reward, part, 0.0, independent_dgpo_seed(seed * 1000 + key + 7919 * args.dgpo_replica, c))
            out.append(reconstruct(flow, part["observables"], s.condition_scaler, s.target_scaler, s.sampling,
                                   noise, device, mass=mass))
        return np.concatenate(out)

    def mean_mass(obs, nu):
        return reconstruct_parent_masses(obs[:, :8].reshape(-1, 2, 4), nu.reshape(-1, 2, 3), 0.0).mean(1)

    mt2 = lambda obs: mt2_massless(obs, device=str(device))  # noqa: E731
    grid = [float(m) for m in np.arange(400.0, 600.0 + 1e-9, args.hist_step)]
    sbi_templates = {m: simulate(m, args.n_sbi_template, 7) for m in masses}
    hist_templates = {} if args.skip_hist else {m: simulate(m, args.n_hist_template, 8) for m in grid}
    tests = {t: simulate(t, args.pseudo * chunk, 9) for t in args.truths}
    labels = np.concatenate([np.full(args.n_sbi_template, c, dtype=np.int64) for c in range(3)])
    groups = np.arange(len(labels)) // chunk  # one group per adapted chunk: cross-fit by chunk
    if args.n_sbi_template < args.folds * chunk:  # too few chunks per template to group; only fixed flows allowed
        assert not ADAPTIVE & set(args.sources), "adaptive sources need >= folds x chunk SBI template events"
        groups = None
    early = (dict(max_steps=args.es_max_steps, eval_every=args.es_eval_every, patience=args.es_patience,
                  val_fraction=0.2) if args.early_stop else None)
    sbi_obs = np.concatenate([sbi_templates[m]["observables"] for m in masses])
    log(f"simulated SBI templates {args.n_sbi_template}, histogram templates "
        f"{'skipped' if args.skip_hist else f'{args.n_hist_template} at {len(grid)} masses'}, "
        f"{args.pseudo} x {chunk} test events at {args.truths}")

    # visible-only inference
    estimators, fits, test_inputs, closure = {}, {}, {}, {}
    estimators[("visible", "sbi_lin")] = MomentCurve(visible_features, masses, 50.0).fit(
        (sbi_obs,), labels, args.folds, args.linear_epochs, device, seed + 20, groups, early)
    estimators[("visible", "sbi_mlp")] = MomentCurve(visible_features, masses, 50.0, s.hidden).fit(
        (sbi_obs,), labels, args.folds, args.mlp_epochs, device, seed + 21, groups, early)
    if args.visible_raw:
        raw_obs = lambda o: np.asarray(o, dtype=np.float32)  # noqa: E731
        estimators[("visible_raw", "sbi_lin")] = MomentCurve(raw_obs, masses, 50.0).fit(
            (sbi_obs,), labels, args.folds, args.linear_epochs, device, seed + 22, groups, early)
        estimators[("visible_raw", "sbi_mlp")] = MomentCurve(raw_obs, masses, 50.0, s.hidden).fit(
            (sbi_obs,), labels, args.folds, args.mlp_epochs, device, seed + 23, groups, early)
        for t, d in tests.items():
            test_inputs[("visible_raw", t)] = ((d["observables"],), None)
    raw = {}  # the 1D template-fit variables, saved so the fit can be redone offline
    for m, d in hist_templates.items():
        raw[f"visible_template_{m:g}"] = mt2(d["observables"])
    if not args.skip_hist:
        fits["visible"] = TemplateFit({m: raw[f"visible_template_{m:g}"] for m in grid}, HIST_BINS["visible"],
                                      device=str(device))
    for t, d in tests.items():
        raw[f"visible_test_{t:g}"] = mt2(d["observables"])
        test_inputs[("visible", t)] = ((d["observables"],), None if args.skip_hist else raw[f"visible_test_{t:g}"])
    log("visible-only estimators ready")

    # inference on each reconstruction, retrained on reconstructed template events
    for r, name in enumerate(RECONSTRUCTIONS):  # r fixes each source's seeds, whichever sources run
        if name not in args.sources:
            continue
        nu = np.concatenate([reconstruct_dataset(name, sbi_templates[m], 100 + 10 * r + i)
                             for i, m in enumerate(masses)])
        estimators[(name, "sbi_lin")] = MomentCurve(full_features, masses, 50.0).fit(
            (sbi_obs, nu), labels, args.folds, args.linear_epochs, device, seed + 30 + r, groups, early)
        estimators[(name, "sbi_mlp")] = MomentCurve(full_features, masses, 50.0, s.hidden).fit(
            (sbi_obs, nu), labels, args.folds, args.mlp_epochs, device, seed + 40 + r, groups, early)
        for i, (m, d) in enumerate(hist_templates.items()):
            raw[f"{name}_template_{m:g}"] = mean_mass(d["observables"], reconstruct_dataset(name, d, 300 + 50 * r + i))
        if not args.skip_hist:
            fits[name] = TemplateFit({m: raw[f"{name}_template_{m:g}"] for m in grid}, HIST_BINS["reco"],
                                     device=str(device))
        for i, (t, d) in enumerate(tests.items()):
            nu_t = reconstruct_dataset(name, d, 600 + 50 * r + i)
            raw[f"{name}_test_{t:g}"] = mean_mass(d["observables"], nu_t)
            test_inputs[(name, t)] = ((d["observables"], nu_t), None if args.skip_hist else raw[f"{name}_test_{t:g}"])
        log(f"{name}: estimators trained and test sets reconstructed ({time.time() - start:.0f} s)")

    rows = []
    for (source, t), (inputs, hist_values) in test_inputs.items():
        for c in range(args.pseudo):
            sl = slice(c * chunk, (c + 1) * chunk)
            part = tuple(x[sl] for x in inputs)
            for method in ("sbi_lin", "sbi_mlp"):
                rows.append({"seed": seed, "truth": t, "chunk": c, "source": source, "method": method,
                             "estimate": estimators[(source, method)].estimate(*part)})
            if hist_values is None:
                continue
            estimate, width = fits[source].fit(hist_values[sl])
            rows.append({"seed": seed, "truth": t, "chunk": c, "source": source, "method": "hist",
                         "estimate": estimate, "scan_sigma": width})
    for key, est in estimators.items():
        closure["/".join(key)] = est.anchors.tolist()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    training = {"/".join(k): getattr(e, "training_info", []) for k, e in estimators.items()}
    result = {"seed": seed, "args": vars(args), "rows": rows, "anchors": closure, "training": training,
              "wall_s": time.time() - start}
    tag = f"s{seed}" + (f"_r{args.dgpo_replica}" if args.dgpo_replica else "") + (f"_n{args.n_sbi_template}" if args.tag_n else "")
    (out / f"reco_inference_{tag}.json").write_text(json.dumps(result))
    np.savez_compressed(out / f"reco_inference_raw_{tag}.npz", **{k: v.astype(np.float32) for k, v in raw.items()})
    summarize(rows)
    log(f"wrote {out / f'reco_inference_{tag}.json'} in {result['wall_s']:.0f} s")


def summarize(rows):
    import collections
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["source"], r["method"], r["truth"])].append(r["estimate"])
    print(f"{'source':12} {'method':8} " + "  ".join(f"{'bias/sd @' + format(t, 'g'):>18}"
                                                    for t in sorted({r['truth'] for r in rows})))
    for source in ["visible", "visible_raw"] + RECONSTRUCTIONS:
        for method in ("sbi_lin", "sbi_mlp", "hist"):
            cells = [f"{np.mean(v) - t:+8.2f} / {np.std(v, ddof=1):6.2f}"
                     for (so, me, t), v in sorted(groups.items()) if so == source and me == method]
            if cells:
                print(f"{source:12} {method:8} " + "  ".join(f"{c:>18}" for c in cells))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT.parent / "outputs" / "reco_inference"))
    p.add_argument("--truths", type=lambda v: [float(x) for x in v.split(",")], default=[437.5, 487.5, 537.5],
                   help="test masses, off the template and histogram grids")
    p.add_argument("--chunk", type=int, default=10000, help="events per pseudo-dataset N")
    p.add_argument("--pseudo", type=int, default=30, help="pseudo-datasets per truth mass")
    p.add_argument("--n-sbi-template", type=int, default=100000, help="reconstructed events per SBI template")
    p.add_argument("--n-hist-template", type=int, default=100000, help="events per histogram template")
    p.add_argument("--hist-step", type=float, default=25.0)
    p.add_argument("--mlp-epochs", type=int, default=20)
    p.add_argument("--score-iterations", type=int, default=4000, help="score_dgpo policy updates")
    p.add_argument("--score-per-mass", type=int, default=4000, help="score_dgpo simulation per 1 GeV mass step")
    p.add_argument("--dgpo-replica", type=int, default=0,
                   help="re-seeds only sbi_dgpo's per-chunk fine-tune (0 = the original seeds); averaging replicas "
                        "separates fine-tune seed noise from the data-dependent part")
    p.add_argument("--sources", type=lambda v: v.split(","), default=RECONSTRUCTIONS,
                   help="comma-separated reconstructions to run (visible-only always runs)")
    # training settings, passed through to sbi_dgpo.train_models
    p.add_argument("--n-template", type=int, default=None)
    p.add_argument("--n-real", type=int, default=None)
    p.add_argument("--profiler-epochs", type=int, default=None)
    p.add_argument("--flow-epochs", type=int, default=None)
    p.add_argument("--dgpo-iterations", type=int, default=None)
    p.add_argument("--linear-epochs", type=int, default=100)
    p.add_argument("--folds", type=int, default=5)
    # low-statistics study (results/lowstat/DESIGN.md)
    p.add_argument("--skip-hist", action="store_true", help="no histogram templates or template fits")
    p.add_argument("--visible-raw", action="store_true", help="add an SBI arm on the 10 raw observables only")
    p.add_argument("--early-stop", action="store_true", help="train every classifier by early stopping")
    p.add_argument("--es-max-steps", type=int, default=6000)
    p.add_argument("--es-eval-every", type=int, default=25)
    p.add_argument("--es-patience", type=int, default=20)
    p.add_argument("--tag-n", action="store_true", help="append _n<n_sbi_template> to output names")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
