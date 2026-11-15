"""Does the reconstructor learn the decay physics from little labeled simulation, and does SBI-DGPO help it?

For one seed, the reward machinery (visible and full moment-curve estimators) is trained once at the full template
size and frozen. Then, for each reconstructor training size n (labeled events per template):

  sft       conditional flow trained by truth regression (flow matching on the true neutrinos) on n events/template,
            early-stopped on a fixed labeled validation set (20k/template, the same for every n), scalers fit on the n
            events only
  sbi_dgpo  that sft, fine-tuned by SBI-DGPO on one unlabeled 10k-event dataset per truth mass (reward = visible-only
            dataset estimate vs full estimate on the reconstruction; no truth used)

Both are scored on the same dataset (transductive, as in reco_inference) against the true neutrinos: reconstructed
parent-mass peak bias and width, neutrino RMSE, W1 to the true-neutrino mass distribution, and the full-estimator bias
(the quantity the reward targets).

    python scripts/reco_lowstat.py --seed 0 --out outputs/reco_lowstat
    python scripts/reco_lowstat.py analyze               # -> results/reco_lowstat/
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from sbi_dgpo import Reward, evaluate, log, mass_condition, reconstruct, train_models  # noqa: E402
from sbi_reasoning.models import ConditionalFlow, Standardizer, sample_flow, train_dgpo  # noqa: E402
from sbi_reasoning.moment_curve import full_features  # noqa: E402
from sbi_reasoning.physics import reconstruct_parent_masses  # noqa: E402

EXTRA = ["m1", "m2", "m_min", "m_max", "E_nu1", "E_nu2", "pT_nu1", "pT_nu2"]  # full_features columns 20..27 (log1p)
HIST = np.linspace(0, 1200, 61)


def diagnose(obs, nu, full_mc):
    """Per-event parent-mass distribution shape, and how the full estimator's statistic u decomposes over features:
    u = mean over events of (scaled features) @ (w_k+1 - w_k), averaged over folds (linear moment curve only)."""
    m = reconstruct_parent_masses(obs[:, :8].reshape(-1, 2, 4), nu.reshape(-1, 2, 3), 0.0).ravel()
    q = np.percentile(m, [2.5, 16, 50, 84, 97.5])
    phi = full_features(obs, nu)
    contrib = np.zeros((2, phi.shape[1]))
    for scaler, weight, _ in full_mc.folds:
        z = scaler.transform(phi).astype(np.float64).mean(0)
        contrib += np.stack([z * (weight[1] - weight[0]), z * (weight[2] - weight[1])]) / len(full_mc.folds)
    return {"mean": float(m.mean()), "sd": float(m.std()), "skew": float(((m - m.mean()) ** 3).mean() / m.std() ** 3),
            "q": q.tolist(), "hist": np.histogram(m, HIST)[0].tolist(),
            "extra_mean": phi[:, 20:28].mean(0).tolist(), "u_contrib": contrib.tolist()}

TRUTHS = [437.5, 487.5, 537.5]


def train_flow_es(flow, cond, target, val_cond, val_target, device, seed, lr=3e-3, wd=1e-4, max_steps=12000,
                  eval_every=100, patience=15):
    """Flow matching by steps, batch min(2048, n/4), validation loss with fixed noise and timesteps, best weights."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    flow.to(device)
    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=wd)
    c, y = torch.from_numpy(cond).to(device), torch.from_numpy(target).to(device)
    vc, vy = torch.from_numpy(val_cond).to(device), torch.from_numpy(val_target).to(device)
    vn = torch.randn(vy.shape, generator=g).to(device)
    vt = torch.rand((len(vy), 1), generator=g).to(device)
    batch = int(min(2048, max(32, len(y) // 4)))
    best, best_state, bad, step = float("inf"), None, 0, 0
    while step < max_steps and bad < patience:
        order = torch.randperm(len(y), generator=g).to(device)
        for s in range(0, len(y) - batch + 1, batch):
            i = order[s:s + batch]
            noise = torch.randn_like(y[i])
            t = torch.rand((len(i), 1), device=device)
            loss = F.mse_loss(flow((1 - t) * y[i] + t * noise, t, c[i]), noise - y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % eval_every == 0:
                flow.eval()
                with torch.no_grad():
                    v = float(np.mean([F.mse_loss(flow((1 - vt[k:k + 8192]) * vy[k:k + 8192] + vt[k:k + 8192] * vn[k:k + 8192],
                                                       vt[k:k + 8192], vc[k:k + 8192]),
                                                  vn[k:k + 8192] - vy[k:k + 8192]).item()
                                       for k in range(0, len(vy), 8192)]))
                flow.train()
                if v < best - 1e-5:
                    best, bad, best_state = v, 0, {k: t_.detach().clone() for k, t_ in flow.state_dict().items()}
                else:
                    bad += 1
            if step >= max_steps or bad >= patience:
                break
    if best_state is not None:  # max_steps < eval_every: keep the final weights
        flow.load_state_dict(best_state)
    return flow.eval(), {"steps": step, "best_val": best, "batch": batch}


def parent_masses(obs, nu):
    return reconstruct_parent_masses(obs[:, :8].reshape(-1, 2, 4), nu.reshape(-1, 2, 3), 0.0)


def train_event_dgpo(policy, reference, obs, cs, ts, target, dgpo, sampling, iterations, device, rng):
    """DGPO with a per-event, label-free reward (the train_truth_dgpo loop with the truth replaced):
    target(m) -> reward for the K candidates' parent masses m of shape (K, batch, 2). Within-event normalised,
    clipped advantages, shared timestep and noise per event, preference loss plus velocity KL."""
    reference = copy.deepcopy(reference).to(device).eval().requires_grad_(False)
    policy.to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=float(dgpo["learning_rate"]))
    batch, group = min(int(dgpo["batch_size"]), len(obs)), int(dgpo["group_size"])
    beta, kl_beta, t_min = float(dgpo["beta"]), float(dgpo["kl_beta"]), float(dgpo["minimum_timestep"])
    cond_all = cs.transform(obs)
    for it in range(iterations):
        index = rng.integers(0, len(obs), size=batch)
        condition = torch.from_numpy(cond_all[index]).to(device).repeat(group, 1)
        with torch.no_grad():
            cand = sample_flow(policy, condition, int(sampling["ode_steps"]), float(sampling["output_clip_sigma"])).view(group, batch, -1)
            raw = ts.inverse(cand.cpu().numpy().reshape(group * batch, -1))
            m = parent_masses(np.tile(obs[index], (group, 1)), raw).reshape(group, batch, 2)
            reward = torch.from_numpy(target(m).astype(np.float32)).to(device)
            adv = ((reward - reward.mean(0)) / (reward.std(0, unbiased=False) + 1e-6)).clamp(-3.0, 3.0)
        flat = cand.reshape(group * batch, -1)
        t = (t_min + (1.0 - t_min) * torch.rand((batch, 1), device=device)).repeat(group, 1)
        noise = torch.randn((batch, flat.shape[1]), device=device).repeat(group, 1)
        noisy = (1.0 - t) * flat + t * noise
        v = policy(noisy, t, condition)
        with torch.no_grad():
            v_ref = reference(noisy, t, condition)
        l_m = ((v - (noise - flat)) ** 2).mean(1).view(group, batch)
        l_r = ((v_ref - (noise - flat)) ** 2).mean(1).view(group, batch)
        loss = -F.logsigmoid(-beta * (adv * (l_m - l_r)).mean(0)).mean() + kl_beta * F.mse_loss(v, v_ref)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), float(dgpo["gradient_clip"]))
        opt.step()
    return policy.eval()


def event_metrics(obs, nu_true, sampler, k=10, n_cov=2000):
    """Per-event, truth-based, not gameable without truth: relative residuals of the six neutrino momentum components
    (divided by that neutrino's true |p|) -> HWHM (from a fine histogram) and sigma68 = (q84 - q16)/2; the same for the
    per-parent reco mass; and 68% coverage of the true components by k sampled reconstructions on n_cov events."""
    nu_hat = sampler(0)
    p = nu_true.reshape(-1, 2, 3)
    rel = ((nu_hat.reshape(-1, 2, 3) - p) / np.linalg.norm(p, axis=-1, keepdims=True)).ravel()

    def widths(x, lim):
        h, e = np.histogram(x, np.linspace(-lim, lim, 401))
        c = 0.5 * (e[1:] + e[:-1])
        above = c[h >= h.max() / 2]
        q16, q84 = np.percentile(x, [16, 84])
        return float((above.max() - above.min()) / 2), float((q84 - q16) / 2), float(np.median(x))
    mt = parent_masses(obs, nu_true).ravel()
    mrel = (parent_masses(obs, nu_hat).ravel() - mt) / mt
    out = dict(zip(["p_hwhm", "p_sigma68", "p_median"], widths(rel, 3.0)))
    out.update(dict(zip(["m_hwhm", "m_sigma68", "m_median"], widths(mrel, 1.5))))
    draws = np.stack([sampler(j + 1)[:n_cov] for j in range(k)])  # (k, n_cov, 6)
    lo, hi = np.percentile(draws, [16, 84], axis=0)
    out["coverage68"] = float(np.mean((nu_true[:n_cov] >= lo) & (nu_true[:n_cov] <= hi)))
    return out


def run(args):
    start = time.time()
    # reward machinery at the full template size; profilers and the pipeline flows are unused here, so 1 epoch each
    s = train_models(SimpleNamespace(seed=args.seed, truths=TRUTHS, n_template=args.n_reward, n_real=args.chunk,
                                     profiler_epochs=1, flow_epochs=1, dgpo_iterations=args.dgpo_iterations,
                                     folds=5, linear_epochs=args.linear_epochs))
    device, masses, simulate = s.device, s.masses, s.simulate
    reward = Reward(s.visible_mc.estimate, s.full_mc.estimate)
    hidden = [int(h) for h in s.config["model"]["hidden_dims"]]
    tdim = int(s.config["model"]["time_embedding_dim"])
    pool = {m: simulate(m, max(args.sizes), 21) for m in masses}
    val = {m: simulate(m, args.n_val, 22) for m in masses}
    data = {t: simulate(t, args.chunk, 23) for t in TRUTHS}
    estimators = {"full_mc": s.full_mc.estimate}
    visible = {t: s.visible_mc.estimate(d["observables"]) for t, d in data.items()}
    log(f"seed {args.seed}: reward machinery ready, visible estimates " +
        ", ".join(f"{t:g}->{v:.1f}" for t, v in visible.items()))

    rows, training, diag = [], {}, {}
    for n in args.sizes:
        obs = np.concatenate([pool[m]["observables"][:n] for m in masses])
        nu = np.concatenate([pool[m]["neutrino_target"][:n] for m in masses])
        assert obs.shape == (3 * n, 10) and nu.shape == (3 * n, 6)
        cs, ts = Standardizer.fit(obs), Standardizer.fit(nu)
        vobs = np.concatenate([val[m]["observables"] for m in masses])
        vnu = np.concatenate([val[m]["neutrino_target"] for m in masses])
        flow = ConditionalFlow(6, 10, hidden, tdim)
        flow, info = train_flow_es(flow, cs.transform(obs), ts.transform(nu), cs.transform(vobs), ts.transform(vnu),
                                   device, args.seed * 1000 + 1, max_steps=args.flow_max_steps)
        training[n] = info
        log(f"n={n}: sft {info} ({time.time() - start:.0f} s)")
        cond_flow = None
        if "cond" in args.arms:  # mass-conditioned flow: true template mass at training, visible SBI estimate at use
            cobs = np.concatenate([mass_condition(pool[m]["observables"][:n], cs, m) for m in masses])
            vcond = np.concatenate([mass_condition(val[m]["observables"], cs, m) for m in masses])
            cond_flow, cinfo = train_flow_es(ConditionalFlow(6, 11, hidden, tdim), cobs, ts.transform(nu), vcond,
                                             ts.transform(vnu), device, args.seed * 1000 + 2, max_steps=args.flow_max_steps)
            training[f"{n}_cond"] = cinfo
        for t, d in data.items():
            obs_t, mhat = d["observables"], visible[t]
            noise = np.random.default_rng([args.seed, 5, int(t * 10)]).standard_normal((args.chunk, 6)).astype(np.float32)
            rng_t = lambda k: np.random.default_rng([args.seed, 31, int(t * 10), k])  # noqa: E731
            policies = {"sft": (flow, None)}
            if "sbi_dgpo" in args.arms:
                policy = copy.deepcopy(flow)
                torch.manual_seed(args.seed * 7919 + int(t * 10))
                train_dgpo(policy, flow, s.visible_profiler, s.full_profiler, {t: d}, cs, ts, s.full_scaler, masses, {},
                           s.dgpo, s.sampling, 8192, device, rng_t(0), estimator=reward)
                policies["sbi_dgpo"] = (policy.eval(), None)
            rewards = {"event_sbi": lambda m: -((m - mhat) ** 2).sum(-1),               # both parents at the SBI mass
                       "event_pair": lambda m: -(m[..., 0] - m[..., 1]) ** 2,             # equal parent masses only, no SBI
                       "event_wrong": lambda m: -((m - (mhat + 50.0)) ** 2).sum(-1)}      # control: SBI mass + 50 GeV
            for k, (name, target) in enumerate(rewards.items()):
                if name in args.arms:
                    torch.manual_seed(args.seed * 7919 + int(t * 10) + k + 1)
                    policies[name] = (train_event_dgpo(copy.deepcopy(flow), flow, obs_t, cs, ts, target, s.dgpo, s.sampling,
                                                       args.event_iterations, device, rng_t(k + 1)), None)
            if cond_flow is not None:
                policies["cond"] = (cond_flow, mhat)
            for name, (pol, mass) in policies.items():
                def sampler(j, pol=pol, mass=mass):
                    z = noise if j == 0 else np.random.default_rng([args.seed, 77, int(t * 10), j]).standard_normal(
                        (args.chunk, 6)).astype(np.float32)
                    return reconstruct(pol, obs_t, cs, ts, s.sampling, z, device, mass=mass)
                nu_hat = sampler(0)
                m = evaluate(obs_t, d["neutrino_target"], nu_hat, t, s.evaluation, estimators)
                rows.append({"seed": args.seed, "n": n, "truth": t, "method": name, "visible_bias": mhat - t,
                             **{k_: v for k_, v in m.items() if not k_.endswith("_hist")},
                             **event_metrics(obs_t, d["neutrino_target"], sampler)})
                if args.diag:
                    diag.setdefault(n, {}).setdefault(t, {})[name] = diagnose(obs_t, nu_hat, s.full_mc)
            log(f"n={n} t={t:g}: " + ", ".join(f"{r['method']} p68 {r['p_sigma68']:.3f} cov {r['coverage68']:.2f}"
                                                  for r in rows[-len(policies):]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"reco_lowstat_s{args.seed}.json").write_text(json.dumps({"seed": args.seed, "args": vars(args), "rows": rows,
                                                                    "training": training, "diag": diag, "wall_s": time.time() - start}))
    log(f"done in {time.time() - start:.0f} s")


def analyze(src):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "results" / Path(src).name  # outputs/<name> -> results/<name>
    out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(p.read_text()) for p in sorted(Path(src).glob("reco_lowstat_s*.json"))]
    rows = [r for d in runs for r in d["rows"]]
    sizes = sorted({r["n"] for r in rows})
    methods = [m for m in ("sft", "sbi_dgpo", "event_sbi", "event_pair", "event_wrong", "cond") if any(r["method"] == m for r in rows)]
    metrics = [("peak_bias", "reco-mass peak bias (GeV)", True), ("resolution", "reco-mass peak width (GeV)", False),
               ("nu_rmse", "neutrino RMSE (GeV)", False), ("w1_mass_vs_true_nu", "W1 to true-ν mass dist. (GeV)", False),
               ("full_mc_bias", "full-estimator bias on reco (GeV)", True)]
    if "p_sigma68" in rows[0]:
        metrics = [("p_sigma68", "ν momentum rel. residual σ68", False), ("p_hwhm", "ν momentum rel. residual HWHM", False),
                   ("coverage68", "68% coverage of true ν (ideal 0.68)", False), ("m_sigma68", "parent-mass rel. residual σ68", False),
                   ("nu_rmse", "neutrino RMSE (GeV)", False)]
    summary = []
    print(f"{len(runs)} seeds x {len(TRUTHS)} truths per point; |bias| metrics are mean of |.|, others mean")
    for n in sizes:
        line = [f"n={n:>6}"]
        for m in methods:
            sel = [r for r in rows if r["n"] == n and r["method"] == m]
            row = {"n": n, "method": m, "points": len(sel)}
            for key, _, absval in metrics:
                v = np.array([abs(r[key]) if absval else r[key] for r in sel])
                row[key] = float(v.mean())
                row[key + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
            # peak response: slope of reco peak vs truth per seed (1 = tracks the mass), and the mean signed offset
            slopes = [np.polyfit(TRUTHS, [next(r["peak"] for r in sel if r["seed"] == s and r["truth"] == t) for t in TRUTHS], 1)[0]
                      for s in sorted({r["seed"] for r in sel})]
            row["peak_slope"], row["peak_offset"] = float(np.mean(slopes)), float(np.mean([r["peak_bias"] for r in sel]))
            summary.append(row)
            line.append(f"{m}: " + " ".join(f"{k}={row[k]:.3f}" for k, _, _ in metrics))
        print("\n   ".join(line))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.6))
    for ax, (key, label, absval) in zip(axes, metrics):
        for m, color in zip(methods, ("#ff7f0e", "#d62728", "#2ca02c", "#9467bd", "0.6", "#1f77b4")):
            pts = [x for x in summary if x["method"] == m]
            ax.errorbar([x["n"] for x in pts], [x[key] for x in pts], yerr=[x[key + "_se"] for x in pts], fmt="o-",
                        color=color, capsize=2, ms=4, label=m)
        ax.set_xscale("log")
        ax.set_xlabel("labeled events per template")
        ax.set_title(("|" + label + "|") if absval else label, fontsize=9)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Reconstructor trained on n labeled events/template; SBI-DGPO on one unlabeled 10k dataset per truth "
                 f"({len(runs)} seeds x 3 truths, error bars = s.e.)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_reco_lowstat.png", dpi=150)
    print(f"wrote {out / 'fig_reco_lowstat.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", nargs="?", default="run", choices=["run", "analyze"])
    p.add_argument("src", nargs="?", default=str(ROOT / "outputs" / "reco_lowstat"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "outputs" / "reco_lowstat"))
    p.add_argument("--sizes", type=lambda v: [int(x) for x in v.split(",")], default=[1000, 3000, 10000, 30000, 100000])
    p.add_argument("--n-reward", type=int, default=100000, help="template events for the frozen reward estimators")
    p.add_argument("--n-val", type=int, default=20000, help="fixed labeled validation events per template")
    p.add_argument("--chunk", type=int, default=10000, help="events in each unlabeled dataset")
    p.add_argument("--dgpo-iterations", type=int, default=None)
    p.add_argument("--linear-epochs", type=int, default=100)
    p.add_argument("--flow-max-steps", type=int, default=12000)
    p.add_argument("--arms", type=lambda v: v.split(","), default=["sbi_dgpo"],
                   help="sbi_dgpo, event_sbi, event_pair, event_wrong, cond (sft always runs)")
    p.add_argument("--event-iterations", type=int, default=1000)
    p.add_argument("--diag", action="store_true", help="save mass-distribution shapes and full-estimator attributions")
    a = p.parse_args()
    run(a) if a.mode == "run" else analyze(a.src)
