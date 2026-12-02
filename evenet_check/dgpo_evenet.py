"""DGPO fine-tuning of EveNet's neutrino head with a per-event, label-free mass reward.

    python dgpo_evenet.py config.yaml ckpt_in ckpt_out --iterations 600

Runs inside the authors' image with cwd = TT2L-QC-Study and PYTHONPATH containing EveNet-Full.

- Model: EveNetEngine built from the config, weights from ckpt_in (EMA weights, which prediction uses).
- Unlabeled data: the TT2L validation files (platform.data_parquet_dir), skipping the first `skip` events (the
  fine-tune's early-stopping events). Truth neutrinos are never read; only their padding mask (always 2 valid).
- Candidates: K neutrino sets per event from the model's own DDIM sampler (same update rule as
  evenet/utilities/diffusion_sampler.py, `steps` steps), in normalised feature space.
- Reward per event and candidate, label free: -sum log(1 + ((m - M)/s)^2) over both W (lepton + nu; nu1 with l+,
  nu2 with l-, as in TT2L-QC-Study) with M = 80.4, s = 3 GeV, and both tops (W + the b-jet from the model's own
  predicted pairing) with M = 172.5, s = 15 GeV. Events failing the analysis preselection get zero advantage.
  Optional momentum terms (off by default, 2026-11-18): --w-met adds -w log(1 + |pT(nu1+nu2) - MET|^2 / s_met^2)
  (MET = expm1(conditions[0]), phi = conditions[1]; s_met = 18 GeV = true-nu per-component MET sigma68 on val);
  --w-pttt adds -w log(1 + pT(t+tbar)^2 / s_pttt^2) (s_pttt = 50 GeV ~ true-nu median pT_tt, ISR recoil).
- Loss (as scripts/sbi_dgpo.py train_truth_dgpo, adapted to v-prediction): within-event normalised, clipped advantages;
  one timestep and noise per event shared by its K candidates; DGPO preference loss on (policy - reference) denoising
  errors plus beta_kl * ||v_policy - v_reference||^2.
- SBI reward (--cls, 2026-11-23; SBI_reasoning.pdf Sec. 5): r_i = sum_alpha P_A(alpha) log C_B(alpha | X_i, nu_hat_i),
  C_B and the dataset-level P_A (--pa, from sbi_cls.dataset_posterior on the unlabeled target) replace the mass reward.
  Events without l+, l- and two b candidates get zero advantage. The mass terms are still logged as diagnostics.
- Trainable: TruthGeneration and InvisibleInputProjector only, so pairing (PET body + assignment head) is unchanged.
- Output: a copy of ckpt_in with state_dict and ema_state_dict replaced, loadable by scripts/predict.py.
"""

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import ray
import torch
import torch.nn.functional as F

from evenet.control.global_config import global_config
from evenet.network.metrics.assignment import predict as assignment_predict
from evenet.utilities.diffusion_sampler import get_logsnr_alpha_sigma
from evenet.utilities.tool import safe_load_state
from scripts.engine import EveNetEngine
from scripts.shared import make_process_fn, register_dataset

M_W, S_W, M_T, S_T = 80.4, 3.0, 172.5, 15.0
COND_KEYS = ("x", "x_mask", "conditions", "conditions_mask", "classification")


def log(msg, t0=[time.time()]):
    print(f"[dgpo {time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def p4_obj(x):
    """Raw point-cloud features [log1p E, log1p pT, eta, phi, btag, isLepton, charge] -> (E, px, py, pz)."""
    e, pt, eta, phi = torch.expm1(x[..., 0]), torch.expm1(x[..., 1]), x[..., 2], x[..., 3]
    return torch.stack([e, pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)], -1)


def p4_nu(raw):
    """Denormalised neutrino features [log_pt, eta, phi] -> massless (E, px, py, pz)."""
    pt, eta, phi = torch.expm1(raw[..., 0]).clamp_min(0), raw[..., 1], raw[..., 2]
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    return torch.stack([torch.sqrt(px ** 2 + py ** 2 + pz ** 2), px, py, pz], -1)


def mass(p):
    return torch.sqrt((p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)).clamp_min(0))


def event_objects(batch, assign):
    """Leptons by charge and the b-jet of each top from the predicted pairing. assign: [t1 (B,2), t2 (B,2)] indices of
    (b, l+) and (b, l-). Returns l+, l-, b1, b2 four-vectors (B, 4) and the preselection mask (B,)."""
    x, m = batch["x"], batch["x_mask"].bool()
    s = (x * m[..., None]).sum(1)
    sel = (s[:, 4].round() == 2) & (s[:, 5].round() == 2) & (s[:, 6].round() == 0)
    n = torch.arange(len(x), device=x.device)
    out = {}
    for g, (lname, bname) in enumerate((("lp", "b1"), ("lm", "b2"))):
        cand = x[n[:, None], assign[g]]  # (B, 2, 7)
        for name, feat in ((bname, 4), (lname, 5)):
            hit = cand[:, :, feat] > 0.5
            sel &= hit.any(1)
            out[name] = p4_obj(cand[n, hit.float().argmax(1)])
    met = torch.expm1(batch["conditions"][:, 0])
    met_xy = torch.stack([met * torch.cos(batch["conditions"][:, 1]), met * torch.sin(batch["conditions"][:, 1])], -1)
    return out["lp"], out["lm"], out["b1"], out["b2"], sel, met_xy


def reward(nu_raw, objs, w_met=0.0, s_met=18.0, w_pttt=0.0, s_pttt=50.0):
    """nu_raw (K, B, 2, 3) denormalised; objs from event_objects. -> (K, B) reward, mW, mt (K, B, 2), and momentum
    diagnostics (K, B): |pT(nu sum) - MET|, pT(t + tbar), |dphi(t, tbar)|."""
    lp, lm, b1, b2, _, met_xy = objs
    nu = p4_nu(nu_raw)
    w1, w2 = lp[None] + nu[:, :, 0], lm[None] + nu[:, :, 1]
    t1, t2 = w1 + b1[None], w2 + b2[None]
    mw = torch.stack([mass(w1), mass(w2)], -1)
    mt = torch.stack([mass(t1), mass(t2)], -1)
    r = -(torch.log1p(((mw - M_W) / S_W) ** 2).sum(-1) + torch.log1p(((mt - M_T) / S_T) ** 2).sum(-1))
    met_res = torch.linalg.norm((nu[:, :, 0] + nu[:, :, 1])[..., 1:3] - met_xy[None], dim=-1)
    tt = t1 + t2
    pttt = torch.hypot(tt[..., 1], tt[..., 2])
    dphi = torch.remainder(torch.atan2(t1[..., 2], t1[..., 1]) - torch.atan2(t2[..., 2], t2[..., 1]) + math.pi,
                           2 * math.pi) - math.pi
    if w_met:
        r = r - w_met * torch.log1p((met_res / s_met) ** 2)
    if w_pttt:
        r = r - w_pttt * torch.log1p((pttt / s_pttt) ** 2)
    return r, mw, mt, {"met_res": met_res, "pttt": pttt, "dphi": dphi.abs()}


def v_pred(model, xt, cond, t, mask):
    return model.predict_diffusion_vector(noise_x=xt, cond_x=cond, time=t, mode="neutrino", noise_mask=mask)


@torch.no_grad()
def sample(model, cond, mask, shape, steps):
    """The authors' DDIM update (diffusion_sampler.DDIMSampler.sample, eta=1), returning the normalised x0."""
    b = shape[0]
    cs = (b, 1, 1)
    x = torch.randn(shape, device=mask.device) * mask
    for s in range(steps, 0, -1):
        t = torch.full((b,), s / steps, device=mask.device)
        _, a, sg = get_logsnr_alpha_sigma(t, shape=cs)
        _, a_, sg_ = get_logsnr_alpha_sigma(torch.full((b,), (s - 1) / steps, device=mask.device), shape=cs)
        v = v_pred(model, x, cond, t, mask)
        eps = v * a + x * sg
        x0 = (x - sg * eps) / a
        x = (a_ * x0 + sg_ * eps) * mask
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("ckpt_in")
    p.add_argument("ckpt_out")
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=10.0)
    p.add_argument("--kl", type=float, default=0.01)
    p.add_argument("--t-min", type=float, default=0.3)
    p.add_argument("--skip", type=int, default=20000)
    p.add_argument("--log", default=None)
    p.add_argument("--w-met", type=float, default=0.0)
    p.add_argument("--s-met", type=float, default=18.0)
    p.add_argument("--w-pttt", type=float, default=0.0)
    p.add_argument("--s-pttt", type=float, default=50.0)
    p.add_argument("--cls", default=None, help="sbi_cls.py classifier file: use the SBI reward")
    p.add_argument("--pa", default=None, help="comma-separated P_A over (-1, 0, +1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=0, help="also save to runs/<tag>_it<N>/ every N iterations (predict-able tags)")
    a = p.parse_args()
    log(f"dgpo_evenet v4 (raw weights, partial save, momentum terms) w_met={a.w_met} s_met={a.s_met} "
        f"w_pttt={a.w_pttt} s_pttt={a.s_pttt}")
    torch.manual_seed(a.seed)
    global_config.load_yaml(a.config)
    ray.init(num_cpus=8)
    base = Path(global_config.platform.data_parquet_dir)
    files = sorted(map(str, base.glob("*.parquet")))
    ds, n_events = register_dataset(files, make_process_fn(base), global_config.platform, dataset_limit=1.0)
    log(f"unlabeled pool: {n_events} events in {len(files)} files, skipping the first {a.skip}")

    dev = torch.device("cuda")
    if a.cls:
        import sbi_cls
        C_B = sbi_cls.load(a.cls, dev)["B"].requires_grad_(False)
        PA = torch.tensor([float(v) for v in a.pa.split(",")], device=dev)
        assert PA.shape == (3,) and abs(float(PA.sum()) - 1) < 1e-4, PA
        log(f"SBI reward: P_A = {PA.tolist()}")
    ckpt = torch.load(a.ckpt_in, map_location=dev, weights_only=False)

    def build():  # the model cannot be deep-copied (dict_keys attributes), so the reference is built the same way
        eng = EveNetEngine(global_config=global_config, world_size=1, total_events=n_events)
        eng.to(dev)
        eng.configure_model()
        mdl = eng.model.to(dev)
        # scripts/predict.py ends up using the raw state_dict (checked: a 0-iteration save reproduces its output),
        # not ema_state_dict, so DGPO starts from the raw weights
        safe_load_state(mdl, ckpt["state_dict"], verbose=False)
        return eng, mdl
    engine, model = build()
    _, ref_model = build()
    ref_model.eval().requires_grad_(False)
    for prm in model.parameters():
        prm.requires_grad_(False)
    trainable = list(model.TruthGeneration.parameters()) + list(model.InvisibleInputProjector.parameters())
    for prm in trainable:
        prm.requires_grad_(True)
    log(f"trainable params: {sum(q.numel() for q in trainable)} of {sum(q.numel() for q in model.parameters())}")
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    ass_args = engine.ass_args
    proc = global_config.event_info.process_names[0]
    hist = []

    seen, it = 0, 0
    K = a.group
    while it < a.iterations:
        for raw in ds.iter_torch_batches(batch_size=a.batch, prefetch_batches=2):
            if seen < a.skip:
                seen += len(raw["x"])
                continue
            if it >= a.iterations:
                break
            batch = {k: v.to(dev) for k, v in raw.items() if torch.is_tensor(v)}
            B = len(batch["x"])
            mask = batch["x_invisible_mask"].unsqueeze(-1).float()  # (B, 2, 1)
            shape = batch["x_invisible"].shape  # values never used
            with torch.no_grad():
                out = model.shared_step(batch=batch, batch_size=B, train_parameters=None)
                pred = assignment_predict(assignments=out["assignments"][proc], detections=out["detections"][proc],
                                          product_symbolic_groups=ass_args["step"]["product_symbolic_groups"][proc],
                                          event_permutations=ass_args["step"]["event_permutations"][proc])
                assign = [(g if torch.is_tensor(g) else torch.as_tensor(np.asarray(g))).to(dev).long()
                          for g in pred["best_indices"]]
                objs = event_objects(batch, assign)
                cond = {k: batch[k].repeat(K, *([1] * (batch[k].dim() - 1))) for k in COND_KEYS if k in batch}
                maskK = mask.repeat(K, 1, 1)
                model.eval()
                x0 = sample(model, cond, maskK, (K * B, *shape[1:]), a.steps)  # (K*B, 2, 3) normalised
                nu_raw = model.invisible_normalizer.denormalize(x0, maskK, remove_padding=False)
                r, mw, mt, mom = reward(nu_raw.view(K, B, *shape[1:]), objs, a.w_met, a.s_met, a.w_pttt, a.s_pttt)
                sel = objs[4]
                if a.cls:
                    xK, mK, cK = (batch[k].repeat(K, *([1] * (batch[k].dim() - 1))) for k in ("x", "x_mask", "conditions"))
                    Fb, sb = sbi_cls.full_features(xK, mK, cK, nu_raw)
                    ok = sb & torch.isfinite(Fb).all(1)
                    lpb = torch.log_softmax(C_B(torch.nan_to_num(Fb)), -1)
                    r = (lpb * PA).sum(-1).view(K, B)
                    aB = (lpb.exp() * torch.tensor([-1.0, 0.0, 1.0], device=dev)).sum(-1).view(K, B)
                    sel = ok.view(K, B).all(0)
                    r = torch.where(sel[None], r, torch.zeros_like(r))
                adv = ((r - r.mean(0)) / (r.std(0, unbiased=False) + 1e-6)).clamp(-3, 3) * sel[None].float()
            model.train()
            t = (a.t_min + (1 - a.t_min) * torch.rand(B, device=dev)).repeat(K)
            eps = torch.randn((B, *shape[1:]), device=dev).repeat(K, 1, 1) * maskK
            _, al, sg = get_logsnr_alpha_sigma(t, shape=(K * B, 1, 1))
            xt = (al * x0 + sg * eps) * maskK
            target = (eps * al - x0 * sg) * maskK
            v = v_pred(model, xt, cond, t, maskK) * maskK
            with torch.no_grad():
                v_ref = v_pred(ref_model, xt, cond, t, maskK) * maskK
            denom = maskK.sum((1, 2)).clamp_min(1) * shape[-1]
            l_m = (((v - target) ** 2).sum((1, 2)) / denom).view(K, B)
            l_r = (((v_ref - target) ** 2).sum((1, 2)) / denom).view(K, B)
            pref = -F.logsigmoid(-a.beta * (adv * (l_m - l_r)).mean(0))[sel].mean()
            loss = pref + a.kl * ((v - v_ref) ** 2).sum() / denom.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            with torch.no_grad():
                s = sel.cpu().numpy()
                mwn, mtn = mw.cpu().numpy()[:, s], mt.cpu().numpy()[:, s]
                rec = {"it": it, "reward": float(r[:, sel].mean()), "loss": float(loss),
                       "mW_within10": float(np.mean(np.abs(mwn - M_W) < 10)),
                       "mt_within20": float(np.mean(np.abs(mtn - M_T) < 20)),
                       "mW_sigma68": float(np.diff(np.percentile(mwn, [16, 84]))[0] / 2),
                       "met_res_med": float(np.median(mom["met_res"].cpu().numpy()[:, s])),
                       "pttt_med": float(np.median(mom["pttt"].cpu().numpy()[:, s])),
                       "dphi_med": float(np.median(mom["dphi"].cpu().numpy()[:, s])),
                       "selected": int(s.sum())}
                if a.cls:  # label-free stopping statistic: mean per-event C_B expected alpha on generated neutrinos
                    rec["alpha_B"] = float(aB[:, sel].mean())
                hist.append(rec)
            if it % 25 == 0 or it == a.iterations - 1:
                log(json.dumps(rec))
            it += 1
            if a.save_every and it % a.save_every == 0 and it < a.iterations:
                q = Path(a.ckpt_out)  # /vol/runs/<tag>/checkpoints/x.ckpt -> /vol/runs/<tag>_it<N>/checkpoints/x.ckpt
                save(model, ckpt, str(q.parents[1].parent / f"{q.parents[1].name}_it{it}" / q.parent.name / q.name))
    save(model, ckpt, a.ckpt_out)
    if a.log:
        json.dump(hist, open(a.log, "w"))


def save(model, ckpt, path):
    # replace only the trained modules; everything else (body, pairing head, buffers) stays byte-identical
    trained = ("TruthGeneration.", "InvisibleInputProjector.")
    new = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(trained)}
    for k, v in new.items():
        ckpt["state_dict"][f"model.{k}"] = v
        if k in ckpt.get("ema_state_dict", {}):
            ckpt["ema_state_dict"][k] = v
    log(f"replaced {len(new)} tensors (trained modules only)")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    log(f"saved {path}")


if __name__ == "__main__":
    main()
