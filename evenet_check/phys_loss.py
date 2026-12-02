"""Physics-prior term for EveNet's supervised neutrino-diffusion loss (the mentor's "physics priors in the training
objective"). Added to the generation-truth loss in training only (validation loss and early stopping unchanged),
switched on by env PHYS_W > 0 (weight). Installed into EveNet by phys_patch.py.

At each training step EveNet noises the true neutrinos, x_t = alpha x0 + sigma eps, and predicts v. The implied clean
estimate is x0_hat = alpha x_t - sigma v. We denormalise x0_hat to (log pT, eta, phi), build four-vectors, and penalise
per event, with Cauchy (robust) terms as in dgpo_evenet.py:
  both W masses (l+ nu1, l- nu2) vs 80.4 GeV, s = 3        -- no pairing needed
  both top masses (W + its b, TRUE pairing) vs 172.5, s = 15
  |pT(nu1 + nu2) - MET|, s = 18 GeV (true-nu per-component MET resolution)
weighted by alpha^2 (x0_hat is only meaningful at low noise) and averaged over preselected events. Optional
PHYS_TERMS env (default "w,t,met") selects terms.
"""

import os

import torch

M_W, S_W, M_T, S_T, S_MET = 80.4, 3.0, 172.5, 15.0, 18.0


def p4_obj(x):
    e, pt, eta, phi = torch.expm1(x[..., 0]), torch.expm1(x[..., 1]), x[..., 2], x[..., 3]
    return torch.stack([e, pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)], -1)


def p4_nu(raw):
    pt, eta, phi = torch.expm1(raw[..., 0]).clamp_min(0), raw[..., 1].clamp(-6, 6), raw[..., 2]
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    return torch.stack([torch.sqrt(px ** 2 + py ** 2 + pz ** 2 + 1e-6), px, py, pz], -1)


def mass(p):
    return torch.sqrt((p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)).clamp_min(1e-6))


def objects(x, x_mask, assign):
    """x raw point cloud (B, P, 7); assign [t1 (B,2), t2 (B,2)] object indices of (b, l+), (b, l-), -1 if missing.
    Returns l+, l-, b1, b2 (B, 4) and the analysis preselection & valid-target mask (B,)."""
    m = x_mask.bool()
    s = (x * m[..., None]).sum(1)
    sel = (s[:, 4].round() == 2) & (s[:, 5].round() == 2) & (s[:, 6].round() == 0)
    n = torch.arange(len(x), device=x.device)
    out = {}
    for g, (lname, bname) in enumerate((("lp", "b1"), ("lm", "b2"))):
        idx = assign[g].long()
        sel &= (idx >= 0).all(1)
        cand = x[n[:, None], idx.clamp_min(0)]  # (B, 2, 7)
        for name, feat in ((bname, 4), (lname, 5)):
            hit = cand[:, :, feat] > 0.5
            sel &= hit.any(1)
            out[name] = p4_obj(cand[n, hit.float().argmax(1)])
    return out["lp"], out["lm"], out["b1"], out["b2"], sel


def physics_loss(x0_hat_raw, weight, x, x_mask, conditions, assign, terms=None):
    """x0_hat_raw (B, 2, 3) denormalised [log_pt, eta, phi]; weight (B,) e.g. alpha^2; conditions raw (B, C) with
    log1p(MET), met_phi in columns 0, 1. Returns scalar loss and a dict of detached diagnostics."""
    terms = terms or os.environ.get("PHYS_TERMS", "w,t,met").split(",")
    lp, lm, b1, b2, sel = objects(x, x_mask, assign)
    nu = p4_nu(x0_hat_raw)
    w1, w2 = lp + nu[:, 0], lm + nu[:, 1]
    per = torch.zeros(len(x), device=x.device)
    diag = {}
    if "w" in terms:
        mw = torch.stack([mass(w1), mass(w2)], -1)
        per = per + torch.log1p(((mw - M_W) / S_W) ** 2).sum(-1)
        diag["mW_absdev"] = (mw - M_W).abs().median().detach()
    if "t" in terms:
        mt = torch.stack([mass(w1 + b1), mass(w2 + b2)], -1)
        per = per + torch.log1p(((mt - M_T) / S_T) ** 2).sum(-1)
    if "met" in terms:
        met = torch.expm1(conditions[:, 0])
        met_xy = torch.stack([met * torch.cos(conditions[:, 1]), met * torch.sin(conditions[:, 1])], -1)
        res = torch.linalg.norm((nu[:, 0] + nu[:, 1])[:, 1:3] - met_xy, dim=-1)
        per = per + torch.log1p((res / S_MET) ** 2)
    per = torch.where(sel & torch.isfinite(per), per * weight, torch.zeros_like(per))
    loss = per.sum() / sel.float().sum().clamp_min(1)
    diag["frac_sel"] = sel.float().mean().detach()
    return loss, diag


def from_engine(engine, inputs, batch, gen):
    """Called inside EveNetEngine.calculate_loss. gen = outputs["generations"]["neutrino"] with "noised", "time"."""
    from evenet.network.loss.assignment import convert_target_assignment
    from evenet.utilities.diffusion_sampler import get_logsnr_alpha_sigma
    xt, t, v, mask = gen["noised"], gen["time"], gen["vector"], gen["mask"]
    _, al, sg = get_logsnr_alpha_sigma(t.view(-1, 1, 1))
    x0 = (al * xt - sg * v) * mask
    raw = engine.model.invisible_normalizer.denormalize(x0.clone(), mask, remove_padding=False)
    targ, _ = convert_target_assignment(targets=batch["assignments-indices"].to(xt.device),
                                        targets_mask=batch["assignments-mask"].to(xt.device),
                                        event_particles=engine.ass_args["loss"]["event_particles"],
                                        num_targets=engine.ass_args["loss"]["num_targets"])
    proc = next(iter(targ))
    return physics_loss(raw[..., :3], al.view(-1) ** 2, inputs["x"], inputs["x_mask"], inputs["conditions"], targ[proc])
