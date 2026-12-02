"""Nuisance classifiers of the SBI-DGPO proposal (SBI_reasoning.pdf Sec. 2): C_A(alpha | X) on visible objects and
C_B(alpha | X, Y) on visible objects + the two neutrinos, alpha in {-1, 0, +1} = JES templates. Trained on labeled
template simulation (truth neutrinos for C_B). Features are torch functions so the same code computes the DGPO
reward from sampled neutrinos on GPU.

Inputs (raw, as in the parquet / EveNet batch): x (B, 18, 7) [log1p E, log1p pT, eta, phi, btag, isLepton, charge],
x_mask (B, 18), conditions (B, 10) [log1p MET, MET phi, nLep, nB, nJet, log1p HT, ., log1p M_all, ., log1p M_bb],
nu (B, 2, 3) [log1p pT, eta, phi]; nu[:, 0] pairs with l+, nu[:, 1] with l- (TT2L-QC-Study convention).

    python sbi_cls.py train <template dirs: m0 p0 p1> out.pt [--events N]
"""

import sys

import numpy as np
import torch
import torch.nn as nn

NOBJ, NF = 18, 7


def p4(x):
    e, pt, eta, phi = torch.expm1(x[..., 0]), torch.expm1(x[..., 1]), x[..., 2], x[..., 3]
    return torch.stack([e, pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)], -1)


def p4_nu(nu):
    pt, eta, phi = torch.expm1(nu[..., 0]).clamp_min(0), nu[..., 1].clamp(-6, 6), nu[..., 2]
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    return torch.stack([torch.sqrt(px ** 2 + py ** 2 + pz ** 2 + 1e-6), px, py, pz], -1)


def mass(p):
    return torch.sqrt((p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)).clamp_min(1e-6))


def lmass(p):
    return torch.log1p(mass(p))


def pick(x, score, k):
    """Top-k objects by score (B, 18) -> (B, k, 7) and validity (B, k)."""
    s, i = score.topk(k, dim=1)
    return torch.gather(x, 1, i[..., None].expand(-1, -1, x.shape[-1])), s > -1e8


def visible(x, x_mask, cond):
    """Per-event visible features (B, Fv) and the objects used by full_features, plus selection mask."""
    m = x_mask.bool()
    lep = m & (x[..., 5] > 0.5)
    jet = m & (x[..., 5] < 0.5)
    bj = jet & (x[..., 4] > 0.5)
    pt = x[..., 1]
    neg = torch.full_like(pt, -1e9)
    lp, vlp = pick(x, torch.where(lep & (x[..., 6] > 0), pt, neg), 1)
    lm, vlm = pick(x, torch.where(lep & (x[..., 6] < 0), pt, neg), 1)
    # two b candidates: b-tagged first, then leading untagged jets
    bs, vb = pick(x, torch.where(bj, pt + 100.0, torch.where(jet, pt, neg)), 2)
    js, vj = pick(x, torch.where(jet, pt, neg), 6)
    sel = vlp[:, 0] & vlm[:, 0] & vb.all(1)
    P = {"lp": p4(lp[:, 0]), "lm": p4(lm[:, 0]), "b1": p4(bs[:, 0]), "b2": p4(bs[:, 1])}
    met = torch.expm1(cond[:, 0])
    feats = [cond[:, [0, 2, 3, 4, 5, 7, 9]], torch.cos(cond[:, 1:2]), torch.sin(cond[:, 1:2]),
             (js[..., :3] * vj[..., None]).flatten(1), (bs[..., :2] * vb[..., None]).flatten(1),
             lp[:, 0, :3], lm[:, 0, :3],
             torch.stack([lmass(P["b1"] + P["b2"]), lmass(P["lp"] + P["b1"]), lmass(P["lp"] + P["b2"]),
                          lmass(P["lm"] + P["b1"]), lmass(P["lm"] + P["b2"]), lmass(P["lp"] + P["lm"]),
                          torch.log1p((torch.expm1(pt) * jet).sum(1)), torch.log1p(met)], -1)]
    return torch.cat(feats, -1), P, met, cond[:, 1], sel


def full_features(x, x_mask, cond, nu):
    v, P, met, mphi, sel = visible(x, x_mask, cond)
    n = p4_nu(nu)
    w1, w2 = P["lp"] + n[:, 0], P["lm"] + n[:, 1]
    sx, sy = n[:, 0, 1] + n[:, 1, 1], n[:, 0, 2] + n[:, 1, 2]
    rx, ry = sx - met * torch.cos(mphi), sy - met * torch.sin(mphi)
    f = torch.stack([lmass(w1), lmass(w2), lmass(w1 + P["b1"]), lmass(w2 + P["b2"]), lmass(w1 + P["b2"]),
                     lmass(w2 + P["b1"]), lmass(w1 + w2 + P["b1"] + P["b2"]), rx / 50, ry / 50,
                     torch.log1p(torch.hypot(rx, ry)), torch.log1p(torch.hypot(sx, sy)) - torch.log1p(met)], -1)
    return torch.cat([v, nu.flatten(1), f], -1), sel


class Clf(nn.Module):
    def __init__(self, nin, width=256, nout=3):
        super().__init__()
        self.register_buffer("mu", torch.zeros(nin))
        self.register_buffer("sd", torch.ones(nin))
        self.net = nn.Sequential(nn.Linear(nin, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, nout))

    def forward(self, f):
        return self.net((f - self.mu) / self.sd)


def load_dir(d, n):
    import glob
    import pandas as pd
    dfs, tot = [], 0
    for f in sorted(glob.glob(f"{d}/*.parquet")):
        df = pd.read_parquet(f)
        dfs.append(df)
        tot += len(df)
        if tot >= n:
            break
    df = pd.concat(dfs).iloc[:n]
    x = np.stack([df[[f"x:{i}:{j}" for j in range(NF)]].to_numpy(np.float32) for i in range(NOBJ)], 1)
    return (torch.tensor(x), torch.tensor(df[[f"x_mask:{i}" for i in range(NOBJ)]].to_numpy(np.float32)),
            torch.tensor(df[[f"conditions:{i}" for i in range(10)]].to_numpy(np.float32)),
            torch.tensor(np.stack([df[[f"x_invisible:{k}:{j}" for j in range(3)]].to_numpy(np.float32) for k in range(2)], 1)))


def features_all(x, m, c, nu, full, bs=65536):
    fs, ss = [], []
    for i in range(0, len(x), bs):
        sl = slice(i, i + bs)
        f, s = full_features(x[sl], m[sl], c[sl], nu[sl]) if full else visible(x[sl], m[sl], c[sl])[0::4]
        fs.append(f)
        ss.append(s)
    return torch.cat(fs), torch.cat(ss)


def fit(F, y, dev, epochs=30, seed=0, log=print):
    """Train on 85%, early-stop on 15% by val log-loss. Returns the model and its val metrics."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(F), generator=g)
    nv = len(F) // 7
    va, tr = perm[:nv], perm[nv:]
    model = Clf(F.shape[1]).to(dev)
    model.mu.copy_(F[tr].mean(0).to(dev))
    model.sd.copy_(F[tr].std(0).clamp_min(1e-4).to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Fd, yd = F.to(dev), y.to(dev)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(tr), generator=g).split(4096):
            b = tr[idx].to(dev)
            loss = nn.functional.cross_entropy(model(Fd[b]), yd[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            lo = model(Fd[va.to(dev)])
            vl = float(nn.functional.cross_entropy(lo, yd[va.to(dev)]))
            acc = float((lo.argmax(1) == yd[va.to(dev)]).float().mean())
        log(f"epoch {ep} val_logloss {vl:.5f} (chance {np.log(3):.5f}) acc {acc:.4f}")
        if vl < best - 1e-5:
            best, state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(state)
    return model, {"val_logloss": best, "chance": float(np.log(3))}


def truth_mw_check(x, m, c, nu):
    """The neutrino columns must be [log1p pT, eta, phi] with nu[:,0] <-> l+: m(l+ nu1) then peaks at m_W."""
    _, P, _, _, sel = visible(x, m, c)
    n = p4_nu(nu)
    mw = torch.cat([mass(P["lp"] + n[:, 0])[sel], mass(P["lm"] + n[:, 1])[sel]])
    med = float(mw.median())
    assert abs(med - 80.4) < 5, f"truth m(l nu) median {med}: neutrino format/pairing wrong"
    return med


def train(dirs, out, n=300000, dev="cuda"):
    data = [load_dir(d, n) for d in dirs]
    print("truth m(l nu) median per template", [truth_mw_check(*q) for q in data], flush=True)
    res = {}
    for name, full in (("A", False), ("B", True)):
        Fs, ys = [], []
        for a, (x, m, c, nu) in enumerate(data):
            F, s = features_all(x, m, c, nu, full)
            ok = s & torch.isfinite(F).all(1)
            Fs.append(F[ok])
            ys.append(torch.full((int(ok.sum()),), a))
        F, y = torch.cat(Fs), torch.cat(ys)
        print(f"C_{name}: {len(F)} events, {F.shape[1]} features", flush=True)
        model, met = fit(F, y, dev, log=lambda s: print(f"C_{name} {s}", flush=True))
        res[name] = {"state": model.state_dict(), "nin": F.shape[1], **met}
    torch.save(res, out)
    summ = {k: {kk: vv for kk, vv in v.items() if kk != "state"} for k, v in res.items()}
    # sanity: both beat chance; C_B should beat C_A (neutrinos carry nuisance information) -- reported, not asserted
    summ["A_beats_chance"] = bool(res["A"]["val_logloss"] < np.log(3) - 1e-3)
    summ["B_beats_A"] = bool(res["B"]["val_logloss"] < res["A"]["val_logloss"])
    return summ


def load(path, dev):
    res = torch.load(path, map_location=dev, weights_only=False)
    out = {}
    for k in ("A", "B"):
        m = Clf(res[k]["nin"]).to(dev)
        m.load_state_dict(res[k]["state"])
        out[k] = m.eval()
    return out


@torch.no_grad()
def dataset_posterior(cls_path, target_dir, n=10 ** 9, dev="cuda"):
    """Proposal Sec. 4.2: L_A(alpha) = sum_i log C_A(alpha | X_i) over the unlabeled target; P_A = softmax(L_A);
    alpha_hat_A = sum alpha P_A(alpha). Also the mean per-event posterior (diagnostic, not used by the method)."""
    C = load(cls_path, dev)
    x, m, c, nu = load_dir(target_dir, n)
    F, s = features_all(x, m, c, nu, False)
    ok = s & torch.isfinite(F).all(1)
    lp = torch.cat([torch.log_softmax(C["A"](F[ok][i:i + 65536].to(dev)), -1) for i in range(0, int(ok.sum()), 65536)])
    L = lp.sum(0).double()
    P = torch.softmax(L, 0)
    alphas = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.double, device=P.device)
    return {"n": int(ok.sum()), "L_A": L.tolist(), "P_A": P.tolist(), "alpha_hat_A": float((alphas * P).sum()),
            "mean_event_posterior": lp.exp().mean(0).tolist(),
            "mean_event_alpha": float((lp.exp().double() * alphas).sum(1).mean())}


@torch.no_grad()
def template_alpha(cls_path, template_dir, skip=300000, n=100000, dev="cuda"):
    """Reference for label-free early stopping: mean per-event expected alpha under C_B with TRUE neutrinos (and under
    C_A) on template events not used to train the classifiers (events skip..skip+n of the template dir)."""
    C = load(cls_path, dev)
    x, m, c, nu = (t[skip:skip + n] for t in load_dir(template_dir, skip + n))
    assert len(x) > 1000, f"only {len(x)} held-out events in {template_dir}"
    al = torch.tensor([-1.0, 0.0, 1.0], device=dev)
    out = {"n": len(x)}
    for k, full in (("A", False), ("B", True)):
        F, s = features_all(x, m, c, nu, full)
        ok = s & torch.isfinite(F).all(1)
        p = torch.cat([torch.softmax(C[k](F[ok][i:i + 65536].to(dev)), -1) for i in range(0, int(ok.sum()), 65536)])
        out[f"alpha_{k}"] = float((p * al).sum(1).mean())
        out[f"mean_post_{k}"] = p.mean(0).tolist()
    return out


if __name__ == "__main__":
    if sys.argv[1] == "pa":
        print(dataset_posterior(sys.argv[2], sys.argv[3]))
    if sys.argv[1] == "train":
        print(train(sys.argv[2:5], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 300000))
