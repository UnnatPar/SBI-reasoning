"""Summarise an EveNet TT2L prediction file (EveNet-Full scripts/predict.py output, a list of batches):
how far each event's reconstructed W (lepton + nu) and top (b + lepton + nu) masses sit from 80.4 / 172.5 GeV,
and per-event nu residuals against the true neutrinos.

    python analyze_pred.py predictions.pt out.json

Parsing follows TT2L-QC-Study/analysis.py (classify_TT2L, zip_two_neutrinos): point-cloud features are
[log1p E, log1p pT, eta, phi, btag, isLepton, charge]; assignment groups are (t1: b, l+) and (t2: b, l-);
neutrinos are {log_pt, eta, phi}, nu1 pairs with t1 and nu2 with t2.
"""

import json
import sys

import numpy as np
import torch

M_W, M_T = 80.4, 172.5


def p4_from_ptetaphi(pt, eta, phi, e=None):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    if e is None:  # massless
        e = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
    return np.stack([e, px, py, pz], -1)


def mass(p):
    return np.sqrt(np.maximum(p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1), 0.0))


def objects(pc, idx):
    """pc (N, P, 7) numpy, idx (N, 2) object indices of one top group -> b and lepton four-vectors (N, 4), valid mask."""
    n = np.arange(len(pc))
    cand = pc[n[:, None], idx]  # (N, 2, 7)
    out, valid = {}, np.ones(len(pc), bool)
    for name, feat in (("b", 4), ("l", 5)):
        m = cand[:, :, feat] > 0.5
        first = np.argmax(m, 1)
        valid &= m.any(1)
        o = cand[n, first]
        out[name] = p4_from_ptetaphi(np.expm1(o[:, 1]), o[:, 2], o[:, 3], np.expm1(o[:, 0]))
    return out, valid


def neutrinos(d):
    t = lambda x: x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)  # noqa: E731
    pt, eta, phi = np.expm1(t(d["log_pt"])), t(d["eta"]), t(d["phi"])
    return [p4_from_ptetaphi(pt[:, k], eta[:, k], phi[:, k]) for k in range(2)]


def widths(x):
    x = x[np.isfinite(x)]
    q16, q50, q84 = np.percentile(x, [16, 50, 84])
    h, e = np.histogram(x, np.linspace(np.percentile(x, 1), np.percentile(x, 99), 201))
    c = 0.5 * (e[1:] + e[:-1])
    above = c[h >= h.max() / 2]
    return {"median": float(q50), "sigma68": float((q84 - q16) / 2), "hwhm": float((above.max() - above.min()) / 2),
            "mode": float(c[np.argmax(h)])}


def main(src, dst):
    batches = torch.load(src, map_location="cpu", weights_only=False)
    keys = {"pred": [], "truth_assign": []}
    rec = {k: {"mW": [], "mt": []} for k in ("pred_assign", "truth_assign", "truth_nu_truth_assign")}
    res, paired, nsel = [], 0, 0
    for b in batches:
        pc = b["full_input_point_cloud"].numpy() if hasattr(b["full_input_point_cloud"], "numpy") else b["full_input_point_cloud"]
        s = pc.sum(1)
        sel = (s[:, 4].round() == 2) & (s[:, 5].round() == 2) & (s[:, 6].round() == 0)
        pred = [x.numpy() for x in b["assignment_prediction"]["TT2L"]["best_indices"]]
        targ = [x.numpy() for x in b["assignment_target"]["TT2L"]]
        nu_p, nu_t = neutrinos(b["neutrinos"]["predict"]), neutrinos(b["neutrinos"]["target"])
        match = np.ones(len(pc), bool)
        for g in range(2):
            match &= (pred[g] == targ[g]).all(1)
        paired += int((match & sel).sum())
        nsel += int(sel.sum())
        for tag, assign, nus in (("pred_assign", pred, nu_p), ("truth_assign", targ, nu_p),
                                 ("truth_nu_truth_assign", targ, nu_t)):
            for g in range(2):
                o, valid = objects(pc, assign[g])
                ok = sel & valid
                w = o["l"] + nus[g]
                rec[tag]["mW"].append(mass(w)[ok])
                rec[tag]["mt"].append(mass(w + o["b"])[ok])
        for k in range(2):  # per-event nu residual, components relative to true |p|
            pmag = np.linalg.norm(nu_t[k][:, 1:], axis=1, keepdims=True)
            res.append(((nu_p[k][:, 1:] - nu_t[k][:, 1:]) / np.maximum(pmag, 1e-3))[sel].ravel())
    out = {"events_selected": nsel, "pairing_accuracy": paired / max(nsel, 1),
           "nu_rel_residual": widths(np.concatenate(res))}
    for tag, d in rec.items():
        mW, mt = np.concatenate(d["mW"]), np.concatenate(d["mt"])
        out[tag] = {"mW": widths(mW), "mt": widths(mt),
                    "frac_mW_within_10": float(np.mean(np.abs(mW - M_W) < 10)),
                    "frac_mt_within_20": float(np.mean(np.abs(mt - M_T) < 20)),
                    "hist_mW": np.histogram(mW, np.linspace(0, 200, 81))[0].tolist(),
                    "hist_mt": np.histogram(mt, np.linspace(50, 350, 121))[0].tolist()}
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.startswith("hist")})
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
