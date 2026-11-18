"""Momentum-balance / ttbar-system diagnostics of an EveNet TT2L prediction file (scripts/predict.py output).

    python constraints_check.py predictions.pt out.json

Per selected event (analysis preselection, as analyze_pred.py), for predicted and true neutrinos:
- MET residual: |pT(nu1 + nu2) - MET| and its components, MET from the event conditions (met, met_phi; raw if the
  prediction file stores raw values, otherwise reported as "conditions not found").
- ttbar system: pT(t + tbar), |delta phi(t, tbar)|, m_tt, with tops = b + l + nu from the TRUE pairing (isolates nu quality).
The truth-nu numbers set the physical scale (MET resolution, ISR recoil); prediction vs truth is the room for a reward.
"""

import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/opt")
from analyze_pred import mass, neutrinos, objects  # noqa: E402


def stats(x):
    x = x[np.isfinite(x)]
    q = np.percentile(x, [16, 50, 84, 95])
    return {"median": float(q[1]), "sigma68": float((q[2] - q[0]) / 2), "p95": float(q[3]), "mean": float(x.mean())}


def find(d, names, p=""):
    for k, v in d.items():
        if isinstance(v, dict):
            r = find(v, names, p + k + ".")
            if r is not None:
                return r
        elif any(n in (p + k).lower() for n in names):
            return p + k, v
    return None


def keys(d, p=""):
    out = []
    for k, v in d.items():
        out += keys(v, p + k + ".") if isinstance(v, dict) else [f"{p + k} {tuple(getattr(v, 'shape', ()))}"]
    return out


def main(src, dst):
    batches = torch.load(src, map_location="cpu", weights_only=False)
    print("\n".join(keys(batches[0])), flush=True)
    acc = {k: [] for k in ("met_res_pred", "met_res_true", "dmetx_pred", "dmetx_true", "pttt_pred", "pttt_true",
                           "dphi_pred", "dphi_true", "mtt_pred", "mtt_true", "met")}
    cond_name = None
    for b in batches:
        pc = b["full_input_point_cloud"]
        pc = pc.numpy() if hasattr(pc, "numpy") else pc
        s = pc.sum(1)
        sel = (s[:, 4].round() == 2) & (s[:, 5].round() == 2) & (s[:, 6].round() == 0)
        targ = [x.numpy() for x in b["assignment_target"]["TT2L"]]
        nu_p, nu_t = neutrinos(b["neutrinos"]["predict"]), neutrinos(b["neutrinos"]["target"])
        tops = {}
        for g in range(2):
            o, valid = objects(pc, targ[g])
            sel &= valid
            tops[g] = {k: o["b"] + o["l"] + nus[g] for k, nus in (("pred", nu_p), ("true", nu_t))}
        c = find(b, ["condition"])
        met = None
        if c is not None:
            cond_name, cv = c
            cv = cv.numpy() if hasattr(cv, "numpy") else np.asarray(cv)
            if cv.ndim == 2 and cv.shape[1] >= 2:
                met = np.stack([cv[:, 0] * np.cos(cv[:, 1]), cv[:, 0] * np.sin(cv[:, 1])], -1)
        for k, nus in (("pred", nu_p), ("true", nu_t)):
            t1, t2 = tops[0][k], tops[1][k]
            tt = t1 + t2
            acc[f"pttt_{k}"].append(np.hypot(tt[:, 1], tt[:, 2])[sel])
            d = np.abs(np.arctan2(t1[:, 2], t1[:, 1]) - np.arctan2(t2[:, 2], t2[:, 1]))
            acc[f"dphi_{k}"].append(np.minimum(d, 2 * np.pi - d)[sel])
            acc[f"mtt_{k}"].append(mass(tt)[sel])
            if met is not None:
                nsum = (nus[0] + nus[1])[:, 1:3]
                acc[f"met_res_{k}"].append(np.linalg.norm(nsum - met, axis=1)[sel])
                acc[f"dmetx_{k}"].append((nsum - met)[sel].ravel())
        if met is not None:
            acc["met"].append(np.linalg.norm(met, axis=1)[sel])
    out = {"condition_key": cond_name, "events": int(sum(len(x) for x in acc["pttt_pred"]))}
    for k, v in acc.items():
        if v:
            out[k] = stats(np.concatenate(v))
    if acc["dphi_pred"]:  # ttbar system resolution vs truth, per event
        out["pttt_abs_err"] = stats(np.abs(np.concatenate(acc["pttt_pred"]) - np.concatenate(acc["pttt_true"])))
        out["mtt_rel_err"] = stats((np.concatenate(acc["mtt_pred"]) - np.concatenate(acc["mtt_true"])) /
                                   np.concatenate(acc["mtt_true"]))
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
