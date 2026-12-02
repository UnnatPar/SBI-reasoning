"""Hard MET constraint, applied after sampling: shift the two predicted neutrinos' transverse momenta so that
pT(nu1 + nu2) equals the measured MET exactly, splitting the residual equally between them (the smallest total
change in the transverse plane). Each neutrino's pz is kept. Writes a prediction file the ΔD analysis reads unchanged.

    python project_met.py predictions.pt projected.pt

Needs the prediction file to carry the raw event conditions (predict.py with options.prediction.extra_save
including "conditions"); MET = expm1(conditions[:, 0]), phi = conditions[:, 1], as in dgpo_evenet.py.
"""

import json
import sys

import numpy as np
import torch


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def nu_xyz(d):
    pt, eta, phi = np.expm1(to_np(d["log_pt"])), to_np(d["eta"]), to_np(d["phi"])
    return pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)  # each (N, 2)


def project(d, met_xy):
    px, py, pz = nu_xyz(d)
    dx = (met_xy[:, 0] - px.sum(1)) / 2
    dy = (met_xy[:, 1] - py.sum(1)) / 2
    px, py = px + dx[:, None], py + dy[:, None]
    pt = np.hypot(px, py).clip(1e-3)
    like = d["log_pt"]
    cast = (lambda a: torch.as_tensor(a, dtype=like.dtype)) if torch.is_tensor(like) else (lambda a: a.astype(np.float32))
    return {**d, "log_pt": cast(np.log1p(pt)), "eta": cast(np.arcsinh(pz / pt)), "phi": cast(np.arctan2(py, px))}


def main(src, dst):
    batches = torch.load(src, map_location="cpu", weights_only=False)
    assert "conditions" in batches[0], f"no conditions saved; keys {list(batches[0])}"
    res = {"pred_before": [], "pred_after": [], "true": [], "met": []}
    for b in batches:
        c = to_np(b["conditions"])
        assert c.ndim == 2 and c.shape[1] >= 2, c.shape
        met = np.expm1(c[:, 0])
        met_xy = np.stack([met * np.cos(c[:, 1]), met * np.sin(c[:, 1])], -1)
        new = project(b["neutrinos"]["predict"], met_xy)
        for tag, d in (("pred_before", b["neutrinos"]["predict"]), ("pred_after", new), ("true", b["neutrinos"]["target"])):
            px, py, _ = nu_xyz(d)
            res[tag].append(np.hypot(px.sum(1) - met_xy[:, 0], py.sum(1) - met_xy[:, 1]))
        res["met"].append(met)
        _, _, pz0 = nu_xyz(b["neutrinos"]["predict"])
        _, _, pz1 = nu_xyz(new)
        assert np.allclose(pz0, pz1, rtol=1e-3, atol=1e-2), "pz changed"
        b["neutrinos"]["predict"] = new
    out = {k: float(np.median(np.concatenate(v))) for k, v in res.items()}
    tx = np.concatenate(res["true"])
    out["true_resid_p68"] = float(np.percentile(tx, 68))
    assert out["pred_after"] < 0.1, out  # constraint holds
    assert out["true"] < out["met"], out  # conditions really are MET (true nu sum close to it)
    torch.save(batches, dst)
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
