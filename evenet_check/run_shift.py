"""Δ under a nuisance shift: unfold a TARGET prediction file with the response matrix built from a NOMINAL prediction
file (the analysis is calibrated once, at nominal), so a reconstruction that drifts with JES shows up as a bias in
the unfolded Δ. The authors' run_deltad.py builds response and measurement from the same file (closure), which
pins Δ to truth by construction and cannot show bias.

SVD unfolding with a response from a different file is noise-dominated (two nominal replicates differ by ~50% in Δ,
2026-11-23), so the primary bias metric is "calibrated": reco-level Δ times a correction factor fixed at nominal,
Δ_cal = Δ_reco(target) * Δ_truth / Δ_reco(nominal). The unfolded numbers are kept for reference.

Δ = |C_kk + C_rr| - C_nn - 1 (paper Eq. 7 minus 1); precision σΔ/Δ as in the paper. Truth Δ from the target's
truth columns (identical to nominal's: JES does not change truth). Same events in both files (paired), so the
bias is a pure systematic, not statistical noise between samples. Run inside a copy of TT2L-QC-Study.

    python run_shift.py nominal.pt target.pt out.json
"""

import json
import sys

import numpy as np
import pandas as pd
import ROOT
import torch

import analysis as A
from analysis_core.core import calculate_B_C
from analysis_core.unfold import build_histograms, build_response, fix_errors, hist_to_df, pre_bin


def frame(raw, truth_ass=False, truth_nu=False):
    _, truth_data = A.truth_ana(raw)[1:]
    _, full, cut = A.Get_ana_data(raw, truth_data, truth_ass=truth_ass, truth_nu=truth_nu)
    return full, int(np.sum(np.asarray(cut)))


def unfold(full_resp, full_meas, n_raw):
    w = 19.29e3 * 140 / n_raw  # analysis.unfolding_process weight
    full_resp, full_meas = full_resp.copy(), full_meas.copy()
    full_resp["weight"] = w
    full_meas["weight"] = w
    br, bm = pre_bin(full_resp, A.bin_edges), pre_bin(full_meas, A.bin_edges)
    nm = len(A.bin_edges["m_tt"]) - 1
    hists, reco = {}, {}
    for var, edges in A.bin_edges.items():
        if var == "m_tt":
            continue
        nb = (len(edges) - 1) * nm
        resp = build_response(br, f"{var}_truth_final", f"{var}_recon_final", nb, "weight")
        h_truth, h_meas = build_histograms(bm, f"{var}_truth_final", f"{var}_recon_final", nb, "weight")
        h_meas = fix_errors(h_meas)
        h = ROOT.RooUnfoldSvd(resp, h_meas, 5).Hunfold(2)
        r_ = hist_to_df(h_meas, name="r", nbins=nb)
        reco[var] = {"edges": edges, "counts": r_["r_content"].to_numpy().reshape(nm, -1)[0],
                     "errors": r_["r_error"].to_numpy().reshape(nm, -1)[0]}
        d = hist_to_df(h, name="u", nbins=nb)
        t = hist_to_df(h_truth, name="t", nbins=nb)
        hists[var] = {"edges": edges, "counts": d["u_content"].to_numpy().reshape(nm, -1)[0],
                      "errors": d["u_error"].to_numpy().reshape(nm, -1)[0],
                      "truth": t["t_content"].to_numpy().reshape(nm, -1)[0]}
    res, up, down = calculate_B_C({k: {kk: v[kk] for kk in ("edges", "counts", "errors")} for k, v in hists.items()},
                                  kappas=(1.0, -1.0))
    tru, _, _ = calculate_B_C({k: {"edges": v["edges"], "counts": v["truth"], "errors": np.sqrt(np.abs(v["truth"]))}
                               for k, v in hists.items()}, kappas=(1.0, -1.0))
    delta = lambda r: abs(r["C_kk"] + r["C_rr"]) - r["C_nn"] - 1
    sig = float(np.sqrt(sum((0.5 * abs(up[k] - down[k])) ** 2 for k in ("C_kk", "C_rr", "C_nn"))))
    rr, _, _ = calculate_B_C(reco, kappas=(1.0, -1.0))
    d, dt = float(delta(res)), float(delta(tru))
    return {"Delta_reco": float(delta(rr)), "Delta": d, "Delta_truth": dt, "bias": d - dt, "rel_bias_pct": 100 * (d - dt) / dt,
            "sigma": sig, "precision_pct": 100 * sig / abs(d), "bias_over_sigma": (d - dt) / sig,
            "C": {k: float(res[k]) for k in ("C_kk", "C_rr", "C_nn")}}


def main(nom, tgt, dst):
    rn = torch.load(nom, map_location="cpu", weights_only=False)
    rt = torch.load(tgt, map_location="cpu", weights_only=False)
    n_raw = sum(b["full_input_point_cloud"].shape[0] for b in rn)
    assert n_raw == sum(b["full_input_point_cloud"].shape[0] for b in rt), "nominal and target must be the same events"
    out = {"n_raw": n_raw}
    for tag, kw in (("model", {}), ("truth_nu_truth_assign", {"truth_ass": True, "truth_nu": True})):
        fn, nn = frame(rn, **kw)
        ft, nt = frame(rt, **kw)
        cl, sh = unfold(fn, fn, n_raw), unfold(fn, ft, n_raw)
        k = cl["Delta_truth"] / cl["Delta_reco"]  # correction factor fixed at nominal
        cal = sh["Delta_reco"] * k
        out[tag] = {"n_sel_nominal": nn, "n_sel_target": nt, "closure": cl, "shifted": sh,
                    "calibrated": {"factor": k, "Delta": cal, "rel_bias_pct": 100 * (cal - cl["Delta_truth"]) / cl["Delta_truth"]}}
        print(tag, json.dumps(out[tag]), flush=True)
    json.dump(out, open(dst, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
