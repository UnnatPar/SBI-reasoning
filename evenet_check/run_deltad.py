"""Run the EveNet TT2L-QC-Study analysis unchanged (truth_ana, Get_ana_data, unfolding_process) on a prediction file,
for the model's own neutrinos and pairing and for truth neutrinos + truth pairing (the floor), and report D and its
uncertainty. Executed inside a copy of TT2L-QC-Study (cwd), so `analysis` imports their module.

    python run_deltad.py predictions.pt out.json

D conventions reported (the paper's text and code differ; we report both and the normalisations):
  D_code  = -(C_nn + C_rr + C_kk)           (analysis.py truth_ana)
  D_paper = |C_kk + C_rr| - C_nn            (paper Eq. 7)
sigma_D from the unfolded C_ii up/down errors in quadrature (C_ii treated as independent, as in their first-order
propagation). ΔD candidates: sigma_D / |D - 1| and sigma_D / |D|.
"""

import json
import sys

import numpy as np
import torch

import analysis as A  # TT2L-QC-Study/analysis.py


def d_summary(result, up, down):
    s = {k: 0.5 * abs(up[k] - down[k]) for k in ("C_kk", "C_rr", "C_nn")}
    sig = float(np.sqrt(sum(v ** 2 for v in s.values())))
    out = {"C": {k: float(result[k]) for k in ("C_kk", "C_rr", "C_nn")}, "sigma_C": s, "sigma_D": sig}
    for name, d in (("code", -(result["C_nn"] + result["C_rr"] + result["C_kk"])),
                    ("paper", abs(result["C_kk"] + result["C_rr"]) - result["C_nn"])):
        out[f"D_{name}"] = float(d)
        out[f"dD_over_Dminus1_{name}"] = float(sig / abs(d - 1)) if d != 1 else None
        out[f"dD_over_D_{name}"] = float(sig / abs(d)) if d != 0 else None
    return out


def main(src, dst):
    raw = torch.load(src, map_location="cpu", weights_only=False)
    n_raw = sum(b["full_input_point_cloud"].shape[0] for b in raw)
    truth_D, truth_final, truth_data = A.truth_ana(raw)
    out = {"n_raw": n_raw, "truth_level_D_code": float(truth_D)}
    for tag, kw in (("model", {}), ("truth_nu_truth_assign", {"truth_ass": True, "truth_nu": True}),
                    ("truth_assign_model_nu", {"truth_ass": True})):
        recon, full, cut = A.Get_ana_data(raw, truth_data, **kw)
        final, result, up, down, _ = A.unfolding_process(full, n_raw, save_path="results")
        out[tag] = {**d_summary(result, up, down), "n_selected": int(np.sum(np.asarray(cut))),
                    "concurrence": {k: float(v) for k, v in final["Concurrence"].items()}}
        print(tag, json.dumps(out[tag]["sigma_D"]), out[tag]["D_code"], out[tag]["D_paper"], flush=True)
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
