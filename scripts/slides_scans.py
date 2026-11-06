"""Template-fit internals for the slides: templates, morphed templates, example fits and likelihood scans.

    python scripts/slides_scans.py --raw outputs/reco_inference/reco_inference_raw_s0.npz \
        --raw-score outputs/reco_score/reco_inference_raw_s0.npz --out outputs/slides

Rebuilds scripts/reco_inference.TemplateFit (same bins, kernel and scan step) from the saved 1D arrays of one
run and writes, per source: the binned template density at every scan mass on a coarse subset, and for the
first pseudo-datasets at each truth the observed histogram, the best-fit template and the -2 Delta ln L scan.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reco_inference import HIST_BINS, TemplateFit  # noqa: E402

GRID = [float(m) for m in np.arange(400.0, 600.0 + 1e-9, 25.0)]
TRUTHS = [437.5, 487.5, 537.5]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--raw", required=True)
    a.add_argument("--raw-score", default=None)
    a.add_argument("--chunk", type=int, default=10000)
    a.add_argument("--examples", type=int, default=4)
    a.add_argument("--out", required=True)
    args = a.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raws = [np.load(args.raw)] + ([np.load(args.raw_score)] if args.raw_score else [])
    arrays = {}
    for r in raws:
        for k in r.files:
            arrays.setdefault(k, r[k])
    sources = [s for s in ["visible", "oracle", "sft", "truth_dgpo", "cond_sft", "sbi_dgpo", "score_dgpo"]
               if f"{s}_template_400" in arrays]
    out = {"grid": GRID, "truths": TRUTHS, "sources": {}}
    for s in sources:
        bins = HIST_BINS["visible" if s == "visible" else "reco"]
        fit = TemplateFit({m: arrays[f"{s}_template_{m:g}"] for m in GRID}, bins, device=device)
        centers = 0.5 * (bins[1:] + bins[:-1])
        keep_masses = [400.0, 437.5, 450.0, 487.5, 500.0, 537.5, 550.0, 600.0]
        templates = {f"{m:g}": np.exp(fit.log_p[int(round((m - fit.scan[0]) / 0.25))]).tolist() for m in keep_masses}
        raw_hists = {f"{m:g}": np.histogram(arrays[f"{s}_template_{m:g}"], bins=bins)[0].tolist() for m in GRID}
        examples = []
        for t in TRUTHS:
            values = arrays[f"{s}_test_{t:g}"]
            for c in range(args.examples):
                v = values[c * args.chunk:(c + 1) * args.chunk]
                counts = np.histogram(v, bins=bins)[0]
                nll = -2.0 * fit.log_p @ counts
                nll -= nll.min()
                k = int(np.argmin(nll))
                inside = fit.scan[nll <= 1.0]
                window = (fit.scan > fit.scan[k] - 15.0) & (fit.scan < fit.scan[k] + 15.0)
                examples.append({"truth": t, "chunk": c, "estimate": float(fit.scan[k]),
                                 "half_width": float(0.5 * (inside.max() - inside.min())),
                                 "counts": counts.tolist(), "best_template": (np.exp(fit.log_p[k]) * counts.sum()).tolist(),
                                 "scan_m": fit.scan[window].tolist(), "scan_nll": nll[window].tolist(),
                                 "scan_full_nll": nll[::4].tolist()})
        out["sources"][s] = {"bins": bins.tolist(), "centers": centers.tolist(), "templates": templates,
                             "raw_hists": raw_hists, "examples": examples, "scan_full_m": fit.scan[::4].tolist()}
        print(f"{s}: done", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "slides_scans.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
