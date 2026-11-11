"""Template fit with only the SBI masses (400/500/600 GeV) vs the 9-template grid: interpolation closure and coverage.

    python scripts/template3_closure.py --raw outputs/reco_inference/reco_inference_raw_s{0,1,2}.npz --out outputs/template3

Mentor's request: use the same three mass hypotheses as the SBI benchmark, interpolate between them (quantile
morphing, same TemplateFit as scripts/reco_inference.py), and check closure and coverage. Pseudo-data:
  - the test datasets at 437.5/487.5/537.5 (30 x 10k events each, simulation stream 9), fitted with both grids;
  - for the 3-template grid only, the unused 25-GeV templates at 425/450/475/525/550/575 (100k each -> 10 x 10k),
    which are independent of the 400/500/600 templates and give closure at six more masses.
Per pseudo-dataset: estimate, Delta(-2 ln L)=1 half-width, pull = (estimate - truth) / half-width.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reco_inference import HIST_BINS, TemplateFit  # noqa: E402

GRIDS = {"g3": [400.0, 500.0, 600.0], "g9": [float(m) for m in np.arange(400.0, 600.0 + 1e-9, 25.0)]}
HELD_OUT = [425.0, 450.0, 475.0, 525.0, 550.0, 575.0]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--raw", nargs="+", required=True)
    a.add_argument("--chunk", type=int, default=10000)
    a.add_argument("--out", required=True)
    args = a.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    rows = []
    for path in args.raw:
        seed = int(re.search(r"_s(\d+)", Path(path).name).group(1))
        z = np.load(path)
        sources = sorted({f.split("_template_")[0] for f in z.files if "_template_" in f})
        for s in sources:
            bins = HIST_BINS["visible" if s == "visible" else "reco"]
            for g, grid in GRIDS.items():
                fit = TemplateFit({m: z[f"{s}_template_{m:g}"] for m in grid}, bins, device=device)
                data = {t: z[f"{s}_test_{t:g}"] for t in [437.5, 487.5, 537.5]}
                if g == "g3":
                    data.update({t: z[f"{s}_template_{t:g}"] for t in HELD_OUT})
                for t, v in data.items():
                    assert v.ndim == 1 and len(v) >= args.chunk, (s, t, v.shape)
                    for c in range(len(v) // args.chunk):
                        est, width = fit.fit(v[c * args.chunk:(c + 1) * args.chunk])
                        rows.append({"seed": seed, "source": s, "grid": g, "truth": t, "chunk": c,
                                     "estimate": est, "scan_sigma": max(width, 0.125),
                                     "held_out_template": t in HELD_OUT})
                print(f"[{time.time() - start:6.0f}s] seed {seed} {s} {g} done", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "template3_closure.json").write_text(json.dumps({"args": vars(args), "rows": rows}))
    print(f"wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
