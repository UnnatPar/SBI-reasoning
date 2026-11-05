"""How much of SBI-DGPO's extra mass spread is fine-tune seed noise, with confidence intervals.

    python scripts/dgpo_noise_decomposition.py outputs/reco_inference_ft [seeds, default 0]

With several simulation seeds, each seed is analysed separately and the across-seed mean is reported with
a t interval over seeds: that interval includes the template, classifier-retraining and simulation variation
that the per-seed bootstrap cannot see.

Inputs: reco_inference_s0.json (visible, sft, sft_ft, sbi_dgpo replica 0) and reco_inference_s0_r{1,2,3}.json
(sbi_dgpo re-run with only the per-chunk fine-tune seed changed). Same test chunks in every file.

Model: m_hat(chunk, seed) = truth-dependent mean + data(chunk) + seed(chunk, seed), so the variance of the
mean over K seeds is V_data + V_seed / K. Reported, per inference method:
  - V_seed: the within-chunk variance across the 4 seeds (unbiased, ddof=1)
  - the fraction of the excess variance over visible-only, V_single - V_visible, that V_seed accounts for
  - sigma at K -> infinity, sqrt(V_data), and its ratio to visible
  - a check of the model itself: observed sigma for K = 1..4 (averaged over all K-subsets of seeds)
    against the prediction sqrt(V_data + V_seed / K)
All sigmas are divided by the response slope (fitted through the mean estimate at the three truths).
Intervals are 95% percentile bootstrap over test chunks, resampled jointly across all sources and seeds
(paired), within each truth mass. They cover test-set noise only: the templates and the retrained
classifiers are fixed within a run, so seed-to-seed variation of those is not in the interval.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

TRUTHS = (437.5, 487.5, 537.5)
METHODS = ("sbi_mlp", "sbi_lin", "hist")
B = 2000


def table(rows, source, method, n_chunks):
    out = np.full((len(TRUTHS), n_chunks), np.nan)
    for r in rows:
        if r["source"] == source and r["method"] == method:
            out[TRUTHS.index(r["truth"]), r["chunk"]] = r["estimate"]
    assert not np.isnan(out).any(), (source, method)
    return out


def sigma(e):
    """e: (..., truths, chunks) -> slope-corrected sd, pooled over truths."""
    means = e.mean(-1)
    slope = np.polyfit(TRUTHS, means.reshape(-1, len(TRUTHS)).T, 1)[0].reshape(means.shape[:-1])
    return np.sqrt(e.var(-1, ddof=1).mean(-1)) / slope, slope


def stats(vis, sft, sft_ft, dgpo):
    """dgpo: (seeds, truths, chunks). Returns the reported quantities as a dict of floats."""
    s_vis, _ = sigma(vis)
    s_single = np.mean([sigma(d)[0] for d in dgpo])
    s_mean, slope = sigma(dgpo.mean(0))
    v_seed = dgpo.var(0, ddof=1).mean() / slope**2
    v_data = s_mean**2 - v_seed / len(dgpo)
    s_inf = np.sqrt(max(v_data, 0.0))
    k_obs = [np.mean([sigma(dgpo[list(c)].mean(0))[0] for c in itertools.combinations(range(len(dgpo)), k)])
             for k in range(1, len(dgpo) + 1)]
    k_pred = [np.sqrt(max(v_data + v_seed / k, 0.0)) for k in range(1, len(dgpo) + 1)]
    return {"visible": s_vis, "sft": sigma(sft)[0], "sft_ft": sigma(sft_ft)[0], "dgpo_1seed": s_single,
            "dgpo_mean4": s_mean, "seed_sd": np.sqrt(v_seed),
            "frac_excess_from_seed": v_seed / (s_single**2 - s_vis**2),
            "sigma_inf": s_inf, "ratio_inf": s_inf / s_vis, "ratio_1seed": s_single / s_vis,
            "sft_ft_ratio": sigma(sft_ft)[0] / s_vis,
            **{f"K{k + 1}_obs": o for k, o in enumerate(k_obs)}, **{f"K{k + 1}_pred": p for k, p in enumerate(k_pred)}}


def main():
    src = Path(sys.argv[1])
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    per_seed = {sd: analyse(src, sd) for sd in seeds}
    out = {"per_seed": per_seed}
    if len(seeds) > 1:
        from scipy import stats as st
        out["across_seeds"] = {}
        print(f"\nacross seeds {seeds}: mean [95% t interval over seeds]")
        for m in METHODS:
            out["across_seeds"][m] = {}
            print(f"\n{m}")
            for k in per_seed[seeds[0]][m]:
                v = np.array([per_seed[sd][m][k][0] for sd in seeds])
                h = st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                out["across_seeds"][m][k] = (v.mean(), v.mean() - h, v.mean() + h, v.tolist())
                print(f"  {k:22} {v.mean():7.3f}   [{v.mean() - h:7.3f}, {v.mean() + h:7.3f}]   per seed {np.round(v, 3).tolist()}")
    (src / "noise_decomposition.json").write_text(json.dumps(out, indent=1))


def analyse(src, seed):
    base = json.loads((src / f"reco_inference_s{seed}.json").read_text())["rows"]
    reps = [base] + [json.loads((src / f"reco_inference_s{seed}_r{r}.json").read_text())["rows"] for r in (1, 2, 3)]
    n = max(r["chunk"] for r in base) + 1
    rng = np.random.default_rng(seed)
    result = {}
    print(f"\n===== simulation seed {seed}: value [95% bootstrap over test chunks]")
    for m in METHODS:
        vis, sft, sft_ft = (table(base, s, m, n) for s in ("visible", "sft", "sft_ft"))
        dgpo = np.stack([table(r, "sbi_dgpo", m, n) for r in reps])
        point = stats(vis, sft, sft_ft, dgpo)
        boot = []
        for _ in range(B):
            idx = rng.integers(0, n, size=(len(TRUTHS), n))
            take = lambda a: np.take_along_axis(a, np.broadcast_to(idx, a.shape), -1)  # noqa: E731
            boot.append(stats(take(vis), take(sft), take(sft_ft), take(dgpo)))
        result[m] = {k: (v, *np.percentile([b[k] for b in boot], [2.5, 97.5])) for k, v in point.items()}
        print(f"\n{m}")
        for k, (v, lo, hi) in result[m].items():
            print(f"  {k:22} {v:7.3f}   [{lo:7.3f}, {hi:7.3f}]")
    return result


if __name__ == "__main__":
    main()
