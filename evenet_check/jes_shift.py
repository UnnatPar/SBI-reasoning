"""JES-shifted copies of the TT2L parquet files: the nuisance templates and shifted targets of the SBI-DGPO proposal
(SBI_reasoning.pdf, alpha in {-1, 0, +1} = JES {-s, 0, +s}).

Every jet (isLepton == 0, b-tagged or not) gets E and pT scaled by (1 + s); eta, phi, flags unchanged. Leptons are
unchanged. The opposite transverse shift goes into MET: MET_vec -> MET_vec - s * sum_jets pT_vec (as in the toy's
JES proxy, README). Event-level conditions that depend on jets are recomputed with the definitions verified on the
nominal files (2026-11-23 probe): conditions[5] = log1p(sum pT of all objects), [7] = log1p(M of all objects),
[9] = log1p(M of b-jets); each is moved by (recomputed shifted - recomputed nominal). [2,3,4,6,8] (counts, HT_lep, M_leps) do not involve jet energies and are kept. Truth
(neutrinos, LHE partons, assignment indices) is unchanged: JES is a detector effect. No pT threshold is re-applied
(jets falling below a cut stay in), stated as a limitation.

    python jes_shift.py src_dir dst_dir s          # s e.g. 0.05 for +5%
"""

import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd

NOBJ, NF = 18, 7


def arrays(df):
    X = np.stack([df[[f"x:{i}:{j}" for j in range(NF)]].to_numpy(np.float64) for i in range(NOBJ)], 1)
    M = df[[f"x_mask:{i}" for i in range(NOBJ)]].to_numpy().astype(bool)
    return X, M


def four(X):
    E, pt, eta, phi = np.expm1(X[..., 0]), np.expm1(X[..., 1]), X[..., 2], X[..., 3]
    return E, pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), pt


def minv(E, px, py, pz, sel):
    s = lambda a: (a * sel).sum(1)
    return np.sqrt(np.clip(s(E) ** 2 - s(px) ** 2 - s(py) ** 2 - s(pz) ** 2, 0, None))


def recompute(X, M):
    E, px, py, pz, pt = four(X)
    jet = (X[..., 5] < 0.5) & M
    bj = jet & (X[..., 4] > 0.5)
    return {5: np.log1p((pt * M).sum(1)), 7: np.log1p(minv(E, px, py, pz, M)), 9: np.log1p(minv(E, px, py, pz, bj))}


def shift(df, s):
    X, M = arrays(df)
    jet = (X[..., 5] < 0.5) & M
    E, px, py, pz, pt = four(X)
    out = df.copy()
    Xn = X.copy()
    for j, v in ((0, E), (1, pt)):
        Xn[..., j] = np.where(jet, np.log1p(v * (1 + s)), X[..., j])
    met, mphi = np.expm1(df["conditions:0"].to_numpy(np.float64)), df["conditions:1"].to_numpy(np.float64)
    mx = met * np.cos(mphi) - s * (px * jet).sum(1)
    my = met * np.sin(mphi) - s * (py * jet).sum(1)
    for i in range(NOBJ):
        for j in (0, 1):
            out[f"x:{i}:{j}"] = Xn[:, i, j].astype(df[f"x:{i}:{j}"].dtype)
    out["conditions:0"] = np.log1p(np.hypot(mx, my)).astype(df["conditions:0"].dtype)
    out["conditions:1"] = np.arctan2(my, mx).astype(df["conditions:1"].dtype)
    r0, r1 = recompute(X, M), recompute(Xn, M)
    for k in r1:  # apply the JES change as a delta on the stored value (stored != recomputed for <1% of events)
        out[f"conditions:{k}"] = (df[f"conditions:{k}"].to_numpy(np.float64) + r1[k] - r0[k]).astype(df[f"conditions:{k}"].dtype)
    return out


def shift_met(df, s):
    """MET-scale nuisance (unclustered-energy proxy): MET magnitude x (1 + s), direction and everything else kept."""
    out = df.copy()
    met = np.expm1(df["conditions:0"].to_numpy(np.float64))
    out["conditions:0"] = np.log1p(met * (1 + s)).astype(df["conditions:0"].dtype)
    return out


def check_met(df, out, s):
    r = np.expm1(out["conditions:0"].to_numpy(np.float64)) / np.expm1(df["conditions:0"].to_numpy(np.float64))
    ok = np.expm1(df["conditions:0"].to_numpy(np.float64)) > 1
    assert np.allclose(r[ok], 1 + s, rtol=1e-4), (r[ok].min(), r[ok].max())
    for c in df.columns:
        if c != "conditions:0":
            assert np.array_equal(df[c].to_numpy(), out[c].to_numpy(), equal_nan=True), c
    return {"s": s, "kind": "met", "met_ratio": float(np.median(r[ok]))}


def check(df, out, s):
    """Assertions that fail if the shift or the condition definitions are wrong."""
    X, M = arrays(df)
    rec = recompute(X, M)
    for k, v in rec.items():  # our definitions reproduce the stored nominal conditions
        frac = np.mean(np.abs(v - df[f"conditions:{k}"].to_numpy()) < 1e-3)
        assert frac > 0.99, (k, frac)
    Xo, _ = arrays(out)
    jet = (X[..., 5] < 0.5) & M
    lep = (X[..., 5] > 0.5) & M
    r = np.expm1(Xo[..., 1])[jet] / np.expm1(X[..., 1])[jet]
    assert np.allclose(r, 1 + s, rtol=1e-4), (r.min(), r.max())
    assert np.array_equal(Xo[lep], X[lep]) and np.array_equal(Xo[..., 2:], X[..., 2:])
    truth = [c for c in df.columns if c.startswith(("x_invisible", "EXTRA", "assignments"))]
    assert all(np.array_equal(df[c].to_numpy(), out[c].to_numpy(), equal_nan=True) for c in truth)
    if s == 0:
        for c in df.columns:
            assert np.allclose(df[c].to_numpy(np.float64), out[c].to_numpy(np.float64), atol=2e-5, equal_nan=True), c
    dmet = np.expm1(out["conditions:0"]).median() - np.expm1(df["conditions:0"]).median()
    return {"s": s, "jet_pt_ratio": float(r.mean()), "met_median_shift_gev": float(dmet),
            "ht_median_shift": float(np.expm1(out["conditions:5"]).median() - np.expm1(df["conditions:5"]).median())}


def main(src, dst, s, nfiles=0, kind="jes"):
    """nfiles > 0: only the first nfiles parquet files (sorted), e.g. classifier templates from part of train."""
    os.makedirs(dst, exist_ok=True)
    stats = []
    pq = sorted(glob.glob(f"{src}/*.parquet"))
    keep = set(pq[:nfiles] if nfiles else pq)
    for f in sorted(glob.glob(f"{src}/*")):
        if f.endswith(".parquet") and f not in keep:
            continue
        if not f.endswith(".parquet"):
            shutil.copy(f, dst)
            continue
        df = pd.read_parquet(f)
        fn, ck = (shift, check) if kind == "jes" else (shift_met, check_met)
        out = fn(df, s)
        stats.append({"file": os.path.basename(f), "n": len(df), **ck(df.iloc[:50000], out.iloc[:50000], s)})
        out.to_parquet(f"{dst}/{os.path.basename(f)}")
        print(stats[-1], flush=True)
    return stats


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
