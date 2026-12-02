"""Bias-vs-shift curve for pretrained ft1p5_full: new MET and JES shift points on test_small, one prediction each,
calibrated Δ bias vs nominal c1 (run_shift.py). Existing points (step0*.json) are merged at plot time.
Resumable from volume state.  -> results/evenet_check/scan_curve.json / .log
Estimate: make ~5 min/point CPU; predict ~36 min A100 each, 2 at a time -> ~2.5 h for 8 points."""
import json, os, subprocess, time
import modal
mk = modal.Function.from_name("evenet-check", "make_jes")
pred = modal.Function.from_name("evenet-check", "predict")
ev = modal.Function.from_name("evenet-check", "shift_eval")
OUT = "results/evenet_check/scan_curve.json"
SH = {"metm50": (-0.5, "met"), "metm375": (-0.375, "met"), "metm125": (-0.125, "met"), "metp50": (0.5, "met"),
      "jesm20": (-0.2, "jes"), "jesm10": (-0.1, "jes"), "jesp10": (0.1, "jes"), "jesp20": (0.2, "jes")}
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def ls(path):
    r = subprocess.run(["modal", "volume", "ls", "evenet", path], capture_output=True, text=True)
    return set(x.strip().split("/")[-1] for x in r.stdout.splitlines())
def get(c, t):
    t0 = time.time()
    while True:
        try: return c.get(timeout=60)
        except TimeoutError:
            if time.time() - t0 > t: raise
        except Exception as e:
            if not any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")): raise
            log("retry", type(e).__name__); time.sleep(10)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
data = ls("data")
mc = {k: mk.spawn("test_small", f"test_{k}", s, 0, kind) for k, (s, kind) in SH.items() if f"test_{k}" not in data}
for k, c in mc.items():
    st = get(c, 3600); log("made", k, json.dumps(st[0]))
files = ls("results")
pc = {k: pred.spawn("ft1p5_full", f"_{k}", f"test_{k}") for k in SH if f"ft1p5_full_{k}.pt" not in files}
log("predict spawned", list(pc))
for k, c in pc.items():
    r = get(c, 4 * 3600)
    res[f"pred_{k}"] = {"pairing": r["pairing_accuracy"], "nu_s68": r["nu_rel_residual"]["sigma68"]}
    log("predicted", k, "pairing", round(r["pairing_accuracy"], 4), "nu s68", round(r["nu_rel_residual"]["sigma68"], 3))
    json.dump(res, open(OUT, "w"), indent=1)
ec = {k: ev.spawn("ft1p5_full_c1", f"ft1p5_full_{k}", f"scan_{k}") for k in SH if k not in res}
for k, c in ec.items():
    r = get(c, 3600); res[k] = r
    log("bias", k, {t: round(r[t]["calibrated"]["rel_bias_pct"], 2) for t in ("model", "truth_nu_truth_assign")},
        "reco", round(r["model"]["shifted"]["Delta_reco"], 4))
    json.dump(res, open(OUT, "w"), indent=1)
log("SCAN DONE")
