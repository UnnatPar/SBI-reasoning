"""Step 0 for the MET-scale nuisance: MET x (1 +- 10%) test sets, pretrained ft1p5_full predictions, calibrated Δ
bias (run_shift.py) vs nominal c1. Noise floor from step0b: reco Δ ±5% per replicate.  -> results/evenet_check/step0_met.*"""
import json, time
import modal
mk = modal.Function.from_name("evenet-check", "make_jes")
pred = modal.Function.from_name("evenet-check", "predict")
ev = modal.Function.from_name("evenet-check", "shift_eval")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def get(c, t):
    t0 = time.time()
    while True:
        try: return c.get(timeout=60)
        except TimeoutError:
            if time.time() - t0 > t: raise
        except Exception as e:
            if not any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")): raise
            log("retry", type(e).__name__); time.sleep(10)
SH = {"metm25": -0.25, "metp25": 0.25}
res = {}
for k, s in SH.items():
    res[f"make_{k}"] = get(mk.spawn("test_small", f"test_{k}", s, 0, "met"), 3600); log("made", k, json.dumps(res[f"make_{k}"]))
pj = {k: pred.spawn("ft1p5_full", f"_{k}", f"test_{k}") for k in SH}
for k, c in pj.items():
    r = get(c, 3 * 3600); res[f"pred_{k}"] = {kk: v for kk, v in r.items() if not isinstance(v, dict) or kk in ("nu_rel_residual",)}
    log("predicted", k, "pairing", round(r["pairing_accuracy"], 4), "nu s68", round(r["nu_rel_residual"]["sigma68"], 3), "mW s68", round(r["pred_assign"]["mW"]["sigma68"], 1))
for k in SH:
    r = get(ev.spawn("ft1p5_full_c1", f"ft1p5_full_{k}", f"s0m25_{k}"), 3600); res[k] = r
    log("cal", k, json.dumps({t: {"cal": round(r[t]["calibrated"]["rel_bias_pct"], 2), "Dreco": round(r[t]["shifted"]["Delta_reco"], 4)} for t in ("model", "truth_nu_truth_assign")}))
    json.dump(res, open("results/evenet_check/step0_met25.json", "w"), indent=1, default=str)
log("STEP0M DONE")
