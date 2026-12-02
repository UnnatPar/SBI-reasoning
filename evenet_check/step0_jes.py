"""Step 0 of SBI-DGPO on EveNet: is there a JES-induced Δ bias to fix? Makes JES-shifted test sets, predicts with the
pretrained fine-tuned model (ft1p5_full), unfolds each with the nominal response. Log: results/evenet_check/step0.log
    python step0_jes.py
"""
import json, time
import modal
mk = modal.Function.from_name("evenet-check", "make_jes")
pred = modal.Function.from_name("evenet-check", "predict")
ev = modal.Function.from_name("evenet-check", "shift_eval")
OUT = "results/evenet_check/step0.json"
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
res = {}
# validation of run_shift: nominal vs itself must reproduce truth Δ and run_deltad's sigma
v = ev.spawn("ft1p5_full_c1", "ft1p5_full_c1", "closure_ft1p5_full_c1")
SH = {"jes0": 0.0, "jesm5": -0.05, "jesp5": 0.05, "jesp25": 0.025}
jobs = {k: mk.spawn("test_small", f"test_{k}", s) for k, s in list(SH.items())[:2]}
res["closure"] = get(v, 3600); log("closure", json.dumps(res["closure"]))
for k in list(SH)[2:]:
    pass
done = {}
for k in SH:
    if k not in jobs: jobs[k] = mk.spawn("test_small", f"test_{k}", SH[k])
    done[k] = get(jobs[k], 3600); log("made", k, json.dumps(done[k]))
res["make"] = done
pj = {k: pred.spawn("ft1p5_full", f"_{k}", f"test_{k}") for k in SH}
for k, c in pj.items():
    r = get(c, 3 * 3600); log("predicted", k, "pairing", round(r["pairing_accuracy"], 4), "nu s68", round(r["nu_rel_residual"]["sigma68"], 3))
ej = {k: ev.spawn("ft1p5_full_c1", f"ft1p5_full_{k}", f"step0_{k}") for k in SH}
for k, c in ej.items():
    res[k] = get(c, 3600); log("shift", k, json.dumps({t: res[k][t]["shifted"] for t in ("model", "truth_nu_truth_assign")}))
    json.dump(res, open(OUT, "w"), indent=1)
log("STEP0 DONE")
