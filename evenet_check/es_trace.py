"""Diagnostic (uses test truth, NOT a stopping rule): Δ bias of seed-0 SBI-DGPO checkpoints at early iterations on
test_metm25, to see where in training the bias crosses zero. -> results/evenet_check/es_trace.json"""
import json, os, subprocess, time
import modal
pred = modal.Function.from_name("evenet-check", "predict"); ev = modal.Function.from_name("evenet-check", "shift_eval")
OUT = "results/evenet_check/es_trace.json"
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
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
tags = [f"sbiES_metm25_s0_it{n}" for n in (50, 100, 200)]
pc = {t: pred.spawn(t, "", "test_metm25") for t in tags if t not in res}
for t, c in pc.items():
    r = get(c, 4 * 3600); log("predicted", t, "nu s68", round(r["nu_rel_residual"]["sigma68"], 3))
    e = get(ev.spawn("ft1p5_full_c1", t, f"tr_{t}"), 3600)
    res[t] = {"nu_s68": r["nu_rel_residual"]["sigma68"], "bias_pct": e["model"]["calibrated"]["rel_bias_pct"]}
    log("bias", t, round(res[t]["bias_pct"], 2)); json.dump(res, open(OUT, "w"), indent=1)
log("TRACE DONE")
