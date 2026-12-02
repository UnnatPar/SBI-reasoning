"""Step 0b: calibrated reco-level Δ bias (run_shift.py v2) for nominal replicates (noise floor) and JES shifts."""
import json, time
import modal
ev = modal.Function.from_name("evenet-check", "shift_eval")
T = ["ft1p5_full_c2", "ft1p5_full_c3", "ft1p5_full_jes0", "ft1p5_full_jesm5", "ft1p5_full_jesp25", "ft1p5_full_jesp5"]
res = {}
calls = {t: ev.spawn("ft1p5_full_c1", t, f"s0b_{t}") for t in T}
for t, c in calls.items():
    r = c.get(timeout=3 * 3600); res[t] = r
    print(time.strftime("%H:%M:%S"), "cal", t, json.dumps({k: {"cal": round(r[k]["calibrated"]["rel_bias_pct"], 2), "Dreco": round(r[k]["shifted"]["Delta_reco"], 4), "Dreco_nom": round(r[k]["closure"]["Delta_reco"], 4), "unf": round(r[k]["shifted"]["rel_bias_pct"], 1)} for k in ("model", "truth_nu_truth_assign")}), flush=True)
    json.dump(res, open("results/evenet_check/step0b.json", "w"), indent=1)
print("STEP0B DONE", flush=True)
