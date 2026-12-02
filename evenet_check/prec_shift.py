"""Step 1 (EveNet's test format): precision sigma_Delta/Delta with the authors' closure unfolding (run_deltad, field
model.dD_over_Dminus1_code) for pretrained ft1p5_full and mass-reward DGPO dgpo2_full on test_small with
JES x0.95/1.05 and MET x0.95/1.05. One prediction per (model, shift); nominal reference = existing c1-c3 runs.
-> results/evenet_check/prec_shift.json / .log.  Estimate: 6 predicts ~36 min each, 2 at a time -> ~2 h, ~$5."""
import json, os, subprocess, time
import modal
mk = modal.Function.from_name("evenet-check", "make_jes"); pred = modal.Function.from_name("evenet-check", "predict")
dd = modal.Function.from_name("evenet-check", "delta_d")
OUT = "results/evenet_check/prec_shift.json"
SH = {"jesm5": None, "jesp5": None, "metm5": (-0.05, "met"), "metp5": (0.05, "met")}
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
for k, v in SH.items():
    if v and f"test_{k}" not in data:
        st = get(mk.spawn("test_small", f"test_{k}", v[0], 0, v[1]), 3600); log("made", k, json.dumps(st[0]))
files = ls("results")
tags = [f"{m}_{k}" for m in ("ft1p5_full", "dgpo2_full") for k in SH]
pc = {t: pred.spawn(t.rsplit("_", 1)[0], "_" + t.rsplit("_", 1)[1], f"test_{t.rsplit('_', 1)[1]}") for t in tags if f"{t}.pt" not in files}
log("predict spawned", list(pc), "existing", [t for t in tags if t not in pc])
for t, c in pc.items():
    r = get(c, 4 * 3600); log("predicted", t, "pairing", round(r["pairing_accuracy"], 4), "nu s68", round(r["nu_rel_residual"]["sigma68"], 3))
for t in tags:
    if t in res:
        continue
    d = get(dd.spawn(t), 3600)
    res[t] = {"precision_pct": 100 * d["model"]["dD_over_Dminus1_code"], "truth_ceiling_pct": 100 * d["truth_nu_truth_assign"]["dD_over_Dminus1_code"]}
    log("precision", t, round(res[t]["precision_pct"], 3)); json.dump(res, open(OUT, "w"), indent=1)
log("PREC DONE")
