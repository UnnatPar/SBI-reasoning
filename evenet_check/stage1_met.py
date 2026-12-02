"""SBI-DGPO stage 1 (MET-scale nuisance, templates MET x 0.75/1/1.25; targets -25% and -12.5%): JES templates (train run_0-1 at -5/0/+5%), shifted unlabeled targets (val at +2.5%, +5%),
classifiers C_A/C_B, dataset-level P_A on each target (and on nominal val as a check: should prefer alpha = 0).
    python stage1_cls.py      -> results/evenet_check/stage1_met.json, stage1.log
"""
import json, time
import modal
mk = modal.Function.from_name("evenet-check", "make_jes")
tc = modal.Function.from_name("evenet-check", "train_cls")
po = modal.Function.from_name("evenet-check", "posterior")
OUT = "results/evenet_check/stage1_met.json"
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
res = {"make": {}}
jobs = [("train", "train_metm25", -0.25, 2), ("train", "train_metp25", 0.25, 2), ("val", "val_metm25", -0.25, 0), ("val", "val_metm125", -0.125, 0)]
import subprocess
have = set(subprocess.run(["modal", "volume", "ls", "evenet", "data"], capture_output=True, text=True).stdout.split())
calls = {d: mk.spawn(s, d, x, n, "met") for s, d, x, n in jobs if f"data/{d}" not in have}
for d, c in calls.items():
    res["make"][d] = get(c, 3 * 3600); log("made", d, json.dumps(res["make"][d])[:400])
res["cls"] = get(tc.spawn(["train_metm25", "train", "train_metp25"], "met25"), 2 * 3600); log("cls", json.dumps(res["cls"]))
json.dump(res, open(OUT, "w"), indent=1)
for t in ("val", "val_metm25", "val_metm125"):
    res[f"pa_{t}"] = get(po.spawn("met25", t), 3600); log("posterior", t, json.dumps(res[f"pa_{t}"]))
    json.dump(res, open(OUT, "w"), indent=1)
log("STAGE1 DONE")
