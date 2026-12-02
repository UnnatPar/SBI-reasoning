"""Hard-MET test: predict (with raw conditions saved) x3 replicates for the original and mass-DGPO models, project
onto MET (project_met.py), ΔD on the projected files. First replicate runs alone as a smoke test.

    python chain_metproj.py out.json
"""
import json
import sys
import time

import modal

pred = modal.Function.from_name("evenet-check", "predict")
proj = modal.Function.from_name("evenet-check", "project")
dd = modal.Function.from_name("evenet-check", "delta_d")
TAGS, REPS = ("ft1p5_full", "dgpo2_full"), ("_c1", "_c2", "_c3")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(call, timeout):
    t0 = time.time()
    while True:
        try:
            return call.get(timeout=60)
        except TimeoutError:
            if time.time() - t0 > timeout:
                raise
        except Exception as e:  # noqa: BLE001  JWT expiry during long waits
            if "Jwt" not in str(e) and "jwt" not in str(e):
                raise
            log("retry after", type(e).__name__)


out = {}
first = TAGS[0] + REPS[0]
get(pred.spawn(TAGS[0], REPS[0]), 3600)
out[first] = {"project": proj.remote(first)}
log("smoke", first, json.dumps(out[first]["project"]["met"]))
pj = {(t, r): pred.spawn(t, r) for t in TAGS for r in REPS if t + r != first}
dj = {first: dd.spawn(first + "_metproj")}
for (t, r), j in pj.items():
    get(j, 3600)
    out[t + r] = {"project": proj.remote(t + r)}
    log("projected", t + r, json.dumps(out[t + r]["project"]["met"]))
    dj[t + r] = dd.spawn(t + r + "_metproj")
for k, j in dj.items():
    d = get(j, 4 * 3600)
    c = d["model"]["concurrence"]
    out[k]["deltad"] = d
    out[k]["precision"] = 100 * (c["uncertainty_up"] + c["uncertainty_down"]) / 2 / c["value"]
    log("deltad", k, f"{out[k]['precision']:.3f}%")
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
log("CHAIN DONE")
