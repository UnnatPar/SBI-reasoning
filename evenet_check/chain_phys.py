"""Physics prior in the training objective, scratch at 1.5%: train (physics weight 0.1, 0.3, and a second plain
scratch run for seed spread), then 2 predict replicates + ΔD each. Resumable from volume state; robust to client
connection loss (calls keep running server-side).

    python chain_phys.py out.json
"""
import json
import subprocess
import sys
import time

import modal

train = modal.Function.from_name("evenet-check", "train")
pred = modal.Function.from_name("evenet-check", "predict")
dd = modal.Function.from_name("evenet-check", "delta_d")
cat = modal.Function.from_name("evenet-check", "cat")
RUNS = {"scratch_phys01": 0.1, "scratch_phys03": 0.3, "scratch_b": 0.0}
REPS = ("_p1", "_p2")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ls(path):
    r = subprocess.run(["modal", "volume", "ls", "evenet", path], capture_output=True, text=True)
    return set(x.strip().split("/")[-1] for x in r.stdout.splitlines())


def wait(call, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            return call.get(timeout=60)
        except TimeoutError:
            pass
        except Exception as e:  # noqa: BLE001
            if not any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")):
                raise
            log("retry", type(e).__name__)
            time.sleep(10)
    raise TimeoutError(call.object_id)


trained = {t for t in RUNS if any(f.startswith("epoch=") for f in ls(f"runs/{t}/checkpoints"))}
tc = {t: train.spawn(t, 0.0051, "none", 300, w) for t, w in RUNS.items() if t not in trained}
log("training", list(tc), "already", sorted(trained), {t: c.object_id for t, c in tc.items()})
out = {}
pending = list(RUNS)
pc, dc = {}, {}
while pending:
    for t in list(pending):
        if t in tc:
            try:
                tc[t].get(timeout=0)
                log("trained", t)
                del tc[t]
            except TimeoutError:
                continue
            except Exception as e:  # noqa: BLE001
                if any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")):
                    continue
                log("TRAIN FAILED", t, str(e)[-2000:])
                pending.remove(t)
                continue
        if t not in pc:
            if tc:  # keep GPU boxes <= 2-3: predict only once all training is done
                continue
            pc[t] = {r: pred.spawn(t, r) for r in REPS}
            log("predict spawned", t)
        for r, c in pc[t].items():
            k = t + r
            if k in dc or k in out:
                continue
            try:
                res = c.get(timeout=0)
                log("predicted", k, "pairing", round(res["pairing_accuracy"], 4), "nu s68",
                    round(res["nu_rel_residual"]["sigma68"], 3), "mW s68", round(res["pred_assign"]["mW"]["sigma68"], 1))
                dc[k] = dd.spawn(k)
            except TimeoutError:
                pass
            except Exception as e:  # noqa: BLE001
                if not any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")):
                    log("PREDICT FAILED", k, str(e)[-1500:])
                    out[k] = {"error": str(e)[-500:]}
        for r in REPS:
            k = t + r
            if k in dc and k not in out:
                try:
                    d = dc[k].get(timeout=0)
                    c = d["model"]["concurrence"]
                    d["precision"] = 100 * (c["uncertainty_up"] + c["uncertainty_down"]) / 2 / c["value"]
                    out[k] = d
                    log("deltad", k, f"{d['precision']:.3f}%")
                    json.dump(out, open(sys.argv[1], "w"), indent=1)
                except TimeoutError:
                    pass
                except Exception as e:  # noqa: BLE001
                    if not any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")):
                        log("DELTAD FAILED", k, str(e)[-1500:])
                        out[k] = {"error": str(e)[-500:]}
        if all(t + r in out for r in REPS):
            pending.remove(t)
    time.sleep(60)
log("CHAIN DONE", {k: round(v.get("precision", -1), 3) for k, v in out.items()})
