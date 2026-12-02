"""Resume the hard-MET chain from what is on the volume (the local client of chain_metproj.py lost its connection;
spawned Modal calls kept running). For each tag: wait for <tag>.pt, project if needed, ΔD if needed, collect.

    python resume_metproj.py out.json
"""
import json
import subprocess
import sys
import time

import modal

proj = modal.Function.from_name("evenet-check", "project")
dd = modal.Function.from_name("evenet-check", "delta_d")
cat = modal.Function.from_name("evenet-check", "cat")
TAGS = [t + r for t in ("ft1p5_full", "dgpo2_full") for r in ("_c1", "_c2", "_c3")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def files():
    r = subprocess.run(["modal", "volume", "ls", "evenet", "results"], capture_output=True, text=True)
    return set(x.strip().split("/")[-1] for x in r.stdout.splitlines())


def get(call, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            return call.get(timeout=60)
        except TimeoutError:
            pass
        except Exception as e:  # noqa: BLE001  connection loss / JWT expiry: the call keeps running server-side
            if "Error" in type(e).__name__ and "Remote" in type(e).__name__:
                raise
            if not any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")):
                raise
            log("retry", type(e).__name__)
            time.sleep(10)
    raise TimeoutError


out, calls, t0 = {}, {}, time.time()
while len(out) < len(TAGS) and time.time() - t0 < 4 * 3600:
    f = files()
    for t in TAGS:
        if t in out or t in calls and calls[t][0] == "dd":
            continue
        if f"{t}_metproj_deltad.json" in f:
            d = json.loads(cat.remote(f"/vol/results/{t}_metproj_deltad.json", 10 ** 7))
            out[t] = d
        elif f"{t}_metproj.pt" in f and t not in calls:
            calls[t] = ("dd", dd.spawn(t + "_metproj"))
            log("deltad spawned", t)
        elif f"{t}.pt" in f and t not in calls and f"{t}_metproj.pt" not in f:
            log("projected", t, json.dumps(get(proj.spawn(t), 1800)["met"]))
    for t, (_, c) in list(calls.items()):
        if t in out:
            continue
        try:
            out[t] = c.get(timeout=0)
        except TimeoutError:
            pass
        except Exception as e:  # noqa: BLE001
            log("poll", t, type(e).__name__, str(e)[:200], "-> respawn next loop")
            del calls[t]  # e.g. a stale warm container; a fresh one after the 2-min sleep picks up new code
    for t, d in out.items():
        c = d["model"]["concurrence"]
        d["precision"] = 100 * (c["uncertainty_up"] + c["uncertainty_down"]) / 2 / c["value"]
    log("done", {t: round(d["precision"], 3) for t, d in out.items()})
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    time.sleep(120)
log("CHAIN DONE")
