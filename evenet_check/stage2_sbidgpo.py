"""SBI-DGPO stage 2: adapt pretrained ft1p5_full on an unlabeled JES-shifted target with the proposal's reward, then
measure Δ bias on held-out shifted test events (response from the nominal prediction ft1p5_full_c1).

Arms per target (tgt in jesp25, jesp5):
  base      ft1p5_full, no adaptation (step 0 file + extra replicates)
  sbi_s{k}  SBI-DGPO seeds k = 0..2 (reward sum P_A log C_B, P_A from stage1.json for val_<tgt>)
  mass      the earlier mass-reward DGPO model (dgpo2_full), as a non-SBI adaptation control
Resumable from volume state; robust to client connection loss. GPU calls capped by max_containers=2.

    python stage2_sbidgpo.py jesp25 [iterations]     -> results/evenet_check/stage2_<tgt>.json / .log
"""
import json
import subprocess
import sys
import time

import modal

TGT = sys.argv[1]
ITS = int(sys.argv[2]) if len(sys.argv) > 2 else 600
CLS = sys.argv[3] if len(sys.argv) > 3 else "jes5"
S1 = sys.argv[4] if len(sys.argv) > 4 else "results/evenet_check/stage1.json"
SEEDS = (0, 1, 2)
dg = modal.Function.from_name("evenet-check", "dgpo")
pred = modal.Function.from_name("evenet-check", "predict")
ev = modal.Function.from_name("evenet-check", "shift_eval")
OUT = f"results/evenet_check/stage2_{TGT}.json"
pa = json.load(open(S1))[f"pa_val_{TGT}"]["P_A"]
PA = ",".join(f"{p:.6f}" for p in pa)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ls(path):
    r = subprocess.run(["modal", "volume", "ls", "evenet", path], capture_output=True, text=True)
    return set(x.strip().split("/")[-1] for x in r.stdout.splitlines())


def get(c, t):
    t0 = time.time()
    while True:
        try:
            return c.get(timeout=60)
        except TimeoutError:
            if time.time() - t0 > t:
                raise
        except Exception as e:  # noqa: BLE001
            if not any(s in str(e) + type(e).__name__ for s in ("Jwt", "jwt", "Connection", "Stream", "Terminated")):
                raise
            log("retry", type(e).__name__)
            time.sleep(10)


log("target", TGT, "P_A", PA, "iterations", ITS)
res = json.load(open(OUT)) if __import__("os").path.exists(OUT) else {}
# 1. SBI-DGPO adaptations (2 at a time by max_containers)
runs = {f"sbidgpo_{TGT}_s{k}": k for k in SEEDS}
have = {t for t in runs if "epoch=999_dgpo.ckpt" in ls(f"runs/{t}/checkpoints")}
dc = {t: dg.spawn("ft1p5_full", t, ITS, ("--cls", f"/vol/cls/{CLS}.pt", "--pa", PA, "--seed", str(k)), f"val_{TGT}")
      for t, k in runs.items() if t not in have}
log("dgpo spawned", list(dc), "already", sorted(have))
for t, c in dc.items():
    get(c, 6 * 3600)
    log("adapted", t)
# 2. predictions on the shifted test set: SBI seeds, 2 more baseline replicates, mass-DGPO control
files = ls("results")
preds = {f"{t}": (t, "") for t in runs}
preds.update({f"ft1p5_full_{TGT}": ("ft1p5_full", f"_{TGT}"), f"ft1p5_full_{TGT}_r2": ("ft1p5_full", f"_{TGT}_r2"), f"ft1p5_full_{TGT}_r3": ("ft1p5_full", f"_{TGT}_r3"),
              f"dgpo2_full_{TGT}": ("dgpo2_full", f"_{TGT}")})
pc = {k: pred.spawn(tag, rep, f"test_{TGT}") for k, (tag, rep) in preds.items() if f"{k}.pt" not in files}
for k, c in pc.items():
    r = get(c, 3 * 3600)
    log("predicted", k, "pairing", round(r["pairing_accuracy"], 4), "nu s68", round(r["nu_rel_residual"]["sigma68"], 3),
        "mW s68", round(r["pred_assign"]["mW"]["sigma68"], 1))
# 3. Δ bias with the nominal response
keys = list(preds)
ec = {k: ev.spawn("ft1p5_full_c1", k, f"s2_{k}") for k in keys if k not in res}
for k, c in ec.items():
    r = get(c, 3600)
    res[k] = r
    s = r["model"]["shifted"]
    log("shift", k, f"Delta {s['Delta']:.4f} truth {s['Delta_truth']:.4f} bias {s['rel_bias_pct']:+.2f}% "
        f"({s['bias_over_sigma']:+.2f} sigma) precision {s['precision_pct']:.2f}%")
    json.dump(res, open(OUT, "w"), indent=1)
log("STAGE2 DONE")
