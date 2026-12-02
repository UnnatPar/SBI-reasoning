"""SBI-DGPO with label-free early stopping, MET x0.75 target (templates x0.75/1/1.25, classifiers met25).

Stopping rule (uses simulation only, never target labels):
  tau = alpha_B^true(-1) + [alpha_B^gen(nominal) - alpha_B^true(0)]
  alpha_B^true(a): mean per-event expected alpha under C_B with TRUE neutrinos, held-out template a events.
  alpha_B^gen(nominal): same statistic with the PRETRAINED model's generated neutrinos on unshifted val (lr 0 run),
  i.e. the offset generated-vs-true neutrinos give the classifier when nothing is shifted.
  During SBI-DGPO on the target, alpha_B (logged per iteration, 50-it moving average) moves from its start toward -1;
  pick the first saved checkpoint (every 50 its) at which it has reached tau. Overshoot past tau = over-correction.
Then predict the chosen checkpoint per seed on test_metm25 and compute calibrated Δ bias vs nominal c1.
GPU: at most 1 dgpo container at a time from this script (the scan holds 2 predict containers).
    -> results/evenet_check/stage3_es.json / .log
Estimate: ref ~10 min, lr-0 runs ~5 min each, 3 x 600-it DGPO ~12 min each (sequential), predicts ~36 min each."""
import json, os, subprocess, time
import statistics as st
import modal
F = {n: modal.Function.from_name("evenet-check", n) for n in ("cls_alpha", "dgpo", "predict", "shift_eval", "cat")}
OUT = "results/evenet_check/stage3_es.json"
PA_T = "1.000000,0.000000,0.000000"
CLS = ("--cls", "/vol/cls/met25.pt")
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
def hist(tag):
    return json.loads(get(F["cat"].spawn(f"/vol/runs/{tag}/dgpo_history.json", 10 ** 9), 600))
save = lambda: json.dump(res, open(OUT, "w"), indent=1)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}

# 1. references
for a, d in ((-1, "train_metm25"), (0, "train"), (1, "train_metp25")):
    k = f"ref_true_{a}"
    if k not in res:
        res[k] = get(F["cls_alpha"].spawn("met25", d), 3600); log(k, json.dumps(res[k])); save()
for k, data, pa in (("gen_nominal", "val", "0.000000,1.000000,0.000000"), ("gen_target", "val_metm25", PA_T)):
    if k not in res:
        tag = f"sbiref_{k}"
        get(F["dgpo"].spawn("ft1p5_full", tag, 40, (*CLS, "--pa", pa, "--lr", "0"), data), 3600)
        h = hist(tag)
        res[k] = {"alpha_B": st.mean(r["alpha_B"] for r in h), "sd_of_iter_means": st.pstdev([r["alpha_B"] for r in h]), "n_it": len(h)}
        log(k, json.dumps(res[k])); save()
tau = res["ref_true_-1"]["alpha_B"] + res["gen_nominal"]["alpha_B"] - res["ref_true_0"]["alpha_B"]
res["tau"] = tau; log("tau", round(tau, 4), "start (pretrained on target)", round(res["gen_target"]["alpha_B"], 4)); save()

# 2. SBI-DGPO with checkpoints every 50 its, one seed at a time
for k in (0, 1, 2):
    tag = f"sbiES_metm25_s{k}"
    if "epoch=999_dgpo.ckpt" not in ls(f"runs/{tag}/checkpoints"):
        get(F["dgpo"].spawn("ft1p5_full", tag, 600, (*CLS, "--pa", PA_T, "--seed", str(k), "--save-every", "50"), "val_metm25"), 3 * 3600)
    h = hist(tag)
    a = [r["alpha_B"] for r in h]
    ma = [st.mean(a[max(0, i - 49):i + 1]) for i in range(len(a))]
    pts = [n for n in range(50, 601, 50) if ma[n - 1] <= tau]
    stop = pts[0] if pts else 600
    res[f"s{k}"] = {"alpha_B_ma_at_saves": {n: float(ma[n - 1]) for n in range(50, 601, 50)}, "stop": stop}
    log("seed", k, "stop at", stop, "alpha_B ma", {n: round(float(ma[n - 1]), 3) for n in range(50, 601, 50)}); save()

# 3. predict chosen checkpoints, bias
for k in (0, 1, 2):
    stop = res[f"s{k}"]["stop"]
    tag = f"sbiES_metm25_s{k}" + ("" if stop == 600 else f"_it{stop}")
    if f"eval_s{k}" in res:
        continue
    if f"{tag}.pt" not in ls("results"):
        r = get(F["predict"].spawn(tag, "", "test_metm25"), 4 * 3600)
        log("predicted", tag, "nu s68", round(r["nu_rel_residual"]["sigma68"], 3))
        res[f"pred_s{k}"] = {"tag": tag, "nu_s68": r["nu_rel_residual"]["sigma68"], "pairing": r["pairing_accuracy"]}
    e = get(F["shift_eval"].spawn("ft1p5_full_c1", tag, f"s3_{tag}"), 3600)
    res[f"eval_s{k}"] = {"tag": tag, "bias_pct": e["model"]["calibrated"]["rel_bias_pct"]}
    log("bias", tag, round(e["model"]["calibrated"]["rel_bias_pct"], 2)); save()
log("STAGE3 DONE")
