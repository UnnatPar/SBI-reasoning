"""Wait for the momentum-term DGPO runs, then predict x3 replicates, momentum diagnostics and ΔD for each."""
import json
import sys
import modal

calls = {"dgpo3met_full": "fc-01M7QQYBE6NQNW3418ZHC8TG0R", "dgpo4mom_full": "fc-01M7QQYC1HJJERAGZJF2JQ5W3B"}
pred = modal.Function.from_name("evenet-check", "predict")
cons = modal.Function.from_name("evenet-check", "constraints")
dd = modal.Function.from_name("evenet-check", "delta_d")
for tag, cid in calls.items():
    print(tag, "dgpo done:", modal.FunctionCall.from_id(cid).get(timeout=3 * 3600), flush=True)
jobs = {(t, r): pred.spawn(t, r) for t in calls for r in ("_r1", "_r2", "_r3")}
out = {}
for (t, r), j in jobs.items():
    res = j.get(timeout=3 * 3600)
    keep = {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.startswith("hist")})
            for k, v in res.items()}
    out[t + r] = {"predict": keep}
    print(t + r, json.dumps(keep), flush=True)
dj = {k: dd.spawn(k) for k in out}
for k in out:
    out[k]["constraints"] = cons.remote(k)[-3000:]
    print(k, "constraints", out[k]["constraints"][-1500:], flush=True)
for k, j in dj.items():
    out[k]["deltad"] = j.get(timeout=4 * 3600)
    print(k, "deltad", json.dumps(out[k]["deltad"]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print("CHAIN DONE", flush=True)
