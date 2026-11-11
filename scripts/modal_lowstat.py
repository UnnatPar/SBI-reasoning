"""Low-statistics study (results/lowstat/DESIGN.md) on Modal: one call per (seed, SBI template size).

    modal deploy scripts/modal_lowstat.py
    python scripts/modal_lowstat.py spawn          # 5 sizes x 3 seeds, ids -> outputs/lowstat/calls.txt
    modal volume get lowstat / outputs/lowstat     # when done

CPU containers (8 cores): the account's GPU slots were saturated by other apps on 2026-11-11 and GPU calls queued
for 45+ min. The models are small MLPs, so CPU is adequate. Results go to volume `lowstat`.
"""

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SIZES = [1000, 3000, 10000, 30000, 100000]
SEEDS = [0, 1, 2]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "numpy>=2.0", "pyyaml", "scipy", "matplotlib", "python-dotenv", "wandb")
         .add_local_dir(ROOT / "scripts", "/repo/scripts", ignore=["__pycache__"])
         .add_local_dir(ROOT / "sbi_reasoning", "/repo/sbi_reasoning", ignore=["__pycache__"])
         .add_local_dir(ROOT / "config", "/repo/config"))
volume = modal.Volume.from_name("lowstat", create_if_missing=True)
app = modal.App("lowstat", image=image)


@app.function(cpu=8, memory=16384, timeout=4 * 3600, volumes={"/vol": volume})
def run(seed: int, n: int) -> None:
    import subprocess
    cmd = ["python", "/repo/scripts/reco_inference.py", "--seed", str(seed), "--n-sbi-template", str(n),
           "--sources", "oracle,sft,truth_dgpo", "--skip-hist", "--visible-raw", "--early-stop", "--tag-n",
           "--out", "/vol"]
    with open(f"/vol/run_s{seed}_n{n}.log", "w") as log:
        subprocess.run(cmd, check=True, cwd="/repo", stdout=log, stderr=subprocess.STDOUT)
    volume.commit()


if __name__ == "__main__" and sys.argv[1:] == ["spawn"]:
    f = modal.Function.from_name("lowstat", "run")
    ids = [f"{s} {n} {f.spawn(s, n).object_id}" for s in SEEDS for n in SIZES]
    out = ROOT / "outputs" / "lowstat"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calls.txt").write_text("\n".join(ids) + "\n")
    print("\n".join(ids))
