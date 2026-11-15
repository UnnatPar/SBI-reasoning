"""scripts/reco_lowstat.py on Modal: one T4 call per seed, at most 3 containers.

    modal deploy scripts/modal_reco_lowstat.py
    python scripts/modal_reco_lowstat.py spawn     # seeds 0,1,2
    python scripts/modal_reco_lowstat.py fetch     # -> outputs/reco_lowstat (no `volume get`: storage host unreachable)
    python scripts/reco_lowstat.py analyze
"""

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "numpy>=2.0", "pyyaml", "scipy", "matplotlib", "python-dotenv", "wandb")
         .add_local_dir(ROOT / "scripts", "/repo/scripts", ignore=["__pycache__"])
         .add_local_dir(ROOT / "sbi_reasoning", "/repo/sbi_reasoning", ignore=["__pycache__"])
         .add_local_dir(ROOT / "config", "/repo/config"))
volume = modal.Volume.from_name("reco-lowstat", create_if_missing=True)
app = modal.App("reco-lowstat", image=image)


@app.function(gpu="T4", timeout=4 * 3600, volumes={"/vol": volume}, max_containers=3)
def run(seed: int, sub: str = "", extra: tuple = ()) -> None:
    import os
    import subprocess
    out = f"/vol/{sub}" if sub else "/vol"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/run_s{seed}.log", "w") as log:
        subprocess.run(["python", "/repo/scripts/reco_lowstat.py", "--seed", str(seed), "--out", out, *extra],
                       check=True, cwd="/repo", stdout=log, stderr=subprocess.STDOUT)
    volume.commit()


@app.function(cpu=1, volumes={"/vol": volume}, timeout=300)
def fetch(sub: str = "") -> dict:
    volume.reload()
    return {p.name: p.read_text() for p in Path("/vol", sub).glob("*") if p.suffix in (".json", ".log")}


if __name__ == "__main__" and sys.argv[1:] == ["spawn"]:
    f = modal.Function.from_name("reco-lowstat", "run")
    print([f.spawn(s).object_id for s in (0, 1, 2)])

if __name__ == "__main__" and sys.argv[1:] == ["spawn_diag"]:
    f = modal.Function.from_name("reco-lowstat", "run")
    print([f.spawn(s, "diag", ("--diag", "--sizes", "1000,3000,100000")).object_id for s in (0, 1, 2)])

if __name__ == "__main__" and sys.argv[1:] == ["spawn_event"]:
    # per-event SBI reward vs controls, per-event truth metrics: volume reco-lowstat:/event
    f = modal.Function.from_name("reco-lowstat", "run")
    print([f.spawn(s, "event", ("--arms", "sbi_dgpo,event_sbi,event_pair,event_wrong,cond")).object_id for s in (0, 1, 2)])

if __name__ == "__main__" and sys.argv[1:2] == ["fetch"]:
    sub = sys.argv[2] if len(sys.argv) > 2 else ""
    out = ROOT / "outputs" / ("reco_lowstat" + (f"_{sub}" if sub else ""))
    out.mkdir(parents=True, exist_ok=True)
    files = modal.Function.from_name("reco-lowstat", "fetch").remote(sub)
    for name, text in files.items():
        (out / name).write_text(text)
    print(len(files), "files ->", out)
