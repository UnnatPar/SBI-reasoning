"""Training-set-size scan (scripts/trainsize_scan.py) on Modal: one CPU call per (seed, size).

    modal deploy scripts/modal_trainsize.py
    python scripts/modal_trainsize.py spawn        # ids -> outputs/trainsize/calls.txt
    modal volume get trainsize / outputs/trainsize --force
    python scripts/trainsize_scan.py analyze
"""

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SIZES = [1000, 3000, 10000, 30000, 100000, 300000]
SEEDS = [int(x) for x in __import__("os").environ.get("TS_SEEDS", "0,1,2,3,4").split(",")]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "numpy>=2.0", "pyyaml", "scipy", "matplotlib")
         .add_local_dir(ROOT / "scripts", "/repo/scripts", ignore=["__pycache__"])
         .add_local_dir(ROOT / "sbi_reasoning", "/repo/sbi_reasoning", ignore=["__pycache__"])
         .add_local_dir(ROOT / "config", "/repo/config"))
volume = modal.Volume.from_name("trainsize", create_if_missing=True)
app = modal.App("trainsize", image=image)


@app.function(cpu=8, memory=16384, timeout=2 * 3600, volumes={"/vol": volume}, max_containers=3)
def run(seed: int, n: int, sub: str = "", extra: tuple = ()) -> None:
    import os
    import subprocess
    out = f"/vol/{sub}" if sub else "/vol"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/run_s{seed}_n{n}.log", "w") as log:
        subprocess.run(["python", "/repo/scripts/trainsize_scan.py", "run", "--seed", str(seed), "--n", str(n),
                        "--out", out, *extra], check=True, cwd="/repo", stdout=log, stderr=subprocess.STDOUT)
    volume.commit()


if __name__ == "__main__" and sys.argv[1:] == ["spawn"]:
    f = modal.Function.from_name("trainsize", "run")
    ids = [f"{s} {n} {f.spawn(s, n).object_id}" for s in SEEDS for n in SIZES]
    out = ROOT / "outputs" / "trainsize"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calls.txt").write_text("\n".join(ids) + "\n")
    print(len(ids), "spawned")


@app.function(cpu=2, volumes={"/vol": volume}, timeout=600)
def fetch(sub: str = "") -> dict:
    """Result JSONs as {name: text}; a fallback when `modal volume get` cannot reach the storage host."""
    volume.reload()
    return {p.name: p.read_text() for p in Path("/vol", sub).glob("trainsize_s*_n*.json")}


if __name__ == "__main__" and sys.argv[1:2] == ["spawn_scaled"]:
    # energy-scaling-prior curve: python scripts/modal_trainsize.py spawn_scaled -> volume trainsize:/scaled
    f = modal.Function.from_name("trainsize", "run")
    import json, subprocess  # list the volume via the control plane: no container needed
    ls = subprocess.run(["modal", "volume", "ls", "trainsize", "/scaled", "--json"], capture_output=True, text=True)
    done = {Path(x["filename"]).name for x in json.loads(ls.stdout or "[]")}
    calls = [f.spawn(s, n, "scaled", ("--scaled",)).object_id for s in (0, 1, 2) for n in (3000, 30000, 100000, 300000)
             if f"trainsize_s{s}_n{n}.json" not in done]  # max_containers=3 on `run` keeps at most 3 boxes up
    print(len(calls), "spawned")

if __name__ == "__main__" and sys.argv[1:2] == ["fetch"]:
    sub = sys.argv[2] if len(sys.argv) > 2 else ""
    files = modal.Function.from_name("trainsize", "fetch").remote(sub)
    out = ROOT / "outputs" / ("trainsize" + (f"_{sub}" if sub else ""))
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text)
    print(len(files), "files written to", out)
