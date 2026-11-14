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


@app.function(cpu=8, memory=16384, timeout=2 * 3600, volumes={"/vol": volume})
def run(seed: int, n: int) -> None:
    import subprocess
    with open(f"/vol/run_s{seed}_n{n}.log", "w") as log:
        subprocess.run(["python", "/repo/scripts/trainsize_scan.py", "run", "--seed", str(seed), "--n", str(n),
                        "--out", "/vol"], check=True, cwd="/repo", stdout=log, stderr=subprocess.STDOUT)
    volume.commit()


if __name__ == "__main__" and sys.argv[1:] == ["spawn"]:
    f = modal.Function.from_name("trainsize", "run")
    ids = [f"{s} {n} {f.spawn(s, n).object_id}" for s in SEEDS for n in SIZES]
    out = ROOT / "outputs" / "trainsize"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calls.txt").write_text("\n".join(ids) + "\n")
    print(len(ids), "spawned")


@app.function(cpu=2, volumes={"/vol": volume}, timeout=600)
def fetch() -> dict:
    """Result JSONs as {name: text}; a fallback when `modal volume get` cannot reach the storage host."""
    return {p.name: p.read_text() for p in Path("/vol").glob("trainsize_s*_n*.json")}


if __name__ == "__main__" and sys.argv[1:] == ["fetch"]:
    files = modal.Function.from_name("trainsize", "fetch").remote()
    out = ROOT / "outputs" / "trainsize"
    for name, text in files.items():
        (out / name).write_text(text)
    print(len(files), "files written to", out)
