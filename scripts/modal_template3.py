"""Run scripts/template3_closure.py on Modal T4s, one call per simulation seed; results go to volume template3.

    modal deploy scripts/modal_template3.py
    python -c "import modal; f=modal.Function.from_name('template3-closure','closure'); [f.spawn(s) for s in range(3)]"
    modal volume get template3 / outputs/template3      # when done
Deployed + spawned so the runs survive the laptop sleeping (`modal run` stops the app on client disconnect).
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "numpy>=2.0", "pyyaml", "scipy", "matplotlib", "python-dotenv", "wandb")
         .add_local_dir(ROOT / "scripts", "/repo/scripts", ignore=["__pycache__"])
         .add_local_dir(ROOT / "sbi_reasoning", "/repo/sbi_reasoning", ignore=["__pycache__"])
         .add_local_dir(ROOT / "config", "/repo/config")
         .add_local_dir(ROOT / "outputs" / "reco_inference", "/data", ignore=["*.json", "*.log"]))
volume = modal.Volume.from_name("template3", create_if_missing=True)
app = modal.App("template3-closure", image=image)


@app.function(cpu=8, memory=8192, timeout=5400, volumes={"/vol": volume})
def closure(seed: int) -> None:
    import shutil
    import subprocess
    subprocess.run(["python", "/repo/scripts/template3_closure.py", "--raw", f"/data/reco_inference_raw_s{seed}.npz",
                    "--out", "/tmp/out"], check=True, cwd="/repo")
    shutil.copy("/tmp/out/template3_closure.json", f"/vol/template3_closure_s{seed}.json")
    volume.commit()
