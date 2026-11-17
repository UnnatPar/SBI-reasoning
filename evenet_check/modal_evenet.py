"""EveNet TT2L check on Modal: does EveNet's neutrino reconstruction already respect m_W = 80.4 and m_t = 172.5 GeV?

    modal deploy evenet_check/modal_evenet.py
    python evenet_check/modal_evenet.py download                  # TT2L train/val, one test file, both checkpoints
    python evenet_check/modal_evenet.py predict zeroshot_full      # pretrained full model, no fine-tuning
    python evenet_check/modal_evenet.py train ft1p5_full 0.015 full    # fine-tune 1.5%, from pretrained
    python evenet_check/modal_evenet.py train ft1p5_scratch 0.015 none # 1.5%, from scratch
    python evenet_check/modal_evenet.py predict <train tag>         # after training

Uses the authors' Docker image (avencast1994/evenet:1.5) and code (EveNet-Full + Core, TT2L-QC-Study configs).
One GPU container per call, max_containers=2. Results: volume `evenet`, /vol/results/<tag>.json.
"""

import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
image = (modal.Image.from_registry("avencast1994/evenet:1.5")
         .apt_install("git")
         .run_commands("git clone --depth 1 https://github.com/EveNet-HEP/EveNet-Full.git /opt/EveNet-Full",
                       "rm -rf /opt/EveNet-Full/evenet && git clone --depth 1 https://github.com/EveNet-HEP/Core.git /opt/EveNet-Full/evenet",
                       "git clone --depth 1 https://github.com/EveNet-HEP/TT2L-QC-Study.git /opt/TT2L")
         .pip_install("huggingface_hub")
         .add_local_file(HERE / "analyze_pred.py", "/opt/analyze_pred.py"))
# ROOT + RooUnfold for the authors' unfolding (analysis_core/unfold.py), CPU only
root_image = (modal.Image.micromamba(python_version="3.11")
              .micromamba_install("root=6.32", "cmake", "make", "cxx-compiler", "git", "pandas", "scipy", "awkward",
                                  "vector", "uproot", "matplotlib", "pytorch-cpu", channels=["conda-forge"])
              .run_commands("git clone --depth 1 https://gitlab.cern.ch/RooUnfold/RooUnfold.git /opt/RooUnfold",
                            "cd /opt/RooUnfold && mkdir build && cd build && cmake .. && make -j8",
                            "git clone --depth 1 https://github.com/EveNet-HEP/TT2L-QC-Study.git /opt/TT2L",
                            "sed -i 's|\"../RooUnfold/build/libRooUnfold.dylib\"|\"/opt/RooUnfold/build/libRooUnfold.so\"|' /opt/TT2L/analysis_core/unfold.py")
              .add_local_file(HERE / "run_deltad.py", "/opt/TT2L/run_deltad.py"))
volume = modal.Volume.from_name("evenet", create_if_missing=True)
app = modal.App("evenet-check", image=image)
DATA, CKPT = "/vol/data", "/vol/ckpt"
CKPTS = {"full": f"{CKPT}/checkpoints.20M.a4.last.ckpt", "ssl": f"{CKPT}/SSL.20M.last.ckpt", "none": None}


@app.function(cpu=4, memory=16384, timeout=3 * 3600, volumes={"/vol": volume})
def download() -> str:
    import os
    import shutil
    from huggingface_hub import hf_hub_download, snapshot_download
    snapshot_download("Avencast/EveNet-TT2L-QuantumCorrelation", repo_type="dataset", local_dir=DATA,
                      allow_patterns=["train/*", "val/*", "test/data_test_run_2.parquet", "test/*.pt", "test/*.json",
                                      "test/*.txt"])
    small = f"{DATA}/test_small"
    os.makedirs(small, exist_ok=True)
    for f in os.listdir(f"{DATA}/test"):
        shutil.copy(f"{DATA}/test/{f}", small)
    for name in ("checkpoints.20M.a4.last.ckpt", "SSL.20M.last.ckpt"):
        hf_hub_download("Avencast/EveNet", name, local_dir=CKPT)
    volume.commit()
    return "\n".join(f"{p} {p.stat().st_size / 1e6:.0f} MB" for p in Path("/vol").rglob("*") if p.is_file())


def _yaml(example: str, edits: dict, path: str) -> None:
    import yaml
    cfg = yaml.safe_load(open(f"/opt/TT2L/examples/{example}"))

    def put(d, keys, v):
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = v
    for k, v in edits.items():
        put(cfg, k.split("."), v)
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)


def _run(cmd: list, log: str) -> None:
    import os
    import subprocess
    env = {**os.environ, "PYTHONPATH": "/opt/EveNet-Full:" + os.environ.get("PYTHONPATH", ""), "WANDB_MODE": "offline",
           "WANDB_API_KEY": "0" * 40, "WANDB_DIR": "/tmp/wandb"}  # train.py asserts a key; offline: nothing is sent
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd="/opt/TT2L", env=env, stdout=f, stderr=subprocess.STDOUT)
    volume.commit()
    if r.returncode:
        raise RuntimeError(f"{cmd} failed, see {log}:\n" + open(log).read()[-4000:])


@app.function(gpu="A100", cpu=8, memory=65536, timeout=3 * 3600, volumes={"/vol": volume}, max_containers=2)
def predict(tag: str) -> dict:
    """tag zeroshot_<full|ssl>: pretrained weights loaded by shape-validated safe load, no training.
    Any other tag: the fine-tuned checkpoint dir /vol/runs/<tag>/checkpoints."""
    import os
    os.makedirs("/vol/results", exist_ok=True)
    zeroshot = tag.startswith("zeroshot_")
    best = None
    if not zeroshot:  # the best checkpoint (top_k=1, named epoch=...), not last.ckpt written after early-stopping patience
        import glob
        best = sorted(glob.glob(f"/vol/runs/{tag}/checkpoints/epoch=*.ckpt"))[-1]
    edits = {"platform.data_parquet_dir": f"{DATA}/test_small", "platform.number_of_workers": 1,
             "platform.resources_per_worker": {"CPU": 8, "GPU": 1}, "platform.batch_size": 1024,
             "options.prediction.output_dir": "/vol/results", "options.prediction.filename": f"{tag}.pt",
             "options.Dataset.normalization_file": f"{DATA}/train/normalization.pt",
             "options.Training.model_checkpoint_load_path": best,
             "options.Training.pretrain_model_load_path": CKPTS[tag.split("_", 1)[1]] if zeroshot else None}
    cfg = f"/opt/TT2L/predict_{tag}.yaml"
    _yaml("Predict_example.yaml", edits, cfg)
    _run(["python", "/opt/EveNet-Full/scripts/predict.py", cfg], f"/vol/results/{tag}_predict.log")
    _run(["python", "/opt/analyze_pred.py", f"/vol/results/{tag}.pt", f"/vol/results/{tag}.json"],
         f"/vol/results/{tag}_analyze.log")
    return json.load(open(f"/vol/results/{tag}.json"))


@app.function(gpu="A100", cpu=8, memory=65536, timeout=8 * 3600, volumes={"/vol": volume}, max_containers=2)
def train(tag: str, limit: float, init: str, epochs: int = 300) -> str:
    """Fine-tune on a fraction `limit` of the TT2L training set, from `init` in {full, ssl, none}, with the paper's
    learning rates (head 5e-5; body 5e-6 when pretrained, 5e-5 from scratch)."""
    import os
    os.makedirs(f"/vol/runs/{tag}", exist_ok=True)
    body_lr = 5e-5 if init == "none" else 5e-6
    edits = {"platform.data_parquet_dir": f"{DATA}/train", "platform.data_parquet_val_dir": f"{DATA}/val",
             "platform.number_of_workers": 1, "platform.resources_per_worker": {"CPU": 8, "GPU": 1},
             "logger.wandb": {"project": "evenet-check", "run_name": tag, "tags": ["TT2L"]}, "logger.local.save_dir": f"/vol/runs/{tag}/logs",
             "options.Training.total_epochs": epochs, "options.Training.epochs": epochs,
             "options.Training.model_checkpoint_save_path": f"/vol/runs/{tag}/checkpoints",
             "options.Training.pretrain_model_load_path": CKPTS[init],
             "options.Training.learning_rate_body": body_lr,
             "options.Training.Components.GlobalEmbedding.learning_rate": body_lr,
             "options.Training.Components.PET.learning_rate": body_lr,
             "options.Training.Components.ObjectEncoder.learning_rate": body_lr,
             "options.Dataset.dataset_limit": limit, "options.Dataset.dataset_limit_apply_to_val_set": True,
             "options.Dataset.normalization_file": f"{DATA}/train/normalization.pt"}
    cfg = f"/opt/TT2L/train_{tag}.yaml"
    _yaml("Train_example.yaml", edits, cfg)
    _run(["python", "/opt/EveNet-Full/scripts/train.py", cfg], f"/vol/runs/{tag}/train.log")
    return tag


@app.function(image=root_image, cpu=8, memory=65536, timeout=4 * 3600, volumes={"/vol": volume}, max_containers=2)
def delta_d(tag: str) -> dict:
    """The authors' ΔD analysis (truth_ana / Get_ana_data / unfolding_process) on /vol/results/<tag>.pt."""
    import os
    import subprocess
    os.makedirs("/tmp/work", exist_ok=True)
    subprocess.run("cp -r /opt/TT2L/* /tmp/work/", shell=True, check=True)
    log = f"/vol/results/{tag}_deltad.log"
    with open(log, "w") as f:
        r = subprocess.run(["python", "run_deltad.py", f"/vol/results/{tag}.pt", f"/vol/results/{tag}_deltad.json"],
                           cwd="/tmp/work", stdout=f, stderr=subprocess.STDOUT)
    volume.commit()
    if r.returncode:
        raise RuntimeError(open(log).read()[-4000:])
    return json.load(open(f"/vol/results/{tag}_deltad.json"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "download":
        print(modal.Function.from_name("evenet-check", "download").remote())
    elif cmd == "predict":
        r = modal.Function.from_name("evenet-check", "predict").spawn(sys.argv[2]).get(timeout=3 * 3600)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.startswith("hist")})
                          for k, v in r.items()}, indent=1))
    elif cmd == "deltad":
        print(json.dumps(modal.Function.from_name("evenet-check", "delta_d").spawn(sys.argv[2]).get(timeout=4 * 3600), indent=1))
    elif cmd == "train":
        epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 300
        print(modal.Function.from_name("evenet-check", "train").spawn(sys.argv[2], float(sys.argv[3]), sys.argv[4], epochs).object_id)
