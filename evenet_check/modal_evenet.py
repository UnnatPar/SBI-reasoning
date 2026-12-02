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
         .add_local_file(HERE / "phys_loss.py", "/opt/EveNet-Full/phys_loss.py", copy=True)
         .add_local_file(HERE / "phys_patch.py", "/opt/phys_patch.py", copy=True)
         .run_commands("python /opt/phys_patch.py /opt/EveNet-Full")  # inert unless PHYS_W > 0
         .add_local_file(HERE / "analyze_pred.py", "/opt/analyze_pred.py")
         .add_local_file(HERE / "constraints_check.py", "/opt/constraints_check.py")
         .add_local_file(HERE / "project_met.py", "/opt/project_met.py")
         .add_local_file(HERE / "jes_shift.py", "/opt/jes_shift.py")
         .add_local_file(HERE / "sbi_cls.py", "/opt/TT2L/sbi_cls.py")
         .add_local_file(HERE / "dgpo_evenet.py", "/opt/TT2L/dgpo_evenet.py"))
# ROOT + RooUnfold for the authors' unfolding (analysis_core/unfold.py), CPU only
root_image = (modal.Image.micromamba(python_version="3.11")
              .micromamba_install("root=6.32", "cmake", "make", "cxx-compiler", "git", "pandas", "scipy", "awkward",
                                  "vector", "uproot", "matplotlib", "pytorch-cpu", channels=["conda-forge"])
              .run_commands("git clone --depth 1 https://gitlab.cern.ch/RooUnfold/RooUnfold.git /opt/RooUnfold",
                            "cd /opt/RooUnfold && mkdir build && cd build && cmake .. && make -j8",
                            "git clone --depth 1 https://github.com/EveNet-HEP/TT2L-QC-Study.git /opt/TT2L",
                            "sed -i 's|\"../RooUnfold/build/libRooUnfold.dylib\"|\"/opt/RooUnfold/build/libRooUnfold.so\"|' /opt/TT2L/analysis_core/unfold.py")
              .add_local_file(HERE / "run_shift.py", "/opt/TT2L/run_shift.py")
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


@app.function(gpu=["A100", "H100", "L40S"], cpu=8, memory=65536, timeout=3 * 3600, volumes={"/vol": volume}, max_containers=2)
def predict(tag: str, rep: str = "", data: str = "test_small") -> dict:
    """tag zeroshot_<full|ssl>: pretrained weights loaded by shape-validated safe load, no training.
    Any other tag: the fine-tuned checkpoint dir /vol/runs/<tag>/checkpoints."""
    import os
    os.makedirs("/vol/results", exist_ok=True)
    zeroshot = tag.startswith("zeroshot_")
    best = None
    if not zeroshot:  # the best checkpoint (top_k=1, named epoch=...), not last.ckpt written after early-stopping patience
        import glob
        best = sorted(glob.glob(f"/vol/runs/{tag}/checkpoints/epoch=*.ckpt"))[-1]
    volume.reload()
    edits = {"platform.data_parquet_dir": f"{DATA}/{data}", "platform.number_of_workers": 1,
             "platform.resources_per_worker": {"CPU": 8, "GPU": 1}, "platform.batch_size": 1024,
             "options.prediction.output_dir": "/vol/results", "options.prediction.filename": f"{tag}{rep}.pt",
             "options.Dataset.normalization_file": f"{DATA}/train/normalization.pt",
             "options.Training.model_checkpoint_load_path": best,
             "options.Training.pretrain_model_load_path": CKPTS[tag.split("_", 1)[1]] if zeroshot else None}
    import yaml  # also save the raw event conditions (MET, met_phi, ...) for project_met.py
    ex = yaml.safe_load(open("/opt/TT2L/examples/Predict_example.yaml"))["options"]["prediction"].get("extra_save") or []
    edits["options.prediction.extra_save"] = list(ex) + ["conditions"]
    out = f"{tag}{rep}"  # rep: replicate suffix, same model, fresh sampling noise
    cfg = f"/opt/TT2L/predict_{out}.yaml"
    _yaml("Predict_example.yaml", edits, cfg)
    _run(["python", "/opt/EveNet-Full/scripts/predict.py", cfg], f"/vol/results/{out}_predict.log")
    _run(["python", "/opt/analyze_pred.py", f"/vol/results/{out}.pt", f"/vol/results/{out}.json"],
         f"/vol/results/{out}_analyze.log")
    return json.load(open(f"/vol/results/{out}.json"))


@app.function(gpu="A100", cpu=8, memory=65536, timeout=8 * 3600, volumes={"/vol": volume}, max_containers=2)
def train(tag: str, limit: float, init: str, epochs: int = 300, phys_w: float = 0.0, phys_terms: str = "w,t,met") -> str:
    """Fine-tune on a fraction `limit` of the TT2L training set, from `init` in {full, ssl, none}, with the paper's
    learning rates (head 5e-5; body 5e-6 when pretrained, 5e-5 from scratch). phys_w > 0 adds the physics-prior term
    (phys_loss.py) to the neutrino loss in training."""
    import os
    os.environ["PHYS_W"], os.environ["PHYS_TERMS"] = str(phys_w), phys_terms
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


@app.function(gpu="A100", cpu=8, memory=65536, timeout=6 * 3600, volumes={"/vol": volume}, max_containers=2)
def dgpo(tag_in: str, tag_out: str, iterations: int = 600, extra: tuple = (), data: str = "val") -> str:
    """Per-event mass-reward DGPO on the neutrino head of /vol/runs/<tag_in> (best checkpoint), unlabeled TT2L val
    events; writes /vol/runs/<tag_out>/checkpoints/epoch=999_dgpo.ckpt for predict()."""
    import glob
    import os
    os.makedirs(f"/vol/runs/{tag_out}/checkpoints", exist_ok=True)
    best = sorted(glob.glob(f"/vol/runs/{tag_in}/checkpoints/epoch=*.ckpt"))[-1]
    volume.reload()
    edits = {"platform.data_parquet_dir": f"{DATA}/{data}", "platform.number_of_workers": 1,
             "platform.resources_per_worker": {"CPU": 8, "GPU": 1}, "platform.batch_size": 128,
             "options.Dataset.normalization_file": f"{DATA}/train/normalization.pt",
             "options.Training.model_checkpoint_load_path": best, "options.Training.pretrain_model_load_path": None}
    cfg = f"/opt/TT2L/dgpo_{tag_out}.yaml"
    _yaml("Predict_example.yaml", edits, cfg)
    _run(["python", "dgpo_evenet.py", cfg, best, f"/vol/runs/{tag_out}/checkpoints/epoch=999_dgpo.ckpt",
          "--iterations", str(iterations), "--log", f"/vol/runs/{tag_out}/dgpo_history.json", *extra],
         f"/vol/runs/{tag_out}/dgpo.log")
    return tag_out


@app.function(cpu=4, memory=32768, volumes={"/vol": volume}, timeout=1800)
def constraints(tag: str) -> str:
    """Momentum-balance / ttbar-system diagnostics of /vol/results/<tag>.pt (constraints_check.py)."""
    import subprocess
    r = subprocess.run(["python", "/opt/constraints_check.py", f"/vol/results/{tag}.pt", f"/vol/results/{tag}_constraints.json"],
                       capture_output=True, text=True)
    volume.commit()
    return r.stdout[-12000:] + r.stderr[-4000:]


@app.function(cpu=4, memory=32768, volumes={"/vol": volume}, timeout=1800, max_containers=2)
def project(tag: str) -> dict:
    """Hard MET constraint on /vol/results/<tag>.pt -> /vol/results/<tag>_metproj.pt (project_met.py), plus the
    mass/residual summary of the projected file (analyze_pred.py)."""
    import subprocess
    volume.reload()
    r = subprocess.run(["python", "/opt/project_met.py", f"/vol/results/{tag}.pt", f"/vol/results/{tag}_metproj.pt"],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
    a = subprocess.run(["python", "/opt/analyze_pred.py", f"/vol/results/{tag}_metproj.pt", f"/vol/results/{tag}_metproj.json"],
                       capture_output=True, text=True, cwd="/opt")
    volume.commit()
    summ = json.load(open(f"/vol/results/{tag}_metproj.json")) if not a.returncode else {"err": a.stderr[-2000:]}
    return {"met": json.loads(r.stdout.strip().splitlines()[-1]),
            "analyze": {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.startswith("hist")})
                        for k, v in summ.items()}}


@app.function(cpu=8, memory=65536, volumes={"/vol": volume}, timeout=3600, max_containers=2)
def make_jes(src: str, dst: str, s: float, nfiles: int = 0, kind: str = "jes") -> list:
    """JES-shifted copy of /vol/data/<src> -> /vol/data/<dst> (jes_shift.py, with its assertions)."""
    import sys as _s
    _s.path.insert(0, "/opt")
    import jes_shift
    volume.reload()
    stats = jes_shift.main(f"{DATA}/{src}", f"{DATA}/{dst}", s, nfiles, kind)
    volume.commit()
    return stats


@app.function(gpu="A10G", cpu=8, memory=65536, timeout=2 * 3600, volumes={"/vol": volume}, max_containers=2)
def train_cls(dirs: list, out: str, n: int = 300000) -> dict:
    """C_A, C_B on JES templates /vol/data/<dirs> (order alpha = -1, 0, +1) -> /vol/cls/<out>.pt (sbi_cls.py)."""
    import os
    import sys as _s
    _s.path.insert(0, "/opt/TT2L")
    import sbi_cls
    volume.reload()
    os.makedirs("/vol/cls", exist_ok=True)
    r = sbi_cls.train([f"{DATA}/{d}" for d in dirs], f"/vol/cls/{out}.pt", n)
    volume.commit()
    return r


@app.function(gpu="A10G", cpu=8, memory=65536, timeout=3600, volumes={"/vol": volume}, max_containers=2)
def posterior(cls: str, target: str) -> dict:
    """Dataset-level P_A of the unlabeled target /vol/data/<target> under C_A (sbi_cls.dataset_posterior)."""
    import sys as _s
    _s.path.insert(0, "/opt/TT2L")
    import sbi_cls
    volume.reload()
    return sbi_cls.dataset_posterior(f"/vol/cls/{cls}.pt", f"{DATA}/{target}")


@app.function(gpu="A10G", cpu=8, memory=65536, timeout=3600, volumes={"/vol": volume}, max_containers=2)
def cls_alpha(cls: str, template: str, skip: int = 300000, n: int = 100000) -> dict:
    """Held-out template reference alpha under C_A / C_B with true neutrinos (sbi_cls.template_alpha)."""
    import sys as _s
    _s.path.insert(0, "/opt/TT2L")
    import sbi_cls
    volume.reload()
    return sbi_cls.template_alpha(f"/vol/cls/{cls}.pt", f"{DATA}/{template}", skip, n)


@app.function(image=root_image, cpu=8, memory=65536, timeout=4 * 3600, volumes={"/vol": volume}, max_containers=2)
def shift_eval(nominal: str, target: str, out: str) -> dict:
    """Δ bias: unfold /vol/results/<target>.pt with the response from /vol/results/<nominal>.pt (run_shift.py)."""
    import os
    import subprocess
    volume.reload()
    os.makedirs("/tmp/work", exist_ok=True)
    subprocess.run("cp -r /opt/TT2L/* /tmp/work/", shell=True, check=True)
    log = f"/vol/results/{out}_shift.log"
    with open(log, "w") as f:
        r = subprocess.run(["python", "run_shift.py", f"/vol/results/{nominal}.pt", f"/vol/results/{target}.pt",
                            f"/vol/results/{out}_shift.json"], cwd="/tmp/work", stdout=f, stderr=subprocess.STDOUT)
    volume.commit()
    if r.returncode:
        raise RuntimeError(open(log).read()[-4000:])
    return json.load(open(f"/vol/results/{out}_shift.json"))


@app.function(cpu=4, memory=32768, volumes={"/vol": volume}, timeout=1800)
def peek(pattern: str = "val/*.parquet", code: str = "") -> str:
    """Column names, shapes and a few stats of the first parquet file matching pattern; optional extra code with df."""
    import glob
    import io
    import contextlib
    import numpy as np
    import pandas as pd
    f = sorted(glob.glob(f"{DATA}/{pattern}"))[0]
    df = pd.read_parquet(f)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f, df.shape)
        print(list(df.columns))
        if code:
            exec(code, {"df": df, "np": np, "pd": pd})
    return buf.getvalue()


@app.function(cpu=1, volumes={"/vol": volume}, timeout=300)
def cat(path: str, tail: int = 20000) -> str:
    """Read a volume file through a container (`modal volume get` cannot reach the storage host from the laptop)."""
    volume.reload()
    return open(path, errors="replace").read()[-tail:]


@app.function(cpu=4, memory=32768, volumes={"/vol": volume}, timeout=1800)
def compare_ckpts(a: str, b: str) -> dict:
    """Max |diff| per top-level module between checkpoints a and b, for state_dict and ema_state_dict, and between
    a's state_dict and a's EMA weights."""
    import torch
    A, B = torch.load(a, map_location="cpu", weights_only=False), torch.load(b, map_location="cpu", weights_only=False)

    def diff(x, y, strip=("", "")):
        out = {}
        for k, v in x.items():
            k2 = k.replace(strip[0], strip[1], 1)
            if k2 in y and torch.is_tensor(v) and v.shape == y[k2].shape:
                m = k.replace("model.", "").split(".")[0]
                out[m] = max(out.get(m, 0.0), float((v.float() - y[k2].float()).abs().max()))
        return out
    ema = A.get("ema_state_dict", {})
    detail = [(k, list(v.shape), str(v.dtype), float((v.float() - B["state_dict"][k].float()).abs().max()),
               k.replace("model.", "", 1) in ema)
              for k, v in A["state_dict"].items() if ".Assignment." in k or k.startswith("model.Assignment")
              if k in B["state_dict"] and float((v.float() - B["state_dict"][k].float()).abs().max()) > 0]
    return {"assignment_diff_keys": detail[:40], "keys_a": list(A.keys()), "sd_a_vs_b": diff(A["state_dict"], B["state_dict"]),
            "ema_a_vs_b": diff(A.get("ema_state_dict", {}), B.get("ema_state_dict", {})),
            "sd_a_vs_ema_a": diff(A["state_dict"], A.get("ema_state_dict", {}), ("model.", ""))}


@app.function(image=root_image, cpu=8, memory=65536, timeout=4 * 3600, volumes={"/vol": volume}, max_containers=2)
def delta_d(tag: str) -> dict:
    """The authors' ΔD analysis (truth_ana / Get_ana_data / unfolding_process) on /vol/results/<tag>.pt."""
    import os
    import subprocess
    volume.reload()  # warm containers otherwise miss files written after they started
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
    elif cmd == "constraints":
        print(modal.Function.from_name("evenet-check", "constraints").remote(sys.argv[2]))
    elif cmd == "peek":
        print(modal.Function.from_name("evenet-check", "peek").remote(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""))
    elif cmd == "cat":
        print(modal.Function.from_name("evenet-check", "cat").remote(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20000))
    elif cmd == "dgpo":
        print(modal.Function.from_name("evenet-check", "dgpo").spawn(sys.argv[2], sys.argv[3], int(sys.argv[4]),
                                                                     tuple(sys.argv[5:])).object_id)
    elif cmd == "deltad":
        print(json.dumps(modal.Function.from_name("evenet-check", "delta_d").spawn(sys.argv[2]).get(timeout=4 * 3600), indent=1))
    elif cmd == "train":
        epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 300
        phys_w = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
        print(modal.Function.from_name("evenet-check", "train").spawn(sys.argv[2], float(sys.argv[3]), sys.argv[4], epochs,
                                                                      phys_w).object_id)
