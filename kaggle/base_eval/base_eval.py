"""Kaggle job: measure the base models before any training (M3 step one).

Pushed with `kaggle kernels push -p kaggle/base_eval`. Clones the public repo, installs
vLLM, evaluates each model on the short and easy tiers, and leaves results and replays
in /kaggle/working/out for `kaggle kernels output`.
"""

import os
import shutil
import subprocess

REPO = "https://github.com/Optimus2007/rocketland-env"
WORK = "/kaggle/working"
SRC = f"{WORK}/rocketland-env"
OUT = f"{WORK}/out"
MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B-Instruct-2507"]
TIERS = "short easy"
N = 200


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
cap = subprocess.run(
    "nvidia-smi --query-gpu=compute_cap --format=csv,noheader",
    shell=True,
    capture_output=True,
    text=True,
).stdout.split()[0]
dtype = "bfloat16" if float(cap) >= 8.0 else "float16"  # T4 has no bf16

shutil.rmtree(SRC, ignore_errors=True)
sh(f"git clone --depth 1 {REPO} {SRC}")
sh(f"cd {SRC} && git log --oneline -1")
sh("pip install -q vllm")
sh(f"pip install -q --no-deps -e {SRC}")

os.makedirs(OUT, exist_ok=True)
for model in MODELS:
    sh(
        f"cd {SRC} && python -m train.eval_local --model {model} --tiers {TIERS} --n {N} "
        f"--out-root {OUT} --dtype {dtype}"
    )

shutil.rmtree(SRC, ignore_errors=True)  # keep the output small: results and replays only
sh(f"du -sh {OUT} && ls {OUT}/results")
