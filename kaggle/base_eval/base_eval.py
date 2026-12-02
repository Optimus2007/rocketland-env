"""Kaggle job: measure the base models before any training (M3 step one).

Pushed with `kaggle kernels push -p kaggle/base_eval`. Clones the public repo, installs
vLLM, evaluates each model on the short and easy tiers, and leaves results and replays
in /kaggle/working/out for `kaggle kernels output`.
"""

import os
import shutil
import subprocess
import time

REPO = "https://github.com/Optimus2007/rocketland-env"
WORK = "/kaggle/working"
SRC = f"{WORK}/rocketland-env"
OUT = f"{WORK}/out"
MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B-Instruct-2507"]
RUNS = [("short", 200), ("easy", 100)]  # (tier, episodes); a T4 is slow on long easy flights


def sh(cmd: str) -> None:
    t0 = time.time()
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
    print(f"[{time.time() - t0:.0f}s]", flush=True)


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
sh("pip install --only-binary :all: -q vllm")
sh(f"pip install -q --no-deps -e {SRC}")

os.makedirs(OUT, exist_ok=True)
for model in MODELS:
    for tier, n in RUNS:
        name = model.split("/")[-1].replace("-", "_") + f"_{tier}"
        sh(
            f"cd {SRC} && python -m train.eval_local --model {model} --tiers {tier} --n {n} "
            f"--out-root {OUT} --dtype {dtype} --run-name m3_base_{name}"
        )

shutil.rmtree(SRC, ignore_errors=True)  # keep the output small: results and replays only
sh(f"du -sh {OUT} && ls {OUT}/results")
