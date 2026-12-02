"""Kaggle job: time every setup step and a tiny eval, to find what's slow."""

import shutil
import subprocess
import time

REPO = "https://github.com/Optimus2007/rocketland-env"
SRC = "/kaggle/working/rocketland-env"
OUT = "/kaggle/working/out"


def sh(cmd: str, timeout: int = 1800) -> None:
    t0 = time.time()
    print(f"\n$ {cmd}", flush=True)
    try:
        subprocess.run(cmd, shell=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"!! timed out after {timeout}s", flush=True)
    print(f"[{time.time() - t0:.0f}s]", flush=True)


sh(
    "nvidia-smi; python --version; "
    "pip show torch transformers 2>/dev/null | grep -E '^(Name|Version)'"
)
shutil.rmtree(SRC, ignore_errors=True)
sh(f"git clone --depth 1 {REPO} {SRC}")
sh("pip install --only-binary :all: -q vllm", timeout=1500)
sh("pip show vllm torch | grep -E '^(Name|Version)'")
sh(f"pip install -q --no-deps -e {SRC}")
sh(
    f"cd {SRC} && python -m train.eval_local --model Qwen/Qwen3-1.7B --tiers short --n 20 "
    f"--out-root {OUT} --run-name diag --dtype float16",
    timeout=2400,
)
shutil.rmtree(SRC, ignore_errors=True)
