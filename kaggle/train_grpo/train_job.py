"""Kaggle job: GRPO debug run on the short tier, then evaluate the adapter (M3).

Pushed with `kaggle kernels push -p kaggle/train_grpo`. Everything lands in
/kaggle/working/out: metrics.jsonl, transcripts, adapters, eval replays and results.
"""

import shutil
import subprocess

REPO = "https://github.com/Optimus2007/rocketland-env"
WORK = "/kaggle/working"
SRC = f"{WORK}/rocketland-env"
OUT = f"{WORK}/out"
MODEL = "Qwen/Qwen3-1.7B"
TRAIN_ARGS = "--tier short --steps 60 --seeds-per-step 4 --group-size 8 --eval-every 10"


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
cap = subprocess.run(
    "nvidia-smi --query-gpu=compute_cap --format=csv,noheader",
    shell=True, capture_output=True, text=True,
).stdout.split()[0]
dtype = "bfloat16" if float(cap) >= 8.0 else "float16"

shutil.rmtree(SRC, ignore_errors=True)
sh(f"git clone --depth 1 {REPO} {SRC}")
sh(f"cd {SRC} && git log --oneline -1")
sh("pip install -q vllm peft")
sh(f"pip install -q --no-deps -e {SRC}")

sh(f"cd {SRC} && python -m train.grpo --model {MODEL} {TRAIN_ARGS} --dtype {dtype} --out {OUT}/grpo")
sh(
    f"cd {SRC} && python -m train.eval_local --model {MODEL} --adapter {OUT}/grpo/adapter_final "
    f"--label 'Qwen3-1.7B + GRPO' --tiers short easy --n 200 --out-root {OUT} --dtype {dtype}"
)
shutil.rmtree(f"{OUT}/grpo/adapters", ignore_errors=True)  # keep only the final adapter
shutil.rmtree(SRC, ignore_errors=True)
sh(f"du -sh {OUT}")
