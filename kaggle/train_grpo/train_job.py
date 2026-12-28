"""Kaggle job (M3): warm start by copying the scripted pilot, then GRPO, then evaluate
the base model, the warm start and the GRPO model on the same 100 held out flights.

The first GRPO run started from the plain model and learned nothing: it wrote almost the
same reply every turn, every flight timed out, and GRPO had no differences to learn from.

Pushed with `kaggle kernels push -p kaggle/train_grpo`. Everything lands in
/kaggle/working/out: metrics.jsonl, transcripts, adapters, eval replays and results.
"""

import shutil
import subprocess
import time

REPO = "https://github.com/Optimus2007/rocketland-env"
WORK = "/kaggle/working"
SRC = f"{WORK}/rocketland-env"
OUT = f"{WORK}/out"
MODEL = "Qwen/Qwen3-1.7B"
V0 = "--prompt-version v0"  # this run is from before v1.0
SFT_ARGS = "--tier short --seeds 300 --epochs 1 --batch 16 --lr 1e-4 --confidence 0.8"
TRAIN_ARGS = (
    "--tier short --steps 40 --seeds-per-step 4 --group-size 8 --turns-per-episode 4 "
    "--eval-every 20 --eval-episodes 50 --lr 5e-6"
)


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
dtype = "bfloat16" if float(cap) >= 8.0 else "float16"

shutil.rmtree(SRC, ignore_errors=True)
sh(f"git clone --depth 1 {REPO} {SRC}")
sh(f"cd {SRC} && git log --oneline -1")
sh("pip install --only-binary :all: -q vllm peft")
# Kaggle ships torchao 0.10, which new peft refuses to load next to. We don't use it.
sh("pip uninstall -y -q torchao")
sh(f"pip install -q --no-deps -e {SRC}")


def evaluate(label: str, run_name: str, adapter: str = "") -> None:
    flag = f"--adapter {adapter} " if adapter else ""
    sh(
        f"cd {SRC} && python -m train.eval_local --model {MODEL} {flag}--label '{label}' "
        f"--run-name {run_name} --tiers short --n 100 --out-root {OUT} --dtype {dtype} "
        f"{V0} --score-version v0"
    )


sh(
    f"cd {SRC} && python -m train.sft --model {MODEL} {SFT_ARGS} --dtype {dtype} {V0} "
    f"--out {OUT}/sft"
)
evaluate("Qwen3-1.7B + copy scripted pilot", "m3_qwen3_1.7b_sft", f"{OUT}/sft/adapter")
sh(
    f"cd {SRC} && python -m train.grpo --model {MODEL} {TRAIN_ARGS} "
    f"--init-adapter {OUT}/sft/adapter --dtype {dtype} {V0} --out {OUT}/grpo"
)
evaluate("Qwen3-1.7B + copy + GRPO", "m3_qwen3_1.7b_sft_grpo", f"{OUT}/grpo/adapter_final")
evaluate("Qwen3-1.7B, no training", "m3_qwen3_1.7b_base")
shutil.rmtree(f"{OUT}/grpo/adapters", ignore_errors=True)  # keep only the final adapter
shutil.rmtree(SRC, ignore_errors=True)
sh(f"du -sh {OUT}")
