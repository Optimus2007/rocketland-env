"""Single step GRPO runs on Modal, one L4 GPU per run.

    modal run --detach cloud/modal_rl.py --run smoke
    modal run --detach cloud/modal_rl.py --run A      # all rewards
    modal run --detach cloud/modal_rl.py --run B      # no prediction reward, plus base model eval
    modal volume get rocketland-rl A ./out_A          # fetch results

Same steps as the Kaggle job (kaggle/rl_single/make_kernel.py): build the state dataset,
train, then fly full episodes with vLLM. Kaggle was queued for a long time on the night
of 8 Dec 2026, so the runs moved here. Outputs go to the volume ``rocketland-rl``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time

import modal

app = modal.App("rocketland-rl")
vol = modal.Volume.from_name("rocketland-rl", create_if_missing=True)
hf_cache = modal.Volume.from_name("rocketland-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers>=4.56,<5", "peft>=0.17,<0.18", "numpy")
    .env({"HF_HOME": "/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_python_source("rocketland", "baselines", "train")
)

MODEL = "Qwen/Qwen3-1.7B"
PLANS = {
    "smoke": {
        "train": "--steps 3 --prompts-per-step 4 --group-size 4 --eval-states 16 --eval-every 3",
        "rewards": "all",
        "n_states": 200,
        "evals": [("rl_smoke", "smoke", True, "easy", 2)],
    },
    "A": {
        "train": "--steps 400 --time-budget-s 16200",
        "rewards": "all",
        "n_states": 3000,
        "evals": [
            (
                "rl_single_A_all_rewards",
                "Qwen3-1.7B + single step GRPO, all rewards",
                True,
                "easy medium",
                50,
            )
        ],
    },
    "B": {
        "train": "--steps 400 --time-budget-s 16200",
        "rewards": "no_prediction",
        "n_states": 3000,
        "evals": [
            (
                "rl_single_B_no_prediction",
                "Qwen3-1.7B + single step GRPO, no prediction reward",
                True,
                "easy medium",
                50,
            ),
            ("rl_base_qwen3_1.7b", "Qwen3-1.7B, no training", False, "easy medium", 50),
        ],
    },
}


def sh(cmd: str, t_start: float, check: bool = True) -> int:
    t0 = time.time()
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd="/root")
    print(
        f"[exit {r.returncode}, {time.time() - t0:.0f}s, total {(time.time() - t_start) / 3600:.2f}h]",
        flush=True,
    )
    if check and r.returncode:
        raise SystemExit(r.returncode)
    return r.returncode


@app.function(
    image=image,
    gpu="L4",
    timeout=24 * 3600,
    volumes={"/out": vol, "/hf": hf_cache},
)
def job(run: str, plan_override: str = "") -> None:
    plan = dict(PLANS[run])
    if plan_override:
        plan.update(json.loads(plan_override))
    t_start = time.time()
    out = f"/out/{run}"
    os.makedirs(out, exist_ok=True)
    sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv", t_start)
    sh("pip list 2>/dev/null | grep -iE '^(vllm|torch|transformers|peft) '", t_start, False)
    states = f"{out}/states.jsonl"
    if not os.path.exists(states):
        sh(
            f"python -m rocketland.single_step --n {plan['n_states']} --seed 0 --out {states}",
            t_start,
        )
    timings: dict = {}
    if not os.path.exists(f"{out}/train/adapter_final"):
        shutil.rmtree(f"{out}/train", ignore_errors=True)  # a fresh run, never a half one
        rc = sh(
            f"python -m train.grpo_single --data {states} --rewards {plan['rewards']} "
            f"--dtype bfloat16 {plan['train']} --out {out}/train",
            t_start,
            check=False,
        )
        timings["train_exit"] = rc
        vol.commit()
    timings["train_end_h"] = (time.time() - t_start) / 3600
    for name, label, use_adapter, tiers, n in plan["evals"]:
        if os.path.exists(f"{out}/results/{name}.json"):
            continue
        adapter = f"--adapter {out}/train/adapter_final " if use_adapter else ""
        if use_adapter and not os.path.isdir(f"{out}/train/adapter_final"):
            print("no adapter, skipping", name, flush=True)
            continue
        t0 = time.time()
        sh(
            f"python -m train.eval_local --model {MODEL} {adapter}--label '{label}' "
            f"--run-name {name} --tiers {tiers} --n {n} --max-tokens 256 --out-root {out} "
            f"--dtype bfloat16",
            t_start,
            check=False,
        )
        timings[name + "_s"] = time.time() - t0
        vol.commit()
    ad = f"{out}/train/adapters"
    if os.path.isdir(ad):
        steps = sorted(os.listdir(ad))
        keep = set(steps[::50]) | set(steps[-1:])
        for s in steps:
            if s not in keep:
                shutil.rmtree(os.path.join(ad, s))
    timings["total_h"] = (time.time() - t_start) / 3600
    with open(f"{out}/timings.json", "w") as f:
        json.dump(timings, f, indent=2)
    vol.commit()
    print("all done", json.dumps(timings), flush=True)


@app.local_entrypoint()
def main(run: str = "smoke", plan_override: str = "") -> None:
    job.remote(run, plan_override)
