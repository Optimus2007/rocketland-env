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
    .env(
        {
            "HF_HOME": "/hf",
            "VLLM_LOGGING_LEVEL": "WARNING",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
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
    # Follow ups after A gamed the prediction reward (8 Dec 2026), 3 h of training each.
    # D: prediction and calibration paid only as skill over the constant speed guess.
    "D": {
        "train": "--steps 400 --time-budget-s 10800",
        "rewards": "skill",
        "n_states": 3000,
        "evals": [
            ("rl_single_D_skill", "Qwen3-1.7B + GRPO, skill reward", True, "easy medium", 50)
        ],
    },
    # E: A's rewards, advantages scaled by one std per step instead of per group.
    "E": {
        "train": "--steps 400 --time-budget-s 10800 --adv-norm batch",
        "rewards": "all",
        "n_states": 3000,
        "evals": [
            (
                "rl_single_E_batchnorm",
                "Qwen3-1.7B + GRPO, all rewards, batch norm",
                True,
                "easy medium",
                50,
            )
        ],
    },
    # F: everything together. Skill reward, batch scaling, and the action held 3 s.
    "F": {
        "train": "--steps 400 --time-budget-s 10800 --adv-norm batch --hold-s 3",
        "rewards": "skill",
        "n_states": 3000,
        "evals": [
            (
                "rl_single_F_skill_hold3",
                "Qwen3-1.7B + GRPO, skill reward, 3 s hold, batch norm",
                True,
                "easy medium",
                50,
            )
        ],
    },
}


# Every run here is from before v1.0, so the jobs pin the prompt and results format they used.
PROMPT_V0 = "--prompt-version v0"
EVAL_V0 = "--prompt-version v0 --score-version v0"


def sh(cmd: str, t_start: float, check: bool = True) -> int:
    t0 = time.time()
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd="/root")
    print(
        f"[exit {r.returncode}, {time.time() - t0:.0f}s, "
        f"total {(time.time() - t_start) / 3600:.2f}h]",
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
            f"python -m rocketland.single_step --n {plan['n_states']} --seed 0 --out {states} "
            f"{PROMPT_V0}",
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
            f"--dtype bfloat16 {EVAL_V0}",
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


@app.function(
    image=image,
    gpu="L4",
    timeout=3 * 3600,  # hard stop, about $2.40 on an L4, so a hang can't eat the budget
    volumes={"/out": vol, "/hf": hf_cache},
)
def multiturn(init_run: str, steps: int = 30) -> None:
    """Stage 3: the repo's multi turn GRPO (train/grpo.py) on the short tier, starting from a
    Stage 1 adapter, then full flights on easy and medium."""
    t_start = time.time()
    out = f"/out/C_from_{init_run}"
    os.makedirs(out, exist_ok=True)
    init = f"/out/{init_run}/train/adapter_final"
    if not os.path.exists(f"{out}/grpo/adapter_final"):
        shutil.rmtree(f"{out}/grpo", ignore_errors=True)
        sh(
            f"python -m train.grpo --model {MODEL} --tier short --steps {steps} "
            "--seeds-per-step 4 --group-size 8 --turns-per-episode 4 --eval-every 1000 "
            f"--eval-episodes 20 --lr 1e-5 --max-new-tokens 256 --init-adapter {init} "
            f"--dtype bfloat16 {PROMPT_V0} --out {out}/grpo",
            t_start,
            check=False,
        )
        vol.commit()
    name = f"rl_multiturn_from_{init_run}"
    if os.path.isdir(f"{out}/grpo/adapter_final") and not os.path.exists(
        f"{out}/results/{name}.json"
    ):
        sh(
            f"python -m train.eval_local --model {MODEL} --adapter {out}/grpo/adapter_final "
            f"--label 'Qwen3-1.7B + single step GRPO ({init_run}) + multi turn GRPO' "
            f"--run-name {name} --tiers easy medium --n 50 --max-tokens 256 --out-root {out} "
            f"--dtype bfloat16 {EVAL_V0}",
            t_start,
            check=False,
        )
    shutil.rmtree(f"{out}/grpo/adapters", ignore_errors=True)
    vol.commit()
    print("all done", (time.time() - t_start) / 3600, "h", flush=True)


@app.function(
    image=image,
    gpu="H100",
    timeout=5 * 3600,  # hard stop, about $20 at most, so a hang can't eat the budget
    volumes={"/out": vol, "/hf": hf_cache},
)
def curriculum(
    name: str = "R", train_args: str = "--time-budget-s 9000", init: str = "", flights: bool = True
) -> None:
    """Reverse curriculum multi turn GRPO (train/grpo_curriculum.py), then 50 easy and 50
    medium full flights. Starts from the SFT adapter on Hugging Face (Qwen3-1.7B that
    copied the scripted pilot), or from ``init``, an adapter folder on the volume such as
    ``R2_init`` (put there with ``modal volume put``)."""
    from huggingface_hub import snapshot_download

    t_start = time.time()
    out = f"/out/{name}"
    os.makedirs(out, exist_ok=True)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", t_start)
    sft = snapshot_download(
        "kungfupanda12/rocketland-qwen3-1.7b", allow_patterns=["sft/*"], cache_dir="/hf/hub"
    )
    init = f"/out/{init}" if init else f"{sft}/sft"
    if not os.path.exists(f"{out}/train/adapter_final"):
        shutil.rmtree(f"{out}/train", ignore_errors=True)
        sh(
            f"python -m train.grpo_curriculum --model {MODEL} --tier easy --init-adapter {init} "
            f"--max-new-tokens 256 --eval-every 25 --eval-episodes 20 --dtype bfloat16 "
            f"{train_args} {PROMPT_V0} --out {out}/train",
            t_start,
            check=False,
        )
        vol.commit()
    run = f"rl_curriculum_{name}"
    if (
        flights
        and os.path.isdir(f"{out}/train/adapter_final")
        and not os.path.exists(f"{out}/results/{run}.json")
    ):
        sh(
            f"python -m train.eval_local --model {MODEL} --adapter {out}/train/adapter_final "
            f"--label 'Qwen3-1.7B SFT + reverse curriculum GRPO' --run-name {run} "
            f"--tiers easy medium --n 50 --max-tokens 256 --out-root {out} --dtype bfloat16 "
            f"{EVAL_V0}",
            t_start,
            check=False,
        )
    shutil.rmtree(f"{out}/train/adapters", ignore_errors=True)
    vol.commit()
    print("all done", (time.time() - t_start) / 3600, "h", flush=True)


@app.local_entrypoint()
def main(
    run: str = "smoke",
    plan_override: str = "",
    stage3_from: str = "",
    curriculum_name: str = "",
    curriculum_args: str = "--time-budget-s 9000",
    curriculum_init: str = "",
    curriculum_flights: bool = True,
) -> None:
    if curriculum_name:
        curriculum.remote(curriculum_name, curriculum_args, curriculum_init, curriculum_flights)
    elif stage3_from:
        multiturn.remote(stage3_from)
    else:
        job.remote(run, plan_override)
