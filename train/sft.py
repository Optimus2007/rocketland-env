"""Warm start before GRPO: teach the model the reply format and a sane flying style by
copying the scripted controller (supervised fine tuning on its flights).

    python -m train.sft --model Qwen/Qwen3-1.7B --tier short --seeds 150 --out out/sft

Why: the first GRPO run started from the plain model, which wrote almost the same reply
every turn (throttle 0.8, tilt -2, copied from the prompt's example) and never landed.
With every flight timing out, the 8 flights in a group scored nearly the same and GRPO had
nothing to compare. Copying a pilot that lands gives the model flights that sometimes
land and sometimes don't, which is exactly what GRPO needs to learn from.

The demonstrations are built through the same TextInterface the model uses, so the
prompts are exactly what it will see later, and each reply goes through the real parser.
Only flights that landed are kept. The controller's predictions come from a copy of the
sim, so they are perfect; we write a confidence of ``--confidence`` (not 1) and let the
calibration reward tune it during GRPO.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from baselines.pd_controller import PDController
from rocketland.config import (
    PROMPT_VERSIONS,
    TIERS,
    TRAIN_SEEDS,
    PromptConfig,
    SimConfig,
    TierConfig,
)
from rocketland.episode import EpisodeStepper, PolicyOutput


@dataclass
class Demo:
    messages: list[dict]
    reply: str


def format_reply(out: PolicyOutput, confidence: float) -> str:
    """The controller's action written the way the prompt asks a model to write it."""
    assert out.prediction is not None and out.target_tilt_deg is not None
    return json.dumps(
        {
            "predict": {
                "alt_m": round(out.prediction.alt_m, 1),
                "vz_mps": round(out.prediction.vz_mps, 1),
                "confidence": confidence,
            },
            "throttle": round(out.throttle, 2),
            "tilt_deg": round(out.target_tilt_deg, 1),
        }
    )


def pd_demos(
    tier: TierConfig,
    seeds: list[int],
    confidence: float = 0.8,
    cfg: SimConfig | None = None,
    prompt_cfg: PromptConfig | None = None,
) -> tuple[list[Demo], dict]:
    """Fly the scripted controller (tilt mode) through the text interface on each seed.

    Returns the (messages, reply) pairs of the flights that landed, and a small summary.
    """
    from rocketland.text_interface import TextInterface

    cfg = cfg or SimConfig()
    prompt_cfg = prompt_cfg or PromptConfig()
    demos: list[Demo] = []
    outcomes: dict[str, int] = {}
    for seed in seeds:
        stepper = EpisodeStepper(tier, seed, cfg=cfg)
        iface = TextInterface(tier, cfg, prompt_cfg)
        pd = PDController(tilt_mode=True)
        turns: list[Demo] = []
        while not stepper.done:
            inp = stepper.policy_input()
            obs = iface.observation(inp)
            msgs = iface.messages(obs)
            reply = format_reply(pd(inp), confidence)
            # the reply goes through the same parser as a model's, rounding included
            rec = stepper.apply(iface.to_output(reply, obs))
            iface.remember(rec)
            turns.append(Demo(msgs, reply))
        result = stepper.finish()
        outcomes[result.outcome.value] = outcomes.get(result.outcome.value, 0) + 1
        if result.success:
            demos.extend(turns)
    return demos, {"seeds": len(seeds), "outcomes": outcomes, "turns": len(demos)}


def train(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from train.grpo import lora_config

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tier = TIERS[args.tier]
    seeds = rng.sample(list(TRAIN_SEEDS), args.seeds)
    prompt_cfg = PromptConfig(prompt_version=args.prompt_version)
    demos, info = pd_demos(tier, seeds, confidence=args.confidence, prompt_cfg=prompt_cfg)
    print(f"demos: {json.dumps(info)} [{time.time() - t0:.0f}s]", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype) if device != "cpu" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    from peft import get_peft_model

    model = get_peft_model(base, lora_config(args.lora_rank, args.lora_alpha))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device != "cpu" and args.dtype == "float16")

    samples = []
    for d in demos:
        prompt = tok.apply_chat_template(
            d.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = [*tok(d.reply, add_special_tokens=False)["input_ids"], tok.eos_token_id]
        samples.append((p_ids, c_ids))

    if args.max_samples:
        samples = samples[: args.max_samples]
    total_updates = max(1, args.epochs * -(-len(samples) // args.batch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: min(1.0, (u + 1) / 10) * max(0.0, 1 - u / total_updates)
    )
    model.train()
    update, running = 0, []
    for epoch in range(args.epochs):
        rng.shuffle(samples)
        for i in range(0, len(samples), args.batch):
            batch = samples[i : i + args.batch]
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for p_ids, c_ids in batch:
                ids = torch.tensor([p_ids + c_ids], device=device)
                k = len(c_ids)
                with torch.autocast(device.split(":")[0], dtype=dtype, enabled=device != "cpu"):
                    logits = model(input_ids=ids, logits_to_keep=k + 1).logits[0, :-1]
                logp = torch.log_softmax(logits.float(), dim=-1)
                nll = -logp.gather(-1, ids[0, -k:, None]).squeeze(-1).mean()
                scaler.scale(nll / len(batch)).backward()
                loss_sum += float(nll.detach())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            update += 1
            running.append(loss_sum / len(batch))
            if update % 10 == 0 or update == total_updates:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "update": update,
                            "of": total_updates,
                            "loss": round(sum(running) / len(running), 4),
                            "s": round(time.time() - t0),
                        }
                    ),
                    flush=True,
                )
                running = []
    model.save_pretrained(out / "adapter")
    (out / "sft_info.json").write_text(json.dumps({**info, **vars(args)}, indent=2) + "\n")
    print(f"done, adapter in {out / 'adapter'} [{time.time() - t0:.0f}s]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--tier", default="short", choices=list(TIERS))
    ap.add_argument("--seeds", type=int, default=150, help="training seeds to fly")
    ap.add_argument("--confidence", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-samples", type=int, default=0, help="cap, for smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default="v1")
    ap.add_argument("--out", required=True)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
