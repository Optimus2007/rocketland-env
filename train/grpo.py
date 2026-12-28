"""GRPO on RocketLand with a LoRA adapter, sized for one free Kaggle GPU.

    python -m train.grpo --model Qwen/Qwen3-1.7B --tier short --steps 100 --out out/grpo

How one step works:

1. Fly ``group_size`` episodes on each of ``seeds_per_step`` training seeds, all batched
   through vLLM with the current adapter (temperature 1 so the group explores).
2. Score each flight with the environment reward. Within a group of flights on the same
   seed, a flight's advantage is (its reward - group mean) / group std. Groups where every
   flight scored the same teach nothing and are dropped.
3. Every turn of a flight becomes one training sample (the messages the model saw and the
   reply it wrote) carrying that flight's advantage.
4. One gradient step on the LoRA weights: loss = -advantage * mean token log prob of the
   reply. With a single update per batch the PPO ratio is always 1, so clipping does
   nothing and we skip it. No KL penalty (SPEC section 10 allows zero).
5. Save the adapter and hot load it into vLLM for the next step.

The prompt drops old turns (see ``prompt.build_messages``), so an episode is not one
growing conversation. That's why each turn is its own sample instead of one long sequence.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rocketland.batch import EpisodeRun, run_batch
from rocketland.config import EVAL_SEEDS, TIERS, TRAIN_SEEDS, PromptConfig
from rocketland.stats import summarise


@dataclass
class GRPOConfig:
    model: str = "Qwen/Qwen3-1.7B"
    tier: str = "short"
    steps: int = 100
    seeds_per_step: int = 4
    group_size: int = 8
    turns_per_episode: int = 8  # sample this many turns per flight for the update (0 = all)
    lr: float = 1e-5
    lora_rank: int = 32
    lora_alpha: int = 64
    max_new_tokens: int = 200
    temperature: float = 1.0
    eval_every: int = 10
    eval_episodes: int = 50
    save_every: int = 10
    grad_clip: float = 1.0
    seed: int = 0
    vllm_memory: float = 0.0  # 0 = pick: 0.85 with a second GPU for training, else 0.5
    dtype: str = "bfloat16"  # float16 on a T4
    max_model_len: int = 4096
    init_adapter: str = ""  # start from this LoRA adapter (the SFT warm start), not from zero
    prompt_version: str = "v1"  # "v0" for the prompt every run before v1.0 used


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_config(rank: int, alpha: int):
    from peft import LoraConfig

    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float] | None:
    """(r - mean) / std within one group, or None if the group has no spread."""
    r = np.asarray(rewards, dtype=float)
    std = float(r.std())
    if std < eps:
        return None
    return list((r - r.mean()) / std)


@dataclass
class Sample:
    prompt_ids: list[int]
    completion_ids: list[int]
    advantage: float


def distinct_first_replies(runs: list[EpisodeRun]) -> float:
    """Mean number of different first-turn replies per group (1.0 means no exploration)."""
    groups: dict[int, set[str]] = {}
    for r in runs:
        if r.turns:
            groups.setdefault(r.seed, set()).add(r.turns[0].reply)
    return float(np.mean([len(g) for g in groups.values()])) if groups else 0.0


def build_samples(
    runs: list[EpisodeRun], tokenizer, group_size: int, turns_per_episode: int, rng
) -> tuple[list[Sample], int]:
    """Turn flights into training samples. Returns the samples and the groups kept."""
    by_seed: dict[int, list[EpisodeRun]] = {}
    for r in runs:
        by_seed.setdefault(r.seed, []).append(r)
    samples, kept = [], 0
    for group in by_seed.values():
        adv = group_advantages([r.reward.total for r in group])
        if adv is None:
            continue
        kept += 1
        for run, a in zip(group, adv, strict=True):
            turns = run.turns
            if turns_per_episode and len(turns) > turns_per_episode:
                turns = rng.sample(turns, turns_per_episode)
            for t in turns:
                prompt = tokenizer.apply_chat_template(
                    t.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(t.reply, add_special_tokens=False)["input_ids"]
                c_ids = [*c_ids, tokenizer.eos_token_id]
                samples.append(Sample(p_ids, c_ids, float(a)))
    return samples, kept


class Trainer:
    def __init__(self, cfg: GRPOConfig, out: Path) -> None:
        import torch
        from peft import PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM, SamplingParams

        self.torch = torch
        self.cfg = cfg
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.rng = random.Random(cfg.seed)
        dtype = getattr(torch, cfg.dtype)
        # With two GPUs (Kaggle gives two T4s) vLLM gets the first and training the second.
        two_gpus = torch.cuda.device_count() > 1
        self.device = "cuda:1" if two_gpus else "cuda:0"
        vllm_memory = cfg.vllm_memory or (0.85 if two_gpus else 0.5)

        # vLLM first, so it claims its share of the GPU before training allocates
        self.llm = LLM(
            model=cfg.model,
            enable_lora=True,
            max_lora_rank=cfg.lora_rank,
            max_loras=1,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=vllm_memory,
            dtype=cfg.dtype,
            seed=cfg.seed,
            enforce_eager=not two_gpus,  # CUDA graphs cost memory we don't have on one GPU
        )
        # No per-request seed: with one, the 8 copies of the same prompt in a group all
        # sample the exact same reply, every reward ties and GRPO has nothing to learn from.
        # The engine seed above keeps runs reproducible.
        self.sampling = SamplingParams(temperature=cfg.temperature, max_tokens=cfg.max_new_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(self.device)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        if cfg.init_adapter:
            self.model = PeftModel.from_pretrained(base, cfg.init_adapter, is_trainable=True)
        else:
            self.model = get_peft_model(base, lora_config(cfg.lora_rank, cfg.lora_alpha))
        self.model.print_trainable_parameters()
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg.dtype == "float16")
        self.lora_request = None
        self.lora_version = 0
        self.metrics_path = out / "metrics.jsonl"
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
        if cfg.init_adapter:
            self.sync_adapter(0)  # so the step 0 eval and first rollouts use the warm start

    # generation

    def generate(self, batch: list[list[dict]], temperature: float | None = None) -> list[str]:
        from vllm import SamplingParams

        prompts = [
            self.tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for m in batch
        ]
        params = self.sampling
        if temperature is not None:
            params = SamplingParams(temperature=temperature, max_tokens=self.cfg.max_new_tokens)
        outs = self.llm.generate(prompts, params, lora_request=self.lora_request, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    def sync_adapter(self, step: int) -> Path:
        from vllm.lora.request import LoRARequest

        path = self.out / "adapters" / f"step_{step:04d}"
        self.model.save_pretrained(path)
        self.lora_version += 1
        self.lora_request = LoRARequest(f"step{step}", self.lora_version, str(path))
        return path

    # learning

    def update(self, samples: list[Sample]) -> dict:
        torch = self.torch
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        n = len(samples)
        total_loss = 0.0
        autocast = torch.autocast("cuda", dtype=getattr(torch, self.cfg.dtype))
        for s in samples:
            ids = torch.tensor([s.prompt_ids + s.completion_ids], device=self.device)
            k = len(s.completion_ids)
            with autocast:
                # only the logits we need: the positions that predict the reply tokens
                logits = self.model(input_ids=ids, logits_to_keep=k + 1).logits[0, :-1]
            logp = torch.log_softmax(logits.float(), dim=-1)
            target = ids[0, -k:]
            tok_logp = logp.gather(-1, target[:, None]).squeeze(-1)
            loss = -s.advantage * tok_logp.mean() / n
            self.scaler.scale(loss).backward()
            total_loss += float(loss)
        self.scaler.unscale_(self.opt)
        params = [p for p in self.model.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip))
        self.scaler.step(self.opt)
        self.scaler.update()
        return {"loss": total_loss, "grad_norm": grad_norm, "samples": n}

    # loop

    def evaluate(self, step: int) -> dict:
        tier = TIERS[self.cfg.tier]
        seeds = list(EVAL_SEEDS)[: self.cfg.eval_episodes]
        runs = run_batch(
            lambda b: self.generate(b, temperature=0.7),
            tier,
            seeds,
            prompt_cfg=PromptConfig(prompt_version=self.cfg.prompt_version),
            run_dir=self.out / "eval" / f"step_{step:04d}",
            model_name=f"{self.cfg.model} step {step}",
        )
        s = summarise([r.result for r in runs])
        return {
            "eval_success": s["success_rate"],
            "eval_reward": s["reward"]["mean"],
            "eval_outcomes": s["outcomes"],
            "eval_hit_rate": s["prediction_hit_rate"],
            "eval_naive_hit_rate": s["naive_hit_rate"],
            "eval_format_errors": s["format_error_rate"],
        }

    def log(self, row: dict) -> None:
        with self.metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        print(json.dumps(short), flush=True)

    def train(self) -> None:
        cfg = self.cfg
        tier = TIERS[cfg.tier]
        train_seeds = list(TRAIN_SEEDS)
        self.log({"step": 0, **self.evaluate(0)})
        for step in range(1, cfg.steps + 1):
            t0 = time.time()
            seeds = self.rng.sample(train_seeds, cfg.seeds_per_step)
            runs = run_batch(
                self.generate,
                tier,
                seeds,
                samples_per_seed=cfg.group_size,
                prompt_cfg=PromptConfig(prompt_version=cfg.prompt_version),
            )
            t_roll = time.time() - t0
            samples, kept = build_samples(
                runs, self.tokenizer, cfg.group_size, cfg.turns_per_episode, self.rng
            )
            stats = {"loss": 0.0, "grad_norm": 0.0, "samples": 0}
            if samples:
                stats = self.update(samples)
                self.sync_adapter(step)
            rewards = [r.reward for r in runs]
            row = {
                "step": step,
                "reward": float(np.mean([r.total for r in rewards])),
                "landing": float(np.mean([r.landing for r in rewards])),
                "prediction": float(np.mean([r.prediction for r in rewards])),
                "calibration": float(np.mean([r.calibration for r in rewards])),
                "success": float(np.mean([r.result.success for r in runs])),
                "format_errors": float(np.mean([r.format_error_rate for r in rewards])),
                "outcomes": _count(r.result.outcome.value for r in runs),
                "groups_kept": kept,
                "distinct_first_replies": distinct_first_replies(runs),
                **stats,
                "rollout_s": round(t_roll, 1),
                "step_s": round(time.time() - t0, 1),
            }
            if step % cfg.eval_every == 0 or step == cfg.steps:
                row.update(self.evaluate(step))
            self.log(row)
            if step % 5 == 1:
                self._save_transcript(step, runs)
        self.model.save_pretrained(self.out / "adapter_final")
        print(f"done, adapter in {self.out / 'adapter_final'}")

    def _save_transcript(self, step: int, runs: list[EpisodeRun]) -> None:
        """Keep the best and worst flight of the step, so a human can read what changed."""
        ranked = sorted(runs, key=lambda r: r.reward.total)
        path = self.out / "transcripts" / f"step_{step:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        keep = []
        for r in (ranked[-1], ranked[0]):
            keep.append(
                {
                    "seed": r.seed,
                    "outcome": r.result.outcome.value,
                    "reward": r.reward.total,
                    "turns": [
                        {"observation": t.messages[-1]["content"], "reply": t.reply}
                        for t in r.turns
                    ],
                }
            )
        path.write_text(json.dumps(keep, indent=2) + "\n")


def _count(xs) -> dict:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    defaults = GRPOConfig()
    for name, value in asdict(defaults).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    ap.add_argument("--out", type=Path, required=True)
    args = vars(ap.parse_args())
    out = args.pop("out")
    Trainer(GRPOConfig(**args), out).train()


if __name__ == "__main__":
    main()
