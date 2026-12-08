"""Single step GRPO on RocketLand states, with a LoRA adapter, sized for a free Kaggle GPU.

    python -m train.grpo_single --data out/states.jsonl --out out/A --rewards all
    python -m train.grpo_single --data out/states.jsonl --out out/B --rewards no_prediction

One step:

1. Take ``prompts_per_step`` states from the dataset. Each is the exact prompt a model
   would see at that moment of a real flight.
2. Sample ``group_size`` replies per state from the current adapter (vLLM, temperature 1).
3. Score every reply with ``rocketland.single_step.score_reply``: format, prediction,
   calibration and action (hold the action 1 s, then the scripted controller lands it).
   All parts are logged. Only the weighted parts chosen by ``--rewards`` go into the total.
4. Advantage within a group = (reward - group mean) / max(group std, std_floor). The floor
   stops tiny differences (a few kg of fuel) from being blown up to a full unit.
5. One gradient step on the LoRA weights: loss = -advantage * mean token log prob of the
   reply. One update per batch, so the PPO ratio is 1 and clipping is a no op. No KL.
6. Save the adapter and hot load it into vLLM.

Ablation: ``--rewards all`` uses every part, ``--rewards no_prediction`` drops the
prediction and calibration parts. Everything else, including the data order, is the same.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rocketland.single_step import StateSample, score_reply

REWARD_SETS = {
    # w_format, w_prediction, w_calibration, w_action
    "all": (0.1, 0.2, 0.1, 0.6),
    "no_prediction": (0.1, 0.0, 0.0, 0.6),
    # same weights, but prediction and calibration are scored as skill over the constant
    # speed guess, so making the rocket easy to predict earns nothing
    "skill": (0.1, 0.2, 0.1, 0.6),
}
SKILL_SETS = {"skill"}


@dataclass
class Config:
    model: str = "Qwen/Qwen3-1.7B"
    rewards: str = "all"
    steps: int = 150
    prompts_per_step: int = 8
    group_size: int = 8
    lr: float = 2e-5
    lora_rank: int = 16
    lora_alpha: int = 32
    max_new_tokens: int = 256
    temperature: float = 1.0
    std_floor: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    dtype: str = "float16"
    max_model_len: int = 4096
    vllm_memory: float = 0.0  # 0 = pick: 0.85 with a second GPU for training, else 0.45
    eval_every: int = 25
    eval_states: int = 128  # held out states for the single step eval
    time_budget_s: float = 0.0  # stop early (and save) after this many seconds, 0 = off
    micro_batch: int = 2  # replies per forward/backward pass, the gradient is the same
    hold_s: int = 1  # seconds the action is held before the scripted controller takes over
    # "group": (r - group mean) / max(group std, std_floor), the original GRPO scaling.
    # "batch": (r - group mean) / max(std of those over the whole step, std_floor). Groups
    # where only tiny differences exist are no longer blown up to a full unit.
    adv_norm: str = "group"


def group_advantages(rewards: list[float], std_floor: float) -> list[float] | None:
    r = np.asarray(rewards, dtype=float)
    if float(r.max() - r.min()) < 1e-6:
        return None
    return list((r - r.mean()) / max(float(r.std()), std_floor))


def batch_advantages(groups: list[list[float]], std_floor: float) -> list[list[float] | None]:
    """Center inside each group, scale by one std over the whole step."""
    centered: list[np.ndarray | None] = []
    for g in groups:
        r = np.asarray(g, dtype=float)
        centered.append(None if float(r.max() - r.min()) < 1e-6 else r - r.mean())
    live = [c for c in centered if c is not None]
    if not live:
        return [None] * len(groups)
    scale = max(float(np.concatenate(live).std()), std_floor)
    return [None if c is None else list(c / scale) for c in centered]


def load_states(path: Path) -> list[StateSample]:
    return [StateSample.from_json(line) for line in path.read_text().splitlines() if line]


def summarise_scores(scores, totals, replies) -> dict:
    """Mean of every reward part plus a few things worth watching for reward hacking."""
    n = len(scores)
    outcomes: dict[str, int] = {}
    for s in scores:
        outcomes[s.outcome] = outcomes.get(s.outcome, 0) + 1
    ok = [s for s in scores if s.format]
    return {
        "reward": float(np.mean(totals)),
        "format": float(np.mean([s.format for s in scores])),
        "prediction": float(np.mean([s.prediction for s in scores])),
        "calibration": float(np.mean([s.calibration for s in scores])),
        "prediction_skill": float(np.mean([s.prediction_skill for s in scores])),
        "calibration_skill": float(np.mean([s.calibration_skill for s in scores])),
        "skill_hit_rate": float(np.mean([s.skill_hit for s in ok])) if ok else 0.0,
        "naive_hit_rate": float(
            np.mean(
                [
                    abs(s.naive_alt_err) <= 10.0 and abs(s.naive_vz_err) <= 2.0
                    for s in ok
                    if s.naive_alt_err is not None
                ]
            )
        )
        if ok
        else 0.0,
        "median_abs_naive_vz_err": float(
            np.median([abs(s.naive_vz_err) for s in scores if s.naive_vz_err is not None])
        ),
        "action": float(np.mean([s.action for s in scores])),
        "landed_after_takeover": outcomes.get("success", 0) / n,
        "outcomes": outcomes,
        "hit_rate": float(np.mean([s.hit for s in ok])) if ok else 0.0,
        "mean_abs_alt_err": float(np.mean([abs(s.alt_err) for s in ok])) if ok else None,
        "mean_abs_vz_err": float(np.mean([abs(s.vz_err) for s in ok])) if ok else None,
        "mean_throttle": float(np.mean([s.throttle for s in scores])),
        "engine_off_frac": float(np.mean([s.throttle == 0.0 for s in scores])),
        "mean_abs_tilt": float(np.mean([abs(s.tilt) for s in ok if s.tilt is not None]))
        if ok
        else None,
        "max_tilt_frac": float(np.mean([abs(s.tilt or 0.0) >= 29.9 for s in ok])) if ok else 0.0,
        "mean_reply_chars": float(np.mean([len(r) for r in replies])),
    }


class Trainer:
    def __init__(self, cfg: Config, data: list[StateSample], out: Path) -> None:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM, SamplingParams

        self.torch = torch
        self.cfg = cfg
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.weights = REWARD_SETS[cfg.rewards]
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        # same split and same data order for every reward set, so A and B see the same states
        rng = random.Random(cfg.seed)
        order = list(range(len(data)))
        rng.shuffle(order)
        self.eval_set = [data[i] for i in order[: cfg.eval_states]]
        self.train_set = [data[i] for i in order[cfg.eval_states :]]
        self.rng = random.Random(cfg.seed + 1)

        two_gpus = torch.cuda.device_count() > 1
        self.device = "cuda:1" if two_gpus else "cuda:0"
        vllm_memory = cfg.vllm_memory or (0.85 if two_gpus else 0.45)
        self.llm = LLM(
            model=cfg.model,
            enable_lora=True,
            max_lora_rank=cfg.lora_rank,
            max_loras=1,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=vllm_memory,
            dtype=cfg.dtype,
            seed=cfg.seed,
            enforce_eager=not two_gpus,
        )
        self.SamplingParams = SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        dtype = getattr(torch, cfg.dtype)
        base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(self.device)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        lora = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base, lora)
        self.model.print_trainable_parameters()
        params = [p for p in self.model.parameters() if p.requires_grad]
        if cfg.dtype == "float16":
            # fp16 master weights underflow under AdamW, keep the trainable LoRA weights in fp32
            for p in params:
                p.data = p.data.float()
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg.dtype == "float16")
        self.lora_request = None
        self.lora_version = 0
        self.metrics = out / "metrics.jsonl"
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")

    def prompt(self, s: StateSample) -> str:
        return self.tokenizer.apply_chat_template(
            s.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def generate(self, states: list[StateSample], n: int, temperature: float):
        params = self.SamplingParams(
            n=n, temperature=temperature, max_tokens=self.cfg.max_new_tokens
        )
        outs = self.llm.generate(
            [self.prompt(s) for s in states], params, lora_request=self.lora_request, use_tqdm=False
        )
        groups = []
        for o in outs:
            g = []
            for c in o.outputs:
                ids = list(c.token_ids)
                if c.finish_reason == "stop" and (
                    not ids or ids[-1] != self.tokenizer.eos_token_id
                ):
                    ids.append(self.tokenizer.eos_token_id)
                g.append((c.text, ids))
            groups.append((list(o.prompt_token_ids), g))
        return groups

    def score(self, s: StateSample, reply: str):
        r = score_reply(s, reply, hold_s=self.cfg.hold_s)
        return r, r.total(*self.weights, skill=self.cfg.rewards in SKILL_SETS)

    def sync_adapter(self, step: int) -> Path:
        from vllm.lora.request import LoRARequest

        path = self.out / "adapters" / f"step_{step:04d}"
        self.model.save_pretrained(path)
        self.lora_version += 1
        self.lora_request = LoRARequest(f"step{step}", self.lora_version, str(path))
        return path

    def update(self, batches: list[tuple[list[int], list[list[int]], list[float]]]) -> dict:
        """batches: (prompt ids, completions, advantages) per kept group."""
        torch = self.torch
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        n_total = sum(len(c) for _, c, _ in batches)
        loss_sum = 0.0
        autocast = torch.autocast("cuda", dtype=getattr(torch, self.cfg.dtype))
        pad = self.tokenizer.pad_token_id or 0
        mb = max(1, self.cfg.micro_batch)
        chunks = [
            (p_ids, comps[i : i + mb], advs[i : i + mb])
            for p_ids, comps, advs in batches
            for i in range(0, len(comps), mb)
        ]
        for p_ids, comps, advs in chunks:
            # completions share the prompt: right pad them, keep only reply logits
            kmax = max(len(c) for c in comps)
            rows, mask = [], []
            for c in comps:
                rows.append(p_ids + c + [pad] * (kmax - len(c)))
                mask.append([1.0] * len(c) + [0.0] * (kmax - len(c)))
            ids = torch.tensor(rows, device=self.device)
            attn = torch.ones_like(ids)
            m = torch.tensor(mask, device=self.device)
            adv = torch.tensor(advs, device=self.device, dtype=torch.float32)
            with autocast:
                logits = self.model(
                    input_ids=ids, attention_mask=attn, logits_to_keep=kmax + 1
                ).logits[:, :-1]
            target = ids[:, -kmax:]
            # log p(token) = logit - logsumexp, without a full float copy of log_softmax
            lse = torch.logsumexp(logits.float(), dim=-1)
            tok = logits.gather(-1, target[..., None]).squeeze(-1).float() - lse
            per_seq = (tok * m).sum(1) / m.sum(1).clamp(min=1.0)
            loss = -(adv * per_seq).sum() / n_total
            self.scaler.scale(loss).backward()
            loss_sum += float(loss)
            del logits, lse, tok, loss
        self.scaler.unscale_(self.opt)
        params = [p for p in self.model.parameters() if p.requires_grad]
        gn = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip))
        self.scaler.step(self.opt)
        self.scaler.update()
        return {"loss": loss_sum, "grad_norm": gn, "samples": n_total}

    def evaluate(self, step: int) -> dict:
        groups = self.generate(self.eval_set, 1, temperature=0.7)
        scores, totals, replies = [], [], []
        for s, (_, g) in zip(self.eval_set, groups, strict=True):
            r, tot = self.score(s, g[0][0])
            scores.append(r)
            totals.append(tot)
            replies.append(g[0][0])
        path = self.out / "eval_replies" / f"step_{step:04d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for s, rep, r in zip(self.eval_set, replies, scores, strict=True):
                f.write(
                    json.dumps({"tags": s.tags, "kind": s.kind, "reply": rep, **asdict(r)}) + "\n"
                )
        return {f"eval_{k}": v for k, v in summarise_scores(scores, totals, replies).items()}

    def log(self, row: dict) -> None:
        with self.metrics.open("a") as f:
            f.write(json.dumps(row) + "\n")
        short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        print(json.dumps(short), flush=True)

    def train(self) -> None:
        cfg = self.cfg
        t_start = time.time()
        self.log({"step": 0, **self.evaluate(0)})
        cursor = 0
        step = 0
        for step in range(1, cfg.steps + 1):
            t0 = time.time()
            if cursor + cfg.prompts_per_step > len(self.train_set):
                self.rng.shuffle(self.train_set)
                cursor = 0
            states = self.train_set[cursor : cursor + cfg.prompts_per_step]
            cursor += cfg.prompts_per_step
            groups = self.generate(states, cfg.group_size, cfg.temperature)
            t_gen = time.time() - t0
            batches, scores, totals, replies, kept, distinct = [], [], [], [], 0, []
            group_totals = []
            for s, (_, g) in zip(states, groups, strict=True):
                rs = [self.score(s, text) for text, _ in g]
                gt = [t for _, t in rs]
                group_totals.append(gt)
                scores += [r for r, _ in rs]
                totals += gt
                replies += [text for text, _ in g]
                distinct.append(len({text for text, _ in g}))
            if cfg.adv_norm == "batch":
                advs = batch_advantages(group_totals, cfg.std_floor)
            else:
                advs = [group_advantages(gt, cfg.std_floor) for gt in group_totals]
            for (p_ids, g), adv in zip(groups, advs, strict=True):
                if adv is None:
                    continue
                kept += 1
                batches.append((p_ids, [ids for _, ids in g], adv))
            t_score = time.time() - t0 - t_gen
            stats = {"loss": 0.0, "grad_norm": 0.0, "samples": 0}
            if batches:
                stats = self.update(batches)
                self.sync_adapter(step)
            row = {
                "step": step,
                **summarise_scores(scores, totals, replies),
                "groups_kept": kept,
                "distinct_replies_per_group": float(np.mean(distinct)),
                **stats,
                "gen_s": round(t_gen, 1),
                "score_s": round(t_score, 1),
                "step_s": round(time.time() - t0, 1),
            }
            if step % cfg.eval_every == 0 or step == cfg.steps:
                row.update(self.evaluate(step))
            self.log(row)
            if cfg.time_budget_s and time.time() - t_start > cfg.time_budget_s:
                print(f"time budget reached after step {step}", flush=True)
                if step % cfg.eval_every:
                    self.log({"step": step, **self.evaluate(step)})
                break
        self.model.save_pretrained(self.out / "adapter_final")
        (self.out / "done.json").write_text(
            json.dumps({"steps": step, "seconds": time.time() - t_start})
        )
        print(f"done, adapter in {self.out / 'adapter_final'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name, value in asdict(Config()).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = vars(ap.parse_args())
    data, out = args.pop("data"), args.pop("out")
    cfg = Config(**args)
    if cfg.rewards not in REWARD_SETS:
        raise SystemExit(f"--rewards must be one of {list(REWARD_SETS)}")
    Trainer(cfg, load_states(data), out).train()


if __name__ == "__main__":
    main()
