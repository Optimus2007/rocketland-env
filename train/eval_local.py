"""Evaluate a local Hugging Face model (optionally with a LoRA adapter) using vLLM.

    python -m train.eval_local --model Qwen/Qwen3-1.7B --tiers short easy --n 200
    python -m train.eval_local --model Qwen/Qwen3-1.7B --adapter out/adapter --label "tuned"

All episodes of a tier fly in lockstep and every turn is one batched vLLM call, so 200
episodes take about as long as a handful. Writes ``results/<run_name>.json`` in the same
format as the API evaluator and one replay file per episode to ``runs/<run_name>/``.

Adapters trained before v1.0 saw the v0 prompt, so fly them with ``--prompt-version v0``.
Add ``--score-version v0`` to get the old results file format as well.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from rocketland.batch import run_batch
from rocketland.config import ACTION_MODES, EVAL_SEEDS, TIERS, TRAIN_SEEDS, PromptConfig
from rocketland.stats import summarise
from rocketland.text_interface import Messages
from rocketland.versions import add_version_args, config_record

ROOT = Path(__file__).resolve().parents[1]


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip() or text


class VLLMGenerator:
    """Batched chat generation. Thinking is off by default to keep turns short."""

    def __init__(
        self,
        model: str,
        adapter: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 200,
        thinking: bool = False,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
        seed: int = 0,
        dtype: str = "auto",
        max_num_seqs: int = 64,
    ) -> None:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.llm = LLM(
            model=model,
            enable_lora=adapter is not None,
            max_lora_rank=64,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
            dtype=dtype,
            # more parallel chats than fit in KV memory makes vLLM evict and recompute
            # them over and over; on a 16 GB T4 about 64 is the sweet spot
            max_num_seqs=max_num_seqs,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        self.lora = LoRARequest("adapter", 1, adapter) if adapter else None
        self.thinking = thinking
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def prompt(self, messages: Messages) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking
        )

    def __call__(self, batch: list[Messages]) -> list[str]:
        t0 = time.time()
        outs = self.llm.generate(
            [self.prompt(m) for m in batch],
            self.params,
            lora_request=self.lora,
            use_tqdm=False,
        )
        self.calls += len(outs)
        replies = []
        for o in outs:
            self.prompt_tokens += len(o.prompt_token_ids)
            self.completion_tokens += len(o.outputs[0].token_ids)
            replies.append(strip_thinking(o.outputs[0].text))
        print(f"  turn batch of {len(batch)} in {time.time() - t0:.1f}s", flush=True)
        return replies


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", default=None, help="name in the results table")
    ap.add_argument("--tiers", nargs="+", default=["easy"], choices=list(TIERS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seeds", choices=["eval", "train"], default="eval")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--action-mode", choices=list(ACTION_MODES), default="tilt")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-root", type=Path, default=ROOT)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-num-seqs", type=int, default=64)
    add_version_args(ap)
    args = ap.parse_args()

    gen = VLLMGenerator(
        args.model,
        args.adapter,
        args.temperature,
        args.max_tokens,
        args.thinking,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_num_seqs=args.max_num_seqs,
    )
    label = args.label or args.model.split("/")[-1]
    safe = re.sub(r"[^A-Za-z0-9._]+", "_", label).strip("_")
    prefix = "m3" if args.prompt_version == args.score_version == "v0" else "v1"
    tag = "" if args.prompt_version == args.score_version else f"_prompt_{args.prompt_version}"
    run_name = args.run_name or f"{prefix}_{safe}_t{args.temperature:g}{tag}"
    seeds = list(EVAL_SEEDS if args.seeds == "eval" else TRAIN_SEEDS)[: args.n]
    prompt_cfg = PromptConfig(action_mode=args.action_mode, prompt_version=args.prompt_version)

    tiers = {}
    for name in args.tiers:
        t0 = time.time()
        runs = run_batch(
            gen,
            TIERS[name],
            seeds,
            prompt_cfg=prompt_cfg,
            run_dir=args.out_root / "runs" / run_name,
            model_name=label,
        )
        tiers[name] = summarise([r.result for r in runs], score_version=args.score_version)
        s = tiers[name]
        score = f"score {s['benchmark_score']['mean']:.3f} " if "benchmark_score" in s else ""
        print(
            f"{label} {name}: success {s['success_rate']:.1%} {score}"
            f"training reward {s['reward']['mean']:.3f} outcomes {s['outcomes']} "
            f"format errors {s['format_error_rate']:.1%} [{time.time() - t0:.0f}s]",
            flush=True,
        )

    summary = {
        "run_name": run_name,
        "policy": "local",
        "model": label,
        "hf_model": args.model,
        "adapter": args.adapter,
        "temperature": args.temperature,
        "action_mode": args.action_mode,
        "max_tokens": args.max_tokens,
        "thinking": args.thinking,
        "seed_set": args.seeds,
        "seeds": [seeds[0], seeds[-1]],
        **config_record(args.prompt_version, args.score_version),
        "usage": {
            "calls": gen.calls,
            "prompt_tokens": gen.prompt_tokens,
            "completion_tokens": gen.completion_tokens,
        },
        "tiers": tiers,
    }
    out = args.out_root / "results" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
