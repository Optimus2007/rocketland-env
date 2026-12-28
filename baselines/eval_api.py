"""Evaluate models behind any OpenAI compatible endpoint (SPEC section 7.3).

    export OPENROUTER_API_KEY=...
    uv run python -m baselines.eval_api --base-url https://openrouter.ai/api/v1 \\
        --api-key-env OPENROUTER_API_KEY --model some/model --tier easy --n 20

Every response is cached on disk (runs/api_cache), keyed by endpoint, model, sampling
settings and the exact messages, so rerunning an eval costs nothing. Replays go to
runs/<run_name>/episodes and the summary to results/<run_name>.json.

Results from before v1.0 used --prompt-version v0 --score-version v0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from rocketland.config import (
    ACTION_MODES,
    EVAL_SEEDS,
    SCORING_MODES,
    TIERS,
    PromptConfig,
    TierConfig,
)
from rocketland.episode import EpisodeResult, run_episode
from rocketland.logging_utils import EpisodeLogger, episode_path
from rocketland.stats import summarise
from rocketland.text_interface import LLMPolicy, Messages, Reply
from rocketland.versions import add_version_args, config_record

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "runs" / "api_cache"


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, prompt: int, completion: int, cached: bool) -> None:
        with self.lock:
            self.calls += 1
            self.cached += int(cached)
            self.prompt_tokens += prompt
            self.completion_tokens += completion


class RateLimiter:
    """At most ``rpm`` requests per minute across threads (free tiers need this)."""

    def __init__(self, rpm: float | None) -> None:
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next_time = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + self.interval
        time.sleep(max(0.0, start - now))


class ChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        usage: Usage,
        limiter: RateLimiter,
        max_retries: int = 8,
        extra_body: dict | None = None,
    ) -> None:
        from openai import OpenAI  # optional dependency, the llm extra

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=120.0, max_retries=0)
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.usage = usage
        self.limiter = limiter
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def _key(self, messages: Messages, salt: str) -> str:
        blob = json.dumps(
            [
                self.base_url,
                self.model,
                self.temperature,
                self.max_tokens,
                self.extra_body,
                salt,
                messages,
            ],
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, messages: Messages, salt: str = "") -> str:
        key = self._key(messages, salt)
        path = CACHE_DIR / key[:2] / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text())
            self.usage.add(data.get("prompt_tokens", 0), data.get("completion_tokens", 0), True)
            return Reply(data["text"], data.get("reasoning"))

        delay = 2.0
        garbled = 0
        resp = None
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body=self.extra_body or None,
                )
                break
            except Exception as e:  # rate limits, timeouts, 5xx
                failed = _failed_generation(e)
                if failed is not None:
                    # The provider couldn't parse the model's own output (seen with gpt-oss
                    # on Groq). That's on the model, so after a few tries we keep the raw
                    # text and let our parser score it as a format error.
                    garbled += 1
                    if garbled >= 3:
                        return self._store(path, failed, 0, 0, "provider_parse_error")
                    continue
                status = getattr(e, "status_code", None)
                if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                    raise
                with self.usage.lock:
                    self.usage.errors += 1
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60.0)

        assert resp is not None
        choice = resp.choices[0]
        text = choice.message.content or ""
        msg = choice.message
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        if reasoning is None and getattr(msg, "model_extra", None):
            reasoning = msg.model_extra.get("reasoning") or msg.model_extra.get("reasoning_content")
        pt = resp.usage.prompt_tokens if resp.usage else 0
        ct = resp.usage.completion_tokens if resp.usage else 0
        return self._store(path, text, pt, ct, choice.finish_reason, reasoning)

    def _store(
        self,
        path: Path,
        text: str,
        pt: int,
        ct: int,
        finish_reason: str | None,
        reasoning: str | None = None,
    ) -> Reply:
        self.usage.add(pt, ct, False)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "text": text,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "finish_reason": finish_reason,
            "model": self.model,
            "reasoning": reasoning,
        }
        path.write_text(json.dumps(record))
        return Reply(text, reasoning)


def _failed_generation(e: Exception) -> str | None:
    """The raw model text if the provider rejected it as unparseable, else None."""
    if getattr(e, "status_code", None) != 400:
        return None
    body = getattr(e, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    if isinstance(err, dict) and "failed_generation" in err:
        return str(err.get("failed_generation") or "")
    if "failed_generation" in str(e) or "Parsing failed" in str(e):
        return ""
    return None


def strip_thinking(text: str) -> str:
    """Drop <think>...</think> blocks some open models emit, keep the rest."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip() or text


def run_one(
    client: ChatClient,
    tier: TierConfig,
    seed: int,
    run_dir: Path,
    sample: int,
    action_mode: str = "tilt",
    scoring: str = "both",
    prompt_version: str = "v1",
):
    turn_counter = {"n": 0}

    def complete(messages: Messages) -> str:
        turn_counter["n"] += 1
        salt = f"{tier.name}:{seed}:{sample}:{turn_counter['n']}"
        reply = client.complete(messages, salt=salt)
        cleaned = strip_thinking(reply)
        inline = re.findall(r"<think>(.*?)</think>", reply, flags=re.DOTALL)
        reasoning = getattr(reply, "reasoning", None) or ("\n".join(inline).strip() or None)
        return Reply(cleaned, reasoning)

    logger = EpisodeLogger(episode_path(run_dir, tier.name, seed), model=client.model)
    prompt_cfg = PromptConfig(
        action_mode=action_mode, scoring=scoring, prompt_version=prompt_version
    )
    policy = LLMPolicy(complete, tier, prompt_cfg=prompt_cfg)
    return run_episode(policy, tier, seed, logger=logger)


def safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._]+", "_", model).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="repeat for several")
    ap.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--tier", choices=list(TIERS), default="easy")
    ap.add_argument("--n", type=int, default=20, help="first n eval seeds")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=None, help="requests per minute cap")
    ap.add_argument("--price-in", type=float, default=0.0, help="$ per 1M prompt tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="$ per 1M completion tokens")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--extra-body", default=None, help="JSON merged into each request")
    ap.add_argument(
        "--action-mode",
        choices=list(ACTION_MODES),
        default="tilt",
        help="tilt: model picks a target tilt (default). gimbal: model sets the gimbal",
    )
    ap.add_argument(
        "--scoring",
        choices=list(SCORING_MODES),
        default="both",
        help="what the prompt says is scored (both, or prediction or landing only)",
    )
    add_version_args(ap)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} first")
    tier = TIERS[args.tier]
    seeds = list(EVAL_SEEDS)[: args.n]
    limiter = RateLimiter(args.rpm)
    extra = json.loads(args.extra_body) if args.extra_body else None

    for model in args.model:
        usage = Usage()
        client = ChatClient(
            args.base_url,
            api_key,
            model,
            args.temperature,
            args.max_tokens,
            usage,
            limiter,
            extra_body=extra,
        )
        mode_tag = "" if args.action_mode == "tilt" else f"_{args.action_mode}"
        if args.scoring != "both":
            mode_tag += f"_score_{args.scoring}"
        prefix = "m2" if args.prompt_version == args.score_version == "v0" else "v1"
        if args.prompt_version != args.score_version:
            mode_tag += f"_prompt_{args.prompt_version}"
        run_name = args.run_name or (
            f"{prefix}_{safe_name(model)}_{args.tier}_t{args.temperature:g}{mode_tag}"
        )
        run_dir = ROOT / "runs" / run_name
        t0 = time.time()
        results: list[EpisodeResult] = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [
                pool.submit(
                    run_one,
                    client,
                    tier,
                    s,
                    run_dir,
                    0,
                    args.action_mode,
                    args.scoring,
                    args.prompt_version,
                )
                for s in seeds
            ]
            for s, f in zip(seeds, futures, strict=True):
                try:
                    r = f.result()
                except Exception as e:  # out of daily quota and the like: say so now
                    print(f"  {model} {tier.name} seed {s}: failed, {e!s:.200}", flush=True)
                    continue
                results.append(r)
                print(
                    f"  {model} {tier.name} seed {r.seed}: {r.outcome.value}, {r.turns} turns",
                    flush=True,
                )

        if len(results) < len(seeds):
            # partial run (usually a daily quota): keep the episodes and the cache, but
            # don't write a summary yet. Running the same command again resumes it.
            print(f"{model}: {len(results)}/{len(seeds)} episodes done, run again to finish")
            continue
        summary = {
            "run_name": run_name,
            "policy": "api",
            "model": model,
            "base_url": args.base_url,
            "temperature": args.temperature,
            "action_mode": args.action_mode,
            "scoring": args.scoring,
            "max_tokens": args.max_tokens,
            "seed_set": "eval",
            "seeds": [seeds[0], seeds[-1]],
            **config_record(args.prompt_version, args.score_version),
            "usage": {
                "calls": usage.calls,
                "cached_calls": usage.cached,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "retried_errors": usage.errors,
                "est_cost_usd": round(
                    usage.prompt_tokens / 1e6 * args.price_in
                    + usage.completion_tokens / 1e6 * args.price_out,
                    4,
                ),
            },
            "tiers": {tier.name: summarise(results, score_version=args.score_version)},
        }
        out = ROOT / "results" / f"{run_name}.json"
        out.write_text(json.dumps(summary, indent=2) + "\n")
        s = summary["tiers"][tier.name]
        score = f"score {s['benchmark_score']['mean']:.3f}, " if "benchmark_score" in s else ""
        print(
            f"{model} {tier.name}: success {s['success_rate']:.1%}, {score}"
            f"training reward {s['reward']['mean']:.3f}, "
            f"format errors {s['format_error_rate']:.1%}, {usage.calls} calls "
            f"({usage.cached} cached) in {time.time() - t0:.0f}s -> {out.relative_to(ROOT)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
