"""Run a scripted baseline over a seed set and save replays plus a results summary.

Examples
    uv run python scripts/run_baseline.py --policy pd --tiers easy medium hard
    uv run python scripts/run_baseline.py --policy random --tiers easy --no-replays

Replays go to runs/<run_name>/episodes/<tier>_<seed>.jsonl (gitignored).
The summary goes to results/<run_name>.json (committed).

Results from before v1.0 (results/m1_*.json) come from the same command with
--prompt-version v0 --score-version v0.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from baselines.pd_controller import PDController
from baselines.random_policy import RandomPolicy
from rocketland.config import EVAL_SEEDS, TIERS, TRAIN_SEEDS
from rocketland.episode import run_episode
from rocketland.logging_utils import EpisodeLogger, episode_path
from rocketland.stats import summarise
from rocketland.versions import add_version_args, config_record

ROOT = Path(__file__).resolve().parents[1]


def make_policy(name: str, seed: int):
    if name == "pd":
        return PDController()
    if name == "pd_tilt":
        return PDController(tilt_mode=True)
    if name == "random":
        return RandomPolicy(seed)
    raise ValueError(f"unknown policy {name}")


def headline(s: dict) -> str:
    """The number to print first: the benchmark score, or the training reward under v0."""
    if "benchmark_score" in s:
        return f"score {s['benchmark_score']['mean']:.3f}"
    return f"reward {s['reward']['mean']:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["pd", "pd_tilt", "random"], required=True)
    ap.add_argument("--tiers", nargs="+", default=list(TIERS))
    ap.add_argument("--seeds", choices=["eval", "train"], default="eval")
    ap.add_argument("--n", type=int, default=None, help="only the first n seeds")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-replays", action="store_true")
    add_version_args(ap)
    args = ap.parse_args()

    seeds = list(EVAL_SEEDS if args.seeds == "eval" else TRAIN_SEEDS)
    if args.n is not None:
        seeds = seeds[: args.n]
    # v1 runs get their own names, so they never overwrite the committed v0 files
    prefix = "m1" if args.score_version == "v0" else "v1"
    run_name = args.run_name or f"{prefix}_{args.policy}_{args.seeds}"
    run_dir = ROOT / "runs" / run_name

    summary: dict = {
        "run_name": run_name,
        "policy": args.policy,
        "seed_set": args.seeds,
        "seeds": [seeds[0], seeds[-1]],
        **config_record(args.prompt_version, args.score_version),
        "tiers": {},
    }
    for tier_name in args.tiers:
        tier = TIERS[tier_name]
        t0 = time.time()
        results = []
        for seed in seeds:
            logger = None
            if not args.no_replays:
                logger = EpisodeLogger(episode_path(run_dir, tier_name, seed), model=args.policy)
            results.append(run_episode(make_policy(args.policy, seed), tier, seed, logger=logger))
        s = summarise(results, score_version=args.score_version)
        summary["tiers"][tier_name] = s
        lo, hi = s["success_rate_ci95"]
        print(
            f"{args.policy:6s} {tier_name:6s} success {s['success_rate']:.1%} "
            f"(95% CI {lo:.1%} to {hi:.1%}) {headline(s)} "
            f"outcomes {s['outcomes']} "
            f"[{time.time() - t0:.0f}s]",
            flush=True,
        )

    out = ROOT / "results" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
