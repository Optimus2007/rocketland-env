"""Run a scripted baseline over a seed set and save replays plus a results summary.

Examples
    uv run python scripts/run_baseline.py --policy pd --tiers easy medium hard
    uv run python scripts/run_baseline.py --policy random --tiers easy --no-replays

Replays go to runs/<run_name>/episodes/<tier>_<seed>.jsonl (gitignored).
The summary goes to results/<run_name>.json (committed).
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

ROOT = Path(__file__).resolve().parents[1]


def make_policy(name: str, seed: int):
    if name == "pd":
        return PDController()
    if name == "pd_tilt":
        return PDController(tilt_mode=True)
    if name == "random":
        return RandomPolicy(seed)
    raise ValueError(f"unknown policy {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["pd", "pd_tilt", "random"], required=True)
    ap.add_argument("--tiers", nargs="+", default=list(TIERS))
    ap.add_argument("--seeds", choices=["eval", "train"], default="eval")
    ap.add_argument("--n", type=int, default=None, help="only the first n seeds")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-replays", action="store_true")
    args = ap.parse_args()

    seeds = list(EVAL_SEEDS if args.seeds == "eval" else TRAIN_SEEDS)
    if args.n is not None:
        seeds = seeds[: args.n]
    run_name = args.run_name or f"m1_{args.policy}_{args.seeds}"
    run_dir = ROOT / "runs" / run_name

    summary: dict = {
        "run_name": run_name,
        "policy": args.policy,
        "seed_set": args.seeds,
        "seeds": [seeds[0], seeds[-1]],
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
        s = summarise(results)
        summary["tiers"][tier_name] = s
        lo, hi = s["success_rate_ci95"]
        print(
            f"{args.policy:6s} {tier_name:6s} success {s['success_rate']:.1%} "
            f"(95% CI {lo:.1%} to {hi:.1%}) reward {s['reward']['mean']:.3f} "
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
