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
import math
import time
from pathlib import Path

import numpy as np

from baselines.pd_controller import PDController
from baselines.random_policy import RandomPolicy
from rocketland.config import EVAL_SEEDS, TIERS, TRAIN_SEEDS
from rocketland.episode import EpisodeResult, run_episode
from rocketland.logging_utils import EpisodeLogger, episode_path

ROOT = Path(__file__).resolve().parents[1]


def make_policy(name: str, seed: int):
    if name == "pd":
        return PDController()
    if name == "random":
        return RandomPolicy(seed)
    raise ValueError(f"unknown policy {name}")


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap CI of the mean, resampling episodes."""
    if len(values) == 0:
        return [math.nan, math.nan]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarise(results: list[EpisodeResult]) -> dict:
    success = np.array([r.success for r in results], dtype=float)
    outcomes: dict[str, int] = {}
    for r in results:
        outcomes[r.outcome.value] = outcomes.get(r.outcome.value, 0) + 1
    touch = [r.touchdown.impact_speed for r in results if r.touchdown is not None]
    alt_err = [abs(t.alt_err) for r in results for t in r.turn_records if t.alt_err is not None]
    vz_err = [abs(t.vz_err) for r in results for t in r.turn_records if t.vz_err is not None]
    hits = [bool(t.hit) for r in results for t in r.turn_records]
    fuel_used = [r.fuel_start - r.fuel_end for r in results]
    return {
        "n_episodes": len(results),
        "success_rate": float(success.mean()),
        "success_rate_ci95": bootstrap_ci(success),
        "outcomes": outcomes,
        "mean_touchdown_speed": float(np.mean(touch)) if touch else None,
        "mean_fuel_used_kg": float(np.mean(fuel_used)),
        "mean_turns": float(np.mean([r.turns for r in results])),
        "mean_abs_alt_err": float(np.mean(alt_err)) if alt_err else None,
        "mean_abs_vz_err": float(np.mean(vz_err)) if vz_err else None,
        "prediction_hit_rate": float(np.mean(hits)) if hits else None,
        "total_clamps": int(sum(r.n_clamps for r in results)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["pd", "random"], required=True)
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
            f"(95% CI {lo:.1%} to {hi:.1%}) outcomes {s['outcomes']} "
            f"[{time.time() - t0:.0f}s]",
            flush=True,
        )

    out = ROOT / "results" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
