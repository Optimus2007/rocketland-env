"""Does the physics step size change the results? (VALIDITY.md)

    uv run python scripts/dt_sensitivity.py

Flies the scripted controller (tilt mode) on every eval seed with the physics step cut into
2 and 4 Euler steps. The wind and the autopilot stay on the 0.05 s grid, so each flight sees
the same gusts and only the integration error changes. Writes results/dt_sensitivity.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from baselines.pd_controller import PDController
from rocketland.config import EVAL_SEEDS, TIERS, SimConfig
from rocketland.episode import EpisodeResult, run_episode
from rocketland.versions import config_record

ROOT = Path(__file__).resolve().parents[1]
SUBSTEPS = (1, 2, 4)


def fly(tier: str, substeps: int) -> list[EpisodeResult]:
    return [
        run_episode(PDController(tilt_mode=True), TIERS[tier], seed, substeps=substeps)
        for seed in EVAL_SEEDS
    ]


def compare(base: list[EpisodeResult], other: list[EpisodeResult]) -> dict:
    """Landings, flipped outcomes, and how far touchdown speed moved on the same seeds."""
    pairs = [
        (a, b)
        for a, b in zip(base, other, strict=True)
        if a.touchdown is not None and b.touchdown is not None
    ]
    diff = [abs(b.touchdown.impact_speed - a.touchdown.impact_speed) for a, b in pairs]
    return {
        "flights": len(other),
        "landed": sum(r.success for r in other),
        "stopped_landing": [
            a.seed for a, b in zip(base, other, strict=True) if a.success and not b.success
        ],
        "started_landing": [
            a.seed for a, b in zip(base, other, strict=True) if b.success and not a.success
        ],
        "mean_touchdown_speed": float(np.mean([b.touchdown.impact_speed for _, b in pairs])),
        "median_abs_speed_change": float(np.median(diff)),
        "p95_abs_speed_change": float(np.percentile(diff, 95)),
        "max_abs_speed_change": float(np.max(diff)),
    }


def main() -> None:
    dt = SimConfig().dt
    report: dict = {"policy": "pd_tilt", **config_record(), "by_tier": {}}
    print(
        "| tier | step (s) | landed | stopped landing | started landing | mean touchdown speed "
        "(m/s) | change on the same seed: median / 95th percentile / max (m/s) |"
    )
    print("|---|---|---|---|---|---|---|")
    for tier in ("easy", "medium", "hard"):
        flights = {n: fly(tier, n) for n in SUBSTEPS}
        report["by_tier"][tier] = {}
        for n in SUBSTEPS:
            c = compare(flights[1], flights[n])
            report["by_tier"][tier][f"{dt / n:g}"] = c
            print(
                f"| {tier} | {dt / n:g} | {c['landed']} of {c['flights']} "
                f"| {len(c['stopped_landing'])} | {len(c['started_landing'])} "
                f"| {c['mean_touchdown_speed']:.3f} | {c['median_abs_speed_change']:.3f} / "
                f"{c['p95_abs_speed_change']:.3f} / {c['max_abs_speed_change']:.3f} |"
            )
    out = ROOT / "results" / "dt_sensitivity.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
