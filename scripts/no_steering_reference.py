"""How often the no steering baseline lands the flights the README and RESULTS.md report on.

    uv run python scripts/no_steering_reference.py

First on the eval seeds each model flew. Then from the reverse curriculum's starts, where the
scripted controller flies first and hands over k seconds before its own touchdown.
"""

from __future__ import annotations

from baselines.no_steering import no_steering_lands, soft_descent
from rocketland.config import EVAL_SEEDS, TRAIN_SEEDS
from train.grpo_curriculum import run_from_starts, scripted_flight, start_prefix

# (tier, flights): short 100 for the SFT and GRPO models, 50 + 50 for the RL runs, 20 and 15
# for the API models and the dark room probe
FLIGHTS = [("short", 100), ("easy", 50), ("medium", 50), ("easy", 20), ("easy", 15)]
HANDOVERS = (3, 5, 6, 7, 8)


def main() -> None:
    for tier, n in FLIGHTS:
        landed = sum(no_steering_lands(tier, s) for s in EVAL_SEEDS[:n])
        print(f"{tier}, first {n} eval seeds: landed {landed} of {n}")

    flights = {s: scripted_flight("easy", s) for s in TRAIN_SEEDS[:200]}
    for k in HANDOVERS:
        starts = [("easy", s, start_prefix(a, k)) for s, (a, ok) in flights.items() if ok]
        runs = run_from_starts(lambda batch: [soft_descent(m) for m in batch], starts, 1)
        landed = sum(r.result.success for r in runs)
        print(f"easy, handover {k} s before touchdown: landed {landed} of {len(runs)}")


if __name__ == "__main__":
    main()
