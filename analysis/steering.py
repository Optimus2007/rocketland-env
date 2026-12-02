"""How often does a policy push a falling rocket further over?

    uv run python -m analysis.steering runs/<run_name> [--out results/<name>.json]

We look at turns where the rocket is already tilted more than ``--min-tilt`` degrees AND
rotating further away from vertical (spin has the same sign as tilt, faster than
``--min-spin`` deg/s). In that situation a gimbal that speeds the rotation up is always
a mistake: there is no target worth tipping further over for. Positive gimbal rotates the
rocket toward negative tilt, so the mistake is a gimbal with the opposite sign to the tilt.

Opposite sign gimbal in other situations can be correct (braking a spin, leaning on
purpose), which is why this only counts the "already falling over" case.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rocketland.logging_utils import read_episode


def analyse(run_dir: Path, min_tilt: float = 2.0, min_spin: float = 1.0) -> dict:
    wrong = right = episodes = oob = 0
    flip_times = []
    for f in sorted((run_dir / "episodes").glob("*.jsonl")):
        if f.name.startswith("."):
            continue
        recs = read_episode(f)
        if not recs or recs[-1]["type"] != "result":
            continue
        episodes += 1
        steps = [r for r in recs if r["type"] == "step"]
        at = {
            round(s["t"], 6): (math.degrees(s["theta"]), math.degrees(s.get("omega", 0.0)))
            for s in steps
        }
        for t in (r for r in recs if r["type"] == "turn"):
            if round(t["t"], 6) not in at:
                continue
            tilt, spin = at[round(t["t"], 6)]
            g = t["action"]["gimbal_deg"]
            falling_over = (
                abs(tilt) > min_tilt and abs(spin) > min_spin and (tilt > 0) == (spin > 0)
            )
            if not falling_over or g == 0 or t["action"]["throttle"] == 0:
                continue
            if (tilt > 0) == (g > 0):
                right += 1
            else:
                wrong += 1
        if recs[-1]["outcome"] == "oob":
            oob += 1
            flip_times.append(steps[-1]["t"])
    n = wrong + right
    return {
        "run_dir": str(run_dir),
        "episodes": episodes,
        "out_of_bounds": oob,
        "mean_time_to_oob_s": sum(flip_times) / len(flip_times) if flip_times else None,
        "min_tilt_deg": min_tilt,
        "min_spin_degps": min_spin,
        "falling_over_turns_with_gimbal": n,
        "wrong_way": wrong,
        "right_way": right,
        "wrong_way_fraction": wrong / n if n else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--min-tilt", type=float, default=2.0)
    ap.add_argument("--min-spin", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = analyse(args.run_dir, args.min_tilt, args.min_spin)
    print(json.dumps(res, indent=2))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
