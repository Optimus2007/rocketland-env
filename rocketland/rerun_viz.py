"""Developer view of a replay in Rerun (SPEC 12.1). Optional, needs the ``viz`` extra.

    uv run python -m rocketland.rerun_viz runs/m1_pd_eval/episodes/easy_100000.jsonl
    uv run python -m rocketland.rerun_viz <replay.jsonl> --save runs/landing.rrd

The sim is 2D (x right, z up). We draw it in 3D with y = 0 so the rocket can be orbited.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from rocketland.logging_utils import read_episode

ROCKET_HALF = (0.8, 0.8, 5.0)  # m, centre of mass in the middle, engine L_arm below
PAD_RADIUS = 10.0
TRAIL_EVERY = 4  # physics steps between trail updates

GREEN = (60, 200, 90)
RED = (230, 70, 60)
GREY = (120, 120, 120)
WHITE = (235, 235, 235)
FLAME = (255, 150, 40)


def _import_rerun() -> Any:
    try:
        import rerun as rr
    except ImportError as e:  # pragma: no cover, depends on the optional extra
        raise SystemExit("rerun is not installed. Run: uv sync --extra viz") from e
    return rr


def log_episode(rr: Any, records: list[dict[str, Any]]) -> None:
    header = records[0]
    sim_cfg = header["config"]["sim"]
    l_arm = sim_cfg["L_arm"]

    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "world/ground",
        rr.Boxes3D(centers=[(0, 0, -0.3)], half_sizes=[(300, 60, 0.2)], colors=[GREY]),
        static=True,
    )
    pad = [
        (PAD_RADIUS * math.cos(a), PAD_RADIUS * math.sin(a), 0.05)
        for a in [i * 2 * math.pi / 48 for i in range(49)]
    ]
    rr.log("world/pad", rr.LineStrips3D([pad], colors=[GREEN], radii=0.3), static=True)

    trail: list[tuple[float, float, float]] = []
    n_steps = 0
    for rec in records[1:]:
        kind = rec["type"]
        if kind == "step":
            t, x, z, th = rec["t"], rec["x"], rec["z"], rec["theta"]
            rr.set_time("sim_time", duration=t)
            rr.log(
                "world/rocket",
                rr.Boxes3D(
                    centers=[(x, 0, z)],
                    half_sizes=[ROCKET_HALF],
                    rotation_axis_angles=[rr.RotationAxisAngle(axis=(0, 1, 0), radians=th)],
                    colors=[WHITE],
                    fill_mode="solid",
                ),
            )
            # flame: from the engine, pointing opposite the thrust direction
            thr = rec["throttle"]
            phi = th + math.radians(rec["gimbal_deg"])
            ex, ez = x - l_arm * math.sin(th), z - l_arm * math.cos(th)
            length = 12.0 * thr
            rr.log(
                "world/flame",
                rr.LineStrips3D(
                    [[(ex, 0, ez), (ex - length * math.sin(phi), 0, ez - length * math.cos(phi))]],
                    colors=[FLAME],
                    radii=0.6 if thr > 0 else 0.0,
                ),
            )
            if n_steps % TRAIL_EVERY == 0:
                trail.append((x, 0, z))
                rr.log("world/trail", rr.LineStrips3D([trail], colors=[(120, 170, 255)], radii=0.2))
            n_steps += 1
            rr.log("telemetry/altitude_m", rr.Scalars(z))
            rr.log("telemetry/vz_mps", rr.Scalars(rec["vz"]))
            rr.log("telemetry/vx_mps", rr.Scalars(rec["vx"]))
            rr.log("telemetry/tilt_deg", rr.Scalars(math.degrees(th)))
            rr.log("controls/throttle", rr.Scalars(thr))
            rr.log("controls/gimbal_deg", rr.Scalars(rec["gimbal_deg"]))
            rr.log("telemetry/wind_mps2", rr.Scalars(rec["wind"]))
        elif kind == "turn":
            rr.set_time("sim_time", duration=rec["t"])
            pred = rec.get("prediction")
            if pred is not None:
                color = GREEN if rec.get("hit") else RED
                # x is not predicted, so draw the predicted altitude above the current x
                x_now = trail[-1][0] if trail else 0.0
                rr.log(
                    "world/prediction",
                    rr.Points3D([(x_now, 0, pred["alt_m"])], colors=[color], radii=1.2),
                )
            a = rec["action"]
            rr.log(
                "log/turns",
                rr.TextLog(
                    f"turn {rec['turn']}: throttle {a['throttle']:.2f}, "
                    f"gimbal {a['gimbal_deg']:+.2f} deg"
                ),
            )
        elif kind == "result":
            td = rec.get("touchdown") or {}
            msg = f"{rec['outcome'].upper()}"
            if td:
                msg += f"  impact {td['impact_speed']:.2f} m/s, x {td['x']:.1f} m"
            rr.log("log/result", rr.TextLog(msg, level="INFO"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("replay", type=Path)
    ap.add_argument("--save", type=Path, default=None, help="write an .rrd file instead")
    args = ap.parse_args()

    rr = _import_rerun()
    records = read_episode(args.replay)
    h = records[0]
    rr.init(f"rocketland_{h['model']}_{h['tier']}_{h['seed']}", spawn=args.save is None)
    if args.save is not None:
        rr.save(args.save)
    log_episode(rr, records)
    if args.save is not None:
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
