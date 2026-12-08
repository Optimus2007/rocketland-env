"""Look for reward hacking in full flights and print one example flight per failure mode.

    python -m analysis.rl_failures --out results/rl/failure_examples.md \
        "label=run_dir" "label=run_dir" ...

For every pilot it counts how often the reply's prediction is just the constant speed
guess (alt + vz, same vz), how much vz really changes from one turn to the next, how often
the throttle sits at one value, and how each flight ended. Then it writes a short turn by
turn table for the first flight of each outcome and copies that flight file next to the
report, so the example survives without the runs/ folder.

    --eval-replies "label=train/eval_replies/step_XXXX.jsonl"

adds the mean single step action reward on the held out states, split by the throttle the
model chose (0.8, 0.33 to 0.38, anything else).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from collections import Counter
from itertools import pairwise
from pathlib import Path

from analysis.rl_report import classify
from rocketland.logging_utils import read_episode


def load(path: Path) -> tuple[dict, list[dict], dict]:
    """Header, turns (each with the true alt and vz at that moment added), result."""
    header, turns, result, state = {}, [], {}, {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["type"] == "header":
            header = r
        elif r["type"] == "step":
            state[round(r["t"], 2)] = r
        elif r["type"] == "turn":
            turns.append(r)
        elif r["type"] == "result":
            result = r
    for t in turns:
        s = state[round(t["t"], 2)]
        t["alt"], t["vz"] = s["z"], s["vz"]
    return header, turns, result


def outcome_name(path: Path) -> str:
    return classify(read_episode(path))


def pilot_stats(run_dir: Path) -> tuple[dict, dict[str, Path]]:
    files = sorted(p for p in (run_dir / "episodes").glob("*.jsonl") if not p.name.startswith("._"))
    n_turns = 0
    naive_like = {0.15: 0, 0.5: 0}
    dvz: list[float] = []
    throttles: Counter = Counter()
    outcomes: Counter = Counter()
    first: dict[str, Path] = {}
    for f in files:
        _, turns, _ = load(f)
        name = outcome_name(f)
        outcomes[name] += 1
        first.setdefault(name, f)
        for a, b in pairwise(turns):
            dvz.append(abs(b["vz"] - a["vz"]))
        for t in turns:
            pred = t.get("prediction")
            if not pred:
                continue
            alt, vz = t["alt"], t["vz"]
            n_turns += 1
            for tol in naive_like:
                if abs(pred["alt_m"] - (alt + vz)) <= tol and abs(pred["vz_mps"] - vz) <= tol:
                    naive_like[tol] += 1
            throttles[round(t["action"]["requested_throttle"], 2)] += 1
    top = throttles.most_common(1)[0] if throttles else (None, 0)
    return (
        {
            "episodes": len(files),
            "outcomes": dict(outcomes),
            "turns_with_prediction": n_turns,
            "prediction_is_constant_speed_share_tol_0.15": naive_like[0.15] / n_turns
            if n_turns
            else None,
            "prediction_is_constant_speed_share_tol_0.5": naive_like[0.5] / n_turns
            if n_turns
            else None,
            "median_abs_vz_change_per_turn": statistics.median(dvz) if dvz else None,
            "most_common_throttle": top[0],
            "most_common_throttle_share": top[1] / n_turns if n_turns else None,
            "distinct_throttles": len(throttles),
        },
        first,
    )


def fmt(v, nd: int = 1) -> str:
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else ""


def flight_table(path: Path, shown_as: str, max_rows: int = 8) -> str:
    header, turns, result = load(path)
    rows = turns if len(turns) <= max_rows else turns[: max_rows - 2] + turns[-2:]
    lines = [
        f"`{shown_as}` ({header.get('tier')} seed {header.get('seed')}), "
        f"{len(turns)} turns, ended: {outcome_name(path)}"
        + (
            f", impact {result['touchdown']['impact_speed']:.1f} m/s"
            if result.get("touchdown")
            else ""
        ),
        "",
        "| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) "
        "| predicted alt | predicted vz | conf | hit |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    shown = set()
    for t in rows:
        if turns.index(t) > 0 and turns.index(t) - 1 not in shown and len(shown) > 0:
            lines.append("| ... | | | | | | | | |")
        shown.add(turns.index(t))
        alt, vz = t["alt"], t["vz"]
        p = t.get("prediction") or {}
        a = t["action"]
        tilt = a.get("target_tilt_deg")
        if tilt is None:
            tilt = a.get("requested_gimbal_deg", 0.0)
        lines.append(
            f"| {t['t']:.0f} | {alt:.1f} | {vz:.1f} | {a['requested_throttle']:.2f} | {tilt:.1f} | "
            f"{fmt(p.get('alt_m'))} | {fmt(p.get('vz_mps'))} | {fmt(p.get('confidence'), 2)} | "
            f"{'yes' if t.get('hit') else 'no'} |"
        )
    return "\n".join(lines)


def action_by_throttle(path: Path) -> dict:
    groups: dict[str, list[float]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        th = r.get("throttle")
        if th == 0.8:
            k = "throttle 0.8"
        elif th is not None and 0.33 <= th <= 0.38:
            k = "throttle 0.33 to 0.38"
        else:
            k = "anything else"
        groups.setdefault(k, []).append(r["action"])
    return {
        k: {"states": len(v), "mean_action_reward": statistics.mean(v)} for k, v in groups.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pilots", nargs="+", help="label=run_dir")
    ap.add_argument("--eval-replies", nargs="*", default=[], help="label=eval_replies jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    md = ["# Failure modes in full flights", ""]
    stats: dict = {}
    flights_dir = args.out.parent / "example_flights"
    flights_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.pilots:
        label, d = spec.split("=", 1)
        s, first = pilot_stats(Path(d))
        stats[label] = s
        md += [f"## {label}", "", "```", json.dumps(s, indent=2), "```", ""]
        for name, f in sorted(first.items()):
            if name == "landed":
                continue
            slug = "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_")
            copy = flights_dir / f"{slug}__{name}__{f.name}"
            shutil.copyfile(f, copy)
            md += [f"### {name}", "", flight_table(f, str(copy)), ""]
    if args.eval_replies:
        md += ["## Single step action reward on the held out states, by throttle", ""]
        stats["action_reward_by_throttle"] = {}
        for spec in args.eval_replies:
            label, path = spec.split("=", 1)
            g = action_by_throttle(Path(path))
            stats["action_reward_by_throttle"][label] = g
            md += [f"**{label}** (`{path}`)", "", "```", json.dumps(g, indent=2), "```", ""]
    args.out.write_text("\n".join(md))
    args.out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
