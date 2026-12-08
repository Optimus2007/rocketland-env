"""Markdown tables for RESULTS.md from the RL report files.

    python -m analysis.rl_tables --report results/rl/episode_metrics.json \
        --metrics "A=path/metrics.jsonl" "B=path/metrics.jsonl"

Every number is cut (not rounded) to the digits shown, so nothing is ever rounded up.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

OUTCOMES = ["landed", "crashed", "tipped_over", "flew_away", "timeout"]


def cut(x: float | None, nd: int = 1, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    v = x * 100 if pct else x
    f = 10**nd
    v = math.floor(v * f + 1e-9) / f if v >= 0 else math.ceil(v * f - 1e-9) / f
    return f"{v:.{nd}f}" + ("%" if pct else "")


def ci(d: dict, pct: bool = True) -> str:
    lo, hi = d["ci95"]
    return f"{cut(d['rate'], 1, pct)} ({cut(lo, 1, pct)} to {cut(hi, 1, pct)})"


def outcome_table(report: dict) -> str:
    out = []
    for tier, pilots in report["tiers"].items():
        out += [
            f"**{tier}**",
            "",
            "| pilot | flights | landed | crashed | tipped over | flew away | out of time |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, s in pilots.items():
            cells = [ci(s[k]) for k in OUTCOMES]
            out.append(f"| {label} | {s['n_episodes']} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def prediction_table(report: dict) -> str:
    out = []
    for tier, pilots in report["tiers"].items():
        out += [
            f"**{tier}**",
            "",
            "| pilot | scored turns | hit rate (95% CI) | constant speed guess on the same turns "
            "| difference (95% CI) | mean confidence | ECE (10 bins) |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, s in pilots.items():
            naive = s.get("naive_hit_rate")
            naive = naive["rate"] if isinstance(naive, dict) else naive
            out.append(
                f"| {label} | {s['scored_turns']} | {ci(s['hit_rate'])} | {cut(naive, 1, True)} "
                f"| {ci(s['hit_minus_naive'])} | {cut(s['mean_confidence'], 2)} "
                f"| {cut(s['ece_10_bins'], 3)} |"
            )
        out.append("")
    return "\n".join(out)


def training_table(metrics: dict[str, Path]) -> str:
    keys = [
        ("action", "action reward", 3, False),
        ("landed_after_takeover", "landed after takeover", 1, True),
        ("hit_rate", "prediction hit rate", 1, True),
        ("mean_abs_alt_err", "mean altitude error (m)", 2, False),
        ("calibration", "calibration (1 minus Brier)", 3, False),
        ("mean_throttle", "mean throttle", 3, False),
    ]
    out = [
        "| run | held out check at step | " + " | ".join(k[1] for k in keys) + " |",
        "|---|---|" + "---|" * len(keys),
    ]
    for label, path in metrics.items():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        ev = [r for r in rows if "eval_action" in r]
        for r in (ev[0], ev[len(ev) // 2], ev[-1]):
            cells = [cut(r[f"eval_{k}"], nd, pct) for k, _, nd, pct in keys]
            out.append(f"| {label} | {r['step']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--metrics", nargs="*", default=[], help="label=metrics.jsonl")
    args = ap.parse_args()
    report = json.loads(args.report.read_text())
    print("## How each flight ended (rate, 95% bootstrap CI over flights)\n")
    print(outcome_table(report))
    print("## Predictions on full flights\n")
    print(prediction_table(report))
    if args.metrics:
        print("## Held out single step checks during training (128 states)\n")
        print(training_table({m.split("=", 1)[0]: Path(m.split("=", 1)[1]) for m in args.metrics}))


if __name__ == "__main__":
    main()
