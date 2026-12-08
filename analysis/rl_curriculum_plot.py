"""Chart of the reverse curriculum run: landing rate at the current handover level per step.

    python -m analysis.rl_curriculum_plot --metrics runs/rl_modal/R/train/metrics.jsonl \
        --out results/rl/curriculum.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.rl_plots import GRID, SERIES, TEXT_2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.metrics.read_text().splitlines() if x.strip()]
    train = [r for r in rows if r.get("level") is not None]
    evals = [r for r in rows if "eval_success" in r]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    steps = [r["step"] for r in train]
    ax.plot(
        steps,
        [r["success_at_level"] for r in train],
        color=SERIES[0],
        lw=2,
        label="landed, training flights at the current level",
    )
    ax.scatter(
        [r["step"] for r in evals],
        [r["eval_success"] for r in evals],
        s=64,
        color=SERIES[1],
        zorder=3,
        label="landed, 20 full held out flights",
    )
    ax.axhline(0.5, color=TEXT_2, lw=1, ls="--")
    ax.text(
        steps[-1], 0.52, "bar to move on, 2 steps in a row", color=TEXT_2, ha="right", fontsize=9
    )
    bands: list[list] = []
    for r in train:
        if not bands or bands[-1][0] != r["handover_s"]:
            bands.append([r["handover_s"], r["step"], r["step"]])
        bands[-1][2] = r["step"]
    for i, (k, lo, hi) in enumerate(bands):
        if i:
            ax.axvline(lo - 0.5, color=GRID, lw=1.2)
        ax.text((lo + hi) / 2, 0.97, f"last {k} s", color=TEXT_2, fontsize=9, ha="center", va="top")
    ax.set_ylim(0, 1)
    ax.set_xlabel("training step")
    ax.set_ylabel("share of flights landed")
    ax.text(
        0.01,
        -0.16,
        "label above each band: seconds of flight the model controls before the scripted touchdown",
        transform=ax.transAxes,
        color=TEXT_2,
        fontsize=8,
    )
    ax.set_title(
        "Reverse curriculum GRPO from the SFT model (R), H100, stopped by the budget",
        loc="left",
        fontsize=11,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.88), frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
