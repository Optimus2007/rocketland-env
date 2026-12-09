"""Chart of the reverse curriculum runs: landing rate at the current handover level per step.

Each run is LABEL=PATH, or LABEL=PATH@OFFSET for a run that started from another run's
checkpoint (R2 started from R's step 25 adapter, so its step 1 is drawn at step 26).

    python -m analysis.rl_curriculum_plot \
        --run "R (H100)=runs/rl_modal/R/train/metrics.jsonl" \
        --run "R2 (Kaggle T4s)=runs/kaggle_r2/out/train/metrics.jsonl@25" \
        --out results/rl/curriculum.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.rl_plots import GRID, SERIES, TEXT_2


def parse_run(spec: str) -> tuple[str, Path, int]:
    label, _, rest = spec.partition("=")
    path, _, offset = rest.partition("@")
    return label, Path(path), int(offset or 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=metrics.jsonl[@offset]")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for i, spec in enumerate(args.run):
        label, path, offset = parse_run(spec)
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        train = [r for r in rows if r.get("level") is not None]
        evals = [r for r in rows if "eval_success" in r]
        color = SERIES[i * 2 % len(SERIES)]
        steps = [r["step"] + offset for r in train]
        ax.plot(steps, [r["success_at_level"] for r in train], color=color, lw=2,
                label=f"{label}: training flights at the current level")
        ax.scatter([r["step"] + offset for r in evals], [r["eval_success"] for r in evals],
                   s=56, color=color, edgecolor="white", zorder=3, marker="D",
                   label=f"{label}: 20 full held out flights")
        bands: list[list] = []
        for r in train:
            if not bands or bands[-1][0] != r["handover_s"]:
                bands.append([r["handover_s"], r["step"] + offset, r["step"] + offset])
            bands[-1][2] = r["step"] + offset
        y = 0.97 - 0.07 * i
        for k, lo, hi in bands:
            ax.plot([lo - 0.4, hi + 0.4], [y - 0.045, y - 0.045], color=color, lw=3,
                    solid_capstyle="butt")
            ax.text((lo + hi) / 2, y, f"{k} s", color=color, fontsize=8.5, ha="center", va="top")
    ax.axhline(0.5, color=GRID, lw=1, ls="--")
    ax.text(8, 0.52, "bar to move on, 2 steps in a row", color=TEXT_2, ha="left", fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("training steps since the SFT model")
    ax.set_ylabel("share of flights landed")
    ax.text(0.01, -0.17,
            "bars at the top: seconds of flight the model controls before the scripted touchdown",
            transform=ax.transAxes, color=TEXT_2, fontsize=8)
    ax.set_title("Reverse curriculum GRPO from the SFT model", loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 0.84), frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
