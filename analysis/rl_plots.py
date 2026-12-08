"""Charts for the RL results.

    uv run python -m analysis.rl_plots --report results/rl/episode_metrics.json \
        --metrics "A all rewards=path/A/metrics.jsonl" "B no prediction=path/B/metrics.jsonl" \
        --out results/rl

Writes reward_curves.png, landing_rates.png and calibration.png. Same dark theme and
palette as analysis/make_media.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#191919"
TEXT = "#efefef"
TEXT_2 = "#9c9c9c"
GRID = "#2e2e2e"
# categorical slots 1 to 5, dark steps
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.edgecolor": GRID,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)

OUTCOMES = [
    ("landed", "landed"),
    ("crashed", "crashed"),
    ("tipped_over", "tipped over"),
    ("flew_away", "flew away"),
    ("timeout", "out of time"),
]


def smooth(y, k=9):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    pad = k // 2
    yp = np.pad(y, pad, mode="edge")
    return np.convolve(yp, np.ones(k) / k, mode="valid")


def reward_curves(metrics: dict[str, Path], out: Path) -> None:
    panels = [
        ("action", "action reward (1 s, then the scripted pilot)"),
        ("format", "format reward (reply parses)"),
        ("prediction", "prediction accuracy (logged for every run)"),
        ("calibration", "calibration, Brier (logged for every run)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        for i, (label, path) in enumerate(metrics.items()):
            rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            tr = [r for r in rows if key in r and r["step"] > 0]
            x = [r["step"] for r in tr]
            y = [r[key] for r in tr]
            c = SERIES[i]
            ax.plot(x, y, color=c, alpha=0.25, linewidth=1)
            ax.plot(x, smooth(y), color=c, linewidth=2, label=label)
            ev = [r for r in rows if f"eval_{key}" in r]
            ax.plot(
                [r["step"] for r in ev],
                [r[f"eval_{key}"] for r in ev],
                "o",
                color=c,
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
            )
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("training step")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Single step GRPO on Qwen3-1.7B. Lines: training batches (thin raw, thick 9 step mean). "
        "Dots: 128 held out states.",
        color=TEXT_2,
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out / "reward_curves.png", dpi=150)
    plt.close(fig)


def landing_rates(report: dict, out: Path) -> None:
    tiers = list(report["tiers"])
    fig, axes = plt.subplots(1, len(tiers), figsize=(6 * len(tiers), 0.6 + 0.55 * 6), squeeze=False)
    for ax, tier in zip(axes[0], tiers, strict=True):
        pilots = report["tiers"][tier]
        labels = list(pilots)[::-1]
        for yi, label in enumerate(labels):
            s = pilots[label]
            left = 0.0
            for oi, (key, _) in enumerate(OUTCOMES):
                w = s[key]["rate"] or 0.0
                if w > 0:
                    ax.barh(yi, w - 0.004, left=left + 0.002, height=0.6, color=SERIES[oi])
                    if w >= 0.08:
                        ax.text(
                            left + w / 2,
                            yi,
                            f"{w:.0%}",
                            ha="center",
                            va="center",
                            color="#ffffff",
                            fontsize=8,
                        )
                left += w
            ax.text(1.01, yi, f"n={s['n_episodes']}", va="center", color=TEXT_2, fontsize=8)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{tier} tier, how each flight ended", color=TEXT, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(len(OUTCOMES))]
    fig.legend(
        handles, [t for _, t in OUTCOMES], loc="lower center", ncol=len(OUTCOMES), frameon=False
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "landing_rates.png", dpi=150)
    plt.close(fig)


def calibration(report: dict, out: Path) -> None:
    tiers = list(report["tiers"])
    pilots = [
        p for p in report["tiers"][tiers[0]] if report["tiers"][tiers[0]][p].get("reliability_bins")
    ]
    pilots = [p for p in pilots if not p.startswith(("scripted", "random"))]
    if not pilots:
        return
    fig, axes = plt.subplots(
        len(tiers), len(pilots), figsize=(3.6 * len(pilots), 3.6 * len(tiers)), squeeze=False
    )
    for r, tier in enumerate(tiers):
        for c, label in enumerate(pilots):
            ax = axes[r][c]
            s = report["tiers"][tier].get(label)
            ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle="--")
            if s and s.get("reliability_bins"):
                bins = [b for b in s["reliability_bins"] if b["count"] > 0]
                xs = [b["mean_confidence"] for b in bins]
                ys = [b["hit_rate"] for b in bins]
                sizes = [12 + 120 * b["count"] / s["scored_turns"] for b in bins]
                ax.plot(xs, ys, color=SERIES[0], linewidth=2)
                ax.scatter(
                    xs, ys, s=sizes, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3
                )
                ax.text(
                    0.03,
                    0.95,
                    f"ECE {s['ece_10_bins']:.2f}\nsaid {s['mean_confidence']:.0%}, hit "
                    f"{s['hit_rate']['rate']:.0%}\n{s['scored_turns']} turns",
                    va="top",
                    fontsize=8,
                    color=TEXT,
                )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if r == 0:
                ax.set_title(label, color=TEXT, fontsize=9, loc="left", wrap=True)
            if c == 0:
                ax.set_ylabel(f"{tier}: share of hits")
            if r == len(tiers) - 1:
                ax.set_xlabel("stated confidence")
    fig.suptitle(
        "Calibration on full flights. Dot size = turns in the bin. Dashed line = perfectly honest.",
        color=TEXT_2,
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--metrics", nargs="*", default=[], help="label=metrics.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.report.read_text())
    if args.metrics:
        reward_curves(
            {m.split("=", 1)[0]: Path(m.split("=", 1)[1]) for m in args.metrics}, args.out
        )
    landing_rates(report, args.out)
    calibration(report, args.out)
    print("wrote charts to", args.out)


if __name__ == "__main__":
    main()
