"""Turn replay files into GIFs and charts you can post or put in a README.

    uv sync --extra media
    uv run python -m analysis.make_media duel LEFT.jsonl RIGHT.jsonl --out flight.gif \
        --left-label "scripted controller" --right-label "gpt-oss-120b"
    uv run python -m analysis.make_media confidence EPISODE.jsonl --out confidence.png
    uv run python -m analysis.make_media steering --out steering.png

``duel`` plays two episodes side by side from the same start. If an episode has model
reasoning, the current thought is shown under that panel.
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import IdentityTransform

from rocketland.logging_utils import read_episode

ROOT = Path(__file__).resolve().parents[1]

# dark theme, categorical slots 1 to 3 of the validated reference palette
SURFACE = "#191919"
PANEL = "#202020"
TEXT = "#efefef"
TEXT_2 = "#9c9c9c"
GRID = "#2e2e2e"
BLUE = "#338ced"
ORANGE = "#e76624"
AQUA = "#00a888"
FLAME = "#ffc35a"

OUTCOME_TEXT = {
    "success": "LANDED",
    "crash": "CRASHED",
    "oob": "LOST CONTROL",
    "timeout": "OUT OF TIME",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.edgecolor": GRID,
        "figure.facecolor": SURFACE,
        "axes.facecolor": PANEL,
        "savefig.facecolor": SURFACE,
    }
)


@dataclass
class Flight:
    steps: list[dict]
    turns: list[dict]
    outcome: str
    end_t: float
    outcome_reason: str

    def state_at(self, t: float) -> dict:
        # steps are every 0.05 s; pick the last one at or before t
        i = min(round(t / 0.05), len(self.steps) - 1)
        return self.steps[max(i, 0)]

    def turn_at(self, t: float) -> dict | None:
        cur = None
        for tr in self.turns:
            if tr["t"] <= t + 1e-9:
                cur = tr
        return cur


def load_flight(path: Path) -> Flight:
    recs = read_episode(path)
    steps = [r for r in recs if r["type"] == "step"]
    turns = [r for r in recs if r["type"] == "turn"]
    res = recs[-1] if recs[-1]["type"] == "result" else {"outcome": "timeout"}
    outcome = res["outcome"]
    reason = OUTCOME_TEXT.get(outcome, outcome.upper())
    last = steps[-1]
    if outcome == "oob":
        if abs(math.degrees(last["theta"])) >= 89:
            reason = "TIPPED OVER"
        elif last["z"] > 1900:
            reason = "FLEW AWAY"
    return Flight(steps, turns, outcome, last["t"], reason)


def _thought(turn: dict | None, width: int = 46, lines: int = 4) -> str:
    if turn is None:
        return ""
    text = (turn.get("reasoning") or "").strip()
    if not text:
        # models without a separate thinking field write it before the JSON
        reply = turn.get("reply") or ""
        cut = reply.rfind('{"predict"')
        text = (reply[:cut] if cut >= 0 else "").strip().strip("`").strip()
    if not text:
        return ""
    text = " ".join(text.split())
    wrapped = textwrap.wrap(text, width)
    if len(wrapped) > lines:
        wrapped = wrapped[:lines]
        wrapped[-1] = wrapped[-1][: width - 3].rstrip(" .,") + "..."
    return "\n".join(wrapped)


def _rocket_shapes(ax, x: float, z: float, theta: float, throttle: float, size: float):
    """Rocket body and flame in display pixels, so the rocket keeps its shape
    whatever the axis scales are."""
    px, py = ax.transData.transform((x, z))
    L, W = size, size * 0.24
    s, c = math.sin(theta), math.cos(theta)

    def rot(dx: float, dy: float) -> tuple[float, float]:
        # positive theta leans right, so the nose moves toward +x
        return (px + dx * c + dy * s, py - dx * s + dy * c)

    body = [rot(-W / 2, 0), rot(W / 2, 0), rot(W / 2, L * 0.78), rot(0, L), rot(-W / 2, L * 0.78)]
    flame_len = L * 0.55 * throttle
    flame = [rot(-W * 0.35, 0), rot(W * 0.35, 0), rot(0, -flame_len)] if throttle > 0 else None
    return body, flame


@dataclass
class Panel:
    ax: plt.Axes
    flight: Flight
    color: str
    label: str
    sublabel: str


def _setup_panel(p: Panel) -> dict:
    ax, f = p.ax, p.flight
    xs = [s["x"] for s in f.steps]
    zs = [s["z"] for s in f.steps]
    zmax = max(max(zs) * 1.08, 50)
    xr = max(40.0, max(abs(v) for v in xs) * 1.25)
    ax.set_xlim(-xr, xr)
    ax.set_ylim(-zmax * 0.03, zmax)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    ax.set_ylabel("altitude (m)", fontsize=9)
    ax.axhline(0, color=TEXT_2, linewidth=1.5)
    ax.add_patch(
        Rectangle((-10, -zmax * 0.012), 20, zmax * 0.012, color=TEXT, alpha=0.85, linewidth=0)
    )
    ax.set_title(p.label, color=TEXT, fontsize=14, fontweight="bold", loc="left", pad=22)
    ax.text(0, 1.015, p.sublabel, transform=ax.transAxes, color=TEXT_2, fontsize=10, va="bottom")
    (trail,) = ax.plot([], [], color=p.color, linewidth=2, alpha=0.9, solid_capstyle="round")
    body = Polygon([[0, 0]] * 3, closed=True, transform=IdentityTransform(), color=p.color)
    flame = Polygon([[0, 0]] * 3, closed=True, transform=IdentityTransform(), color=FLAME)
    for patch in (flame, body):
        patch.set_clip_on(False)
        ax.add_artist(patch)
    readout = ax.text(
        0.98,
        0.97,
        "",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=10,
        family="DejaVu Sans Mono",
        color=TEXT,
        zorder=1,
        bbox={"boxstyle": "round,pad=0.35", "fc": PANEL, "ec": GRID, "alpha": 0.9},
    )
    badge = ax.text(
        0.5,
        0.55,
        "",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold",
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.4", "fc": SURFACE, "ec": p.color, "lw": 2},
    )
    badge.set_visible(False)
    return {"trail": trail, "body": body, "flame": flame, "readout": readout, "badge": badge}


def duel(
    left: Path,
    right: Path,
    out: Path,
    left_label: str,
    right_label: str,
    left_sub: str,
    right_sub: str,
    title: str,
    speed: float = 3.0,
    fps: int = 12,
    hold_s: float = 2.5,
    right_color: str = ORANGE,
    left_note: str = "",
) -> None:
    fl, fr = load_flight(left), load_flight(right)
    fig = plt.figure(figsize=(12, 6.75), dpi=100)
    fig.text(0.04, 0.95, title, fontsize=17, fontweight="bold", color=TEXT, va="top")
    has_thoughts = any(_thought(t) for t in fr.turns)
    bottom = 0.30 if has_thoughts else 0.09
    axl = fig.add_axes([0.07, bottom, 0.40, 0.84 - bottom - 0.04])
    axr = fig.add_axes([0.56, bottom, 0.40, 0.84 - bottom - 0.04])
    panels = [
        Panel(axl, fl, BLUE, left_label, left_sub),
        Panel(axr, fr, right_color, right_label, right_sub),
    ]
    arts = [_setup_panel(p) for p in panels]
    thought = None
    if has_thoughts:
        fig.text(0.56, 0.235, "what it was thinking", fontsize=10, color=TEXT_2, va="bottom")
        thought = fig.text(
            0.56, 0.225, "", fontsize=11, color=TEXT, va="top", style="italic", linespacing=1.35
        )
    if has_thoughts and left_note:
        fig.text(0.07, 0.235, left_note, fontsize=11, color=TEXT_2, va="top", linespacing=1.35)
    fig.text(
        0.04,
        0.02,
        "github.com/Optimus2007/rocketland-env",
        fontsize=9,
        color=TEXT_2,
        va="bottom",
    )

    end = max(fl.end_t, fr.end_t)
    n_play = math.ceil(end / speed * fps) + 1
    n_frames = n_play + int(hold_s * fps)

    def draw(i: int):
        t = min(i * speed / fps, end)
        changed = []
        for p, a in zip(panels, arts, strict=True):
            f = p.flight
            tt = min(t, f.end_t)
            st = f.state_at(tt)
            upto = f.steps[: min(round(tt / 0.05) + 1, len(f.steps))]
            a["trail"].set_data([s["x"] for s in upto], [s["z"] for s in upto])
            body, flame = _rocket_shapes(p.ax, st["x"], st["z"], st["theta"], st["throttle"], 34)
            a["body"].set_xy(body)
            if flame:
                a["flame"].set_xy(flame)
                a["flame"].set_visible(True)
            else:
                a["flame"].set_visible(False)
            a["readout"].set_text(
                f"T+{tt:4.1f}s  alt {st['z']:4.0f} m  vz {st['vz']:+5.1f}  "
                f"tilt {math.degrees(st['theta']):+4.0f}°"
            )
            done = t >= f.end_t
            a["badge"].set_text(f.outcome_reason)
            a["badge"].set_visible(done)
            changed += list(a.values())
        if thought is not None:
            thought.set_text(_thought(fr.turn_at(min(t, fr.end_t))))
            changed.append(thought)
        return changed

    anim = FuncAnimation(fig, draw, frames=n_frames, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n_frames} frames)")


def confidence_chart(path: Path, out: Path, label: str, color: str = AQUA) -> None:
    """Two stacked panels on one time axis: how wrong the prediction was, and how sure
    the model said it was. Two measures, two axes, never one shared y."""
    f = load_flight(path)
    turns = [t for t in f.turns if t.get("prediction") and t.get("pred_error")]
    ts = [t["turn"] for t in turns]
    err = [abs(t["pred_error"]["vz_mps"]) for t in turns]
    conf = [t["prediction"]["confidence"] for t in turns]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.75), dpi=100, sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.12, hspace=0.45)
    fig.text(
        0.04,
        0.95,
        f"{label}: as its predictions got worse, it got less sure",
        fontsize=17,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.04,
        0.885,
        "one turn = one second of flight. dashed line: within 2 m/s counts as a hit",
        fontsize=11,
        color=TEXT_2,
        va="top",
    )
    for ax in (a1, a2):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=10)
    a1.bar(ts, err, color=color, width=0.7, edgecolor=PANEL, linewidth=2)
    a1.set_title("how far off its speed prediction was (m/s)", loc="left", fontsize=12, color=TEXT)
    a1.axhline(2.0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    a2.plot(
        ts,
        conf,
        color=color,
        linewidth=2.5,
        marker="o",
        markersize=8,
        markeredgecolor=PANEL,
        markeredgewidth=2,
    )
    a2.set_ylim(0, 1)
    a2.set_title("how confident it said it was", loc="left", fontsize=12, color=TEXT)
    a2.set_xlabel("turn", fontsize=10)
    for i in (0, len(ts) - 1):
        a2.annotate(
            f"{conf[i]:.2f}",
            (ts[i], conf[i]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=11,
            color=TEXT,
        )
    fig.text(0.04, 0.02, "github.com/Optimus2007/rocketland-env", fontsize=9, color=TEXT_2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def steering_chart(out: Path, llm_json: Path, pd_json: Path, llm_label: str) -> None:
    """Share of 'already tipping over' moments where the pilot pushed it further."""
    llm = json.loads(llm_json.read_text())
    pd = json.loads(pd_json.read_text())
    rows = [
        ("scripted controller", pd["wrong_way_fraction"], BLUE),
        (llm_label, llm["wrong_way_fraction"], ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=100)
    fig.subplots_adjust(left=0.27, right=0.93, top=0.72, bottom=0.14)
    fig.text(
        0.04,
        0.95,
        "when the rocket was already tipping over,",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.04,
        0.88,
        "how often did the pilot push it further?",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.04,
        0.80,
        f"direct gimbal control. gpt-oss-120b: {llm['falling_over_turns_with_gimbal']} moments "
        f"over {llm['episodes']} easy flights. scripted: {pd['falling_over_turns_with_gimbal']} "
        f"moments over {pd['episodes']} flights, all tiers",
        fontsize=11,
        color=TEXT_2,
        va="top",
    )
    for i, (name, v, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, v * 100, color=c, height=0.38)
        ax.text(
            v * 100 + 1.5, y, f"{v:.0%}", va="center", fontsize=20, fontweight="bold", color=TEXT
        )
        ax.text(-2, y, name, va="center", ha="right", fontsize=14, color=TEXT)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(True, axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=10)
    fig.text(0.04, 0.03, "github.com/Optimus2007/rocketland-env", fontsize=9, color=TEXT_2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def lineup(
    paths: list[Path],
    labels: list[str],
    colors: list[str],
    captions: list[str],
    out: Path,
    title: str,
    speed: float = 3.0,
    fps: int = 12,
    hold_s: float = 3.0,
) -> None:
    """Several flights side by side, each in its own panel, all on one clock."""
    flights = [load_flight(p) for p in paths]
    n = len(flights)
    fig = plt.figure(figsize=(12, 6.75), dpi=100)
    fig.text(0.04, 0.95, title, fontsize=17, fontweight="bold", color=TEXT, va="top")
    left, right, gap = 0.06, 0.985, 0.045
    w = (right - left - gap * (n - 1)) / n
    panels, arts = [], []
    for k, (f, lab, col, cap) in enumerate(zip(flights, labels, colors, captions, strict=True)):
        ax = fig.add_axes([left + k * (w + gap), 0.16, w, 0.62])
        p = Panel(ax, f, col, lab, cap)
        a = _setup_panel(p)
        p.ax.title.set_fontsize(12)
        if k:
            ax.set_ylabel("")
        a["readout"].set_fontsize(8.5)
        a["badge"].set_fontsize(13)
        panels.append(p)
        arts.append(a)
    fig.text(0.04, 0.03, "github.com/Optimus2007/rocketland-env", fontsize=9, color=TEXT_2)
    end = max(f.end_t for f in flights)
    n_frames = math.ceil(end / speed * fps) + 1 + int(hold_s * fps)

    def draw(i: int):
        t = min(i * speed / fps, end)
        for p, a in zip(panels, arts, strict=True):
            f = p.flight
            tt = min(t, f.end_t)
            st = f.state_at(tt)
            upto = f.steps[: min(round(tt / 0.05) + 1, len(f.steps))]
            a["trail"].set_data([s["x"] for s in upto], [s["z"] for s in upto])
            body, flame = _rocket_shapes(p.ax, st["x"], st["z"], st["theta"], st["throttle"], 26)
            a["body"].set_xy(body)
            a["flame"].set_visible(bool(flame))
            if flame:
                a["flame"].set_xy(flame)
            a["readout"].set_text(f"T+{tt:4.1f}s\nalt {st['z']:5.0f} m")
            a["badge"].set_text(f.outcome_reason)
            a["badge"].set_visible(t >= f.end_t)
        return []

    anim = FuncAnimation(fig, draw, frames=n_frames, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n_frames} frames)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("duel")
    d.add_argument("left", type=Path)
    d.add_argument("right", type=Path)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--left-label", default="scripted controller")
    d.add_argument("--right-label", default="model")
    d.add_argument("--left-sub", default="")
    d.add_argument("--right-sub", default="")
    d.add_argument("--title", default="same start, two pilots")
    d.add_argument("--speed", type=float, default=3.0)
    d.add_argument("--fps", type=int, default=12)
    d.add_argument("--right-color", default=ORANGE)
    d.add_argument("--left-note", default="")
    lu = sub.add_parser("lineup", help="pairs of EPISODE LABEL COLOR CAPTION")
    lu.add_argument("spec", nargs="+")
    lu.add_argument("--out", type=Path, required=True)
    lu.add_argument("--title", default="")
    lu.add_argument("--speed", type=float, default=3.0)
    c = sub.add_parser("confidence")
    c.add_argument("episode", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--label", default="model")
    s = sub.add_parser("steering")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument(
        "--llm", type=Path, default=ROOT / "results/m2_gpt_oss_120b_easy_first15_steering.json"
    )
    s.add_argument("--pd", type=Path, default=ROOT / "results/m1_pd_eval_steering.json")
    s.add_argument("--llm-label", default="gpt-oss-120b")
    a = ap.parse_args()
    if a.cmd == "duel":
        duel(
            a.left,
            a.right,
            a.out,
            a.left_label,
            a.right_label,
            a.left_sub,
            a.right_sub,
            a.title,
            a.speed,
            a.fps,
            right_color=a.right_color,
            left_note=a.left_note.replace("\\n", "\n"),
        )
    elif a.cmd == "lineup":
        q = a.spec
        if len(q) % 4:
            raise SystemExit("lineup takes groups of four: EPISODE LABEL COLOR CAPTION")
        groups = [q[k : k + 4] for k in range(0, len(q), 4)]
        lineup(
            [Path(g[0]) for g in groups],
            [g[1] for g in groups],
            [g[2] for g in groups],
            [g[3] for g in groups],
            a.out,
            a.title,
            a.speed,
        )
    elif a.cmd == "confidence":
        confidence_chart(a.episode, a.out, a.label)
    else:
        steering_chart(a.out, a.llm, a.pd, a.llm_label)


if __name__ == "__main__":
    main()
