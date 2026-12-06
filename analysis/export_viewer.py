"""Copy a hand picked set of replay files into the 3D viewer and write its index.

    uv run python -m analysis.export_viewer

Replays live in runs/ (not committed). The viewer ships a few of them in
viewer/public/episodes/ so the deployed site has something to play. Numbers are
rounded on the way to keep the files small; the viewer doesn't need 15 digits.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "viewer" / "public" / "episodes"

# (run folder, episode, pilot name shown in the picker, short note)
EPISODES = [
    ("m1_pd_tilt_eval", "easy_100003", "scripted controller (tilt)", ""),
    ("m1_pd_eval", "easy_100003", "scripted controller (nozzle)", ""),
    ("m2_gemini_flash_lite_latest_easy_t0.7", "easy_100003", "gemini-flash-lite", "hovers"),
    ("m2_gpt_oss_120b_easy_first15", "easy_100003", "gpt-oss-120b (nozzle)", "tips over"),
    ("m2_openai_gpt_oss_20b_first3", "easy_100003", "gpt-oss-20b", "flies away"),
    ("m1_random_eval", "easy_100003", "random actions", ""),
    ("m1_pd_tilt_eval", "short_100013", "scripted controller (tilt)", ""),
    (
        "m3_base_qwen3_1.7b_short_diag",
        "short_100013",
        "Qwen3-1.7B, no training",
        "copies the example",
    ),
    ("m3_qwen3_1.7b_base", "short_100032", "Qwen3-1.7B, no training", "climbs"),
    ("m1_pd_tilt_eval", "short_100032", "scripted controller (tilt)", ""),
    (
        "m3_qwen3_1.7b_sft_grpo",
        "short_100032",
        "Qwen3-1.7B, trained",
        "one of 2 landings in 100",
    ),
    ("m3_qwen3_1.7b_sft_grpo", "short_100013", "Qwen3-1.7B, trained", "typical crash"),
    ("m3_qwen3_1.7b_sft", "short_100049", "Qwen3-1.7B, copied the script", "lands"),
    ("m1_pd_tilt_eval", "hard_100002", "scripted controller (tilt)", "gusty wind"),
    ("m1_pd_tilt_eval", "hard_100005", "scripted controller (tilt)", "wind wins"),
]

PAIRS = [
    (
        "m1_pd_tilt_eval/easy_100003",
        "m2_gemini_flash_lite_latest_easy_t0.7/easy_100003",
        "landing vs hovering (Gemini Flash Lite)",
    ),
    (
        "m1_pd_eval/easy_100003",
        "m2_gpt_oss_120b_easy_first15/easy_100003",
        "landing vs tipping over (gpt-oss-120b)",
    ),
    (
        "m1_pd_tilt_eval/easy_100003",
        "m2_openai_gpt_oss_20b_first3/easy_100003",
        "landing vs flying away (gpt-oss-20b)",
    ),
    (
        "m1_pd_tilt_eval/short_100013",
        "m3_base_qwen3_1.7b_short_diag/short_100013",
        "small model before RL (Qwen3-1.7B)",
    ),
    (
        "m3_qwen3_1.7b_base/short_100032",
        "m3_qwen3_1.7b_sft_grpo/short_100032",
        "small model before vs after training (a rare landing)",
    ),
    (
        "m1_pd_tilt_eval/short_100013",
        "m3_qwen3_1.7b_sft_grpo/short_100013",
        "small model after training, a typical flight",
    ),
    (
        "m1_pd_tilt_eval/hard_100002",
        "m1_pd_tilt_eval/hard_100005",
        "hard tier: the script lands one, wind beats it on another",
    ),
]

OUTCOME = {"success": "landed", "crash": "crashed", "timeout": "out of time", "oob": "lost control"}


def _round(v, digits: int):
    if isinstance(v, float):
        return round(v, digits) if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _round(x, digits) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x, digits) for x in v]
    return v


def out_name(run: str, episode: str) -> str:
    return f"{run}__{episode}.jsonl"


def export() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.jsonl"):
        old.unlink(missing_ok=True)  # macOS ._ twins vanish with their file on exFAT
    index = {"episodes": [], "pairs": []}
    for run, episode, pilot, note in EPISODES:
        src = ROOT / "runs" / run / "episodes" / f"{episode}.jsonl"
        lines, result, header = [], None, None
        for raw in src.read_text().splitlines():
            if not raw.strip():
                continue
            rec = json.loads(raw)
            # 4 decimal places is plenty for drawing and keeps the files small
            rec = _round(rec, 4)
            if rec["type"] == "header":
                header = rec
            if rec["type"] == "result":
                result = rec
            lines.append(json.dumps(rec, separators=(",", ":")))
        name = out_name(run, episode)
        (OUT / name).write_text("\n".join(lines) + "\n")
        index["episodes"].append(
            {
                "file": name,
                "pilot": pilot,
                "tier": header["tier"],
                "seed": header["seed"],
                "outcome": OUTCOME.get(result["outcome"], result["outcome"])
                if result
                else "unfinished",
                "note": note,
            }
        )
    for a, b, title in PAIRS:
        index["pairs"].append(
            {"a": out_name(*a.split("/")), "b": out_name(*b.split("/")), "title": title}
        )
    (OUT / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    size = sum(p.stat().st_size for p in OUT.glob("*.jsonl"))
    print(f"wrote {len(index['episodes'])} episodes ({size / 1e6:.1f} MB) to {OUT}")


if __name__ == "__main__":
    export()
