"""Facts about individual flights that the summary tables don't cover.

    uv run python -m analysis.flight_notes

Writes ``results/flight_notes.json``: how high the flights ended, how high they got, and
for a few chosen episodes the confidence each turn and quotes from the model's reasoning,
copied word for word from the replay files. Runs that stopped early (for example on a
free tier quota) are marked as partial.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from rocketland.logging_utils import read_episode

ROOT = Path(__file__).resolve().parents[1]

RUNS = {
    "gemini-flash-lite-latest": "m2_gemini_flash_lite_latest_easy_t0.7",
    "gpt-oss-20b": "m2_openai_gpt_oss_20b_easy_t0.7",
    "gpt-oss-120b (gimbal mode)": "m2_gpt_oss_120b_easy_first15",
}

# (run key, episode file, turn numbers whose reasoning we quote)
QUOTES = [
    ("gpt-oss-20b", "easy_100003.jsonl", [5]),
    ("gpt-oss-20b", "easy_100003.jsonl", [20]),
    ("gemini-flash-lite-latest", "easy_100002.jsonl", [26, 29]),
]
CONFIDENCE_TRACE = [("gpt-oss-20b", "easy_100003.jsonl")]


def _thinking(turn: dict) -> str:
    text = (turn.get("reasoning") or "").strip()
    if not text:
        reply = turn.get("reply") or ""
        cut = reply.rfind('{"predict"')
        text = reply[:cut].strip() if cut >= 0 else ""
    return " ".join(text.split())


def run_notes(run: str) -> dict:
    files = sorted(
        f for f in (ROOT / "runs" / run / "episodes").glob("*.jsonl") if not f.name.startswith(".")
    )
    finished, unfinished = [], 0
    for f in files:
        recs = read_episode(f)
        if not recs or recs[-1]["type"] != "result":
            unfinished += 1
            continue
        steps = [r for r in recs if r["type"] == "step"]
        finished.append(
            {
                "episode": f.name,
                "outcome": recs[-1]["outcome"],
                "end_alt_m": round(steps[-1]["z"], 1),
                "max_alt_m": round(max(s["z"] for s in steps), 1),
                "max_climb_speed_mps": round(max(s["vz"] for s in steps), 1),
            }
        )
    ends = [e["end_alt_m"] for e in finished]
    return {
        "run": run,
        "finished_episodes": len(finished),
        "unfinished_episodes": unfinished,
        "partial": unfinished > 0,
        "median_end_alt_m": round(statistics.median(ends), 1) if ends else None,
        "episodes": finished,
    }


def main() -> None:
    notes: dict = {"runs": {}, "quotes": [], "confidence_traces": []}
    for name, run in RUNS.items():
        if (ROOT / "runs" / run).exists():
            notes["runs"][name] = run_notes(run)
    for name, ep, turns in QUOTES:
        path = ROOT / "runs" / RUNS[name] / "episodes" / ep
        if not path.exists():
            continue
        by_turn = {r["turn"]: r for r in read_episode(path) if r["type"] == "turn"}
        for n in turns:
            t = by_turn[n]
            notes["quotes"].append(
                {
                    "model": name,
                    "episode": ep,
                    "turn": n,
                    "observation": t["observation"].splitlines()[:2],
                    "thinking": _thinking(t),
                }
            )
    for name, ep in CONFIDENCE_TRACE:
        path = ROOT / "runs" / RUNS[name] / "episodes" / ep
        if path.exists():
            turns = [r for r in read_episode(path) if r["type"] == "turn" and r["prediction"]]
            notes["confidence_traces"].append(
                {
                    "model": name,
                    "episode": ep,
                    "confidence": [t["prediction"]["confidence"] for t in turns],
                    "abs_vz_err_mps": [round(abs(t["pred_error"]["vz_mps"]), 1) for t in turns],
                }
            )
    out = ROOT / "results" / "flight_notes.json"
    out.write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
