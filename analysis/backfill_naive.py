"""Add the "nothing changes" prediction baseline to results files written before it existed.

    uv run python -m analysis.backfill_naive results/<file>.json [...]

Reads the replay files of the run (runs/<run_name>/episodes) and scores, on the same
turns the model was scored on, the guess that the rocket keeps its current vertical speed
for one more interval. Same numbers ``stats.summarise`` now produces for new runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from rocketland.config import SimConfig
from rocketland.logging_utils import read_episode

ROOT = Path(__file__).resolve().parents[1]


def naive_from_replays(run_dir: Path, tier: str, cfg: SimConfig) -> dict | None:
    alt, vz, hits = [], [], []
    for f in sorted((run_dir / "episodes").glob(f"{tier}_*.jsonl")):
        if f.name.startswith("."):
            continue
        recs = read_episode(f)
        if not recs or recs[-1]["type"] != "result":
            continue
        steps = {round(r["t"], 6): r for r in recs if r["type"] == "step"}
        for t in (r for r in recs if r["type"] == "turn"):
            if not t.get("format_ok") or not t.get("prediction"):
                continue
            s0 = steps.get(round(t["t"], 6))  # the logged state when the decision was made
            p, e = t["prediction"], t["pred_error"]
            if s0 is None or e["alt_m"] is None:
                continue
            actual_z, actual_vz = p["alt_m"] - e["alt_m"], p["vz_mps"] - e["vz_mps"]
            dt = cfg.decision_interval
            a = abs(s0["z"] + s0["vz"] * dt - actual_z)
            v = abs(s0["vz"] - actual_vz)
            alt.append(a)
            vz.append(v)
            hits.append(1.0 if a <= cfg.pred_tol_alt and v <= cfg.pred_tol_vz else 0.0)
    if not hits:
        return None
    return {
        "naive_mean_abs_alt_err_m": float(np.mean(alt)),
        "naive_mean_abs_vz_err_mps": float(np.mean(vz)),
        "naive_hit_rate": float(np.mean(hits)),
    }


def main() -> None:
    cfg = SimConfig()
    for name in sys.argv[1:]:
        path = Path(name)
        d = json.loads(path.read_text())
        run_dir = ROOT / "runs" / d["run_name"]
        for tier, summary in d["tiers"].items():
            extra = naive_from_replays(run_dir, tier, cfg)
            if extra:
                summary.update(extra)
                print(f"{path.name} {tier}: {extra}")
        path.write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    main()
