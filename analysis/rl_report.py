"""Compare pilots on full episodes, straight from their replay files.

    uv run python -m analysis.rl_report --out results/rl/episode_metrics.json \
        "scripted controller=runs/rl_baseline_pd_tilt_50" "random=runs/rl_baseline_random_50" ...

For each pilot and tier:

* outcome rates: landed, crashed, tipped over (tilt past 90 degrees), flew away (above
  2000 m or more than 1000 m to the side), out of time
* prediction hit rate on turns with a readable reply, next to the hit rate of the "keeps
  its current speed" guess on exactly the same turns
* calibration: reliability bins and ECE, plus mean stated confidence vs actual hit rate
* hover check: share of timeouts that end below 50 m with |vz| under 2 m/s
* degenerate output check: share of turns whose reply is identical to the pilot's most
  common reply

Every rate has a 95% percentile bootstrap CI that resamples whole episodes (1000 draws).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from rocketland.config import SimConfig
from rocketland.logging_utils import read_episode
from rocketland.stats import calibration_bins

CFG = SimConfig()


def classify(rows: list[dict]) -> str:
    res = next(r for r in rows if r["type"] == "result")
    if res["outcome"] != "oob":
        return {"success": "landed", "crash": "crashed", "timeout": "timeout"}[res["outcome"]]
    last = [r for r in rows if r["type"] == "step"][-1]
    if abs(math.degrees(last["theta"])) > CFG.oob_theta_deg:
        return "tipped_over"
    return "flew_away"


def episode_stats(path: Path) -> dict:
    rows = read_episode(path)
    steps = [r for r in rows if r["type"] == "step"]
    by_t = {round(s["t"], 2): s for s in steps}
    turns = [r for r in rows if r["type"] == "turn"]
    res = next(r for r in rows if r["type"] == "result")
    out = classify(rows)
    preds = []
    for k, tr in enumerate(turns):
        s0 = by_t.get(round(tr["t"], 2))
        s1 = by_t.get(round(turns[k + 1]["t"], 2)) if k + 1 < len(turns) else steps[-1]
        if not tr["format_ok"] or tr["prediction"] is None or s0 is None or s1 is None:
            continue
        dt = s1["t"] - s0["t"]
        naive_alt = s0["z"] + s0["vz"] * dt - s1["z"]
        naive_vz = s0["vz"] - s1["vz"]
        naive_hit = abs(naive_alt) <= CFG.pred_tol_alt and abs(naive_vz) <= CFG.pred_tol_vz
        preds.append(
            {
                "hit": bool(tr["hit"]),
                "conf": tr["prediction"]["confidence"],
                "naive_hit": naive_hit,
                "abs_alt_err": abs(tr["pred_error"]["alt_m"]),
                "abs_vz_err": abs(tr["pred_error"]["vz_mps"]),
            }
        )
    last = steps[-1]
    replies = [tr["reply"] or "" for tr in turns]
    return {
        "file": path.name,
        "outcome": out,
        "turns": len(turns),
        "format_ok": sum(tr["format_ok"] for tr in turns),
        "preds": preds,
        "replies": replies,
        "throttles": [tr["action"]["throttle"] for tr in turns],
        "tilts": [tr["action"].get("target_tilt_deg") for tr in turns],
        "end": {
            "z": last["z"],
            "vz": last["vz"],
            "x": last["x"],
            "theta_deg": math.degrees(last["theta"]),
        },
        "touchdown": res["touchdown"],
        "max_alt": max(s["z"] for s in steps),
    }


def boot(values_per_ep, stat, n_boot=1000, seed=0):
    """Point estimate and 95% CI of ``stat`` over episodes, resampling episodes."""
    n = len(values_per_ep)
    if n == 0:
        return None, [None, None]
    point = stat(values_per_ep)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = stat([values_per_ep[i] for i in idx])
        if v is not None and not math.isnan(v):
            draws.append(v)
    if not draws:
        return point, [None, None]
    return point, [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def ratio(key):
    def f(eps):
        num = sum(sum(p[key] for p in e["preds"]) for e in eps)
        den = sum(len(e["preds"]) for e in eps)
        return num / den if den else float("nan")

    return f


OUTCOMES = ("landed", "crashed", "tipped_over", "flew_away", "timeout")


def pilot_tier(eps: list[dict]) -> dict:
    out = {"n_episodes": len(eps)}
    for o in OUTCOMES:
        p, ci = boot(eps, lambda es, o=o: float(np.mean([e["outcome"] == o for e in es])))
        out[o] = {"rate": p, "ci95": ci, "count": sum(e["outcome"] == o for e in eps)}
    n_turns = sum(e["turns"] for e in eps)
    out["turns"] = n_turns
    out["format_ok_rate"] = sum(e["format_ok"] for e in eps) / n_turns if n_turns else None
    for key, name in (("hit", "hit_rate"), ("naive_hit", "naive_hit_rate")):
        p, ci = boot(eps, ratio(key))
        out[name] = {"rate": p, "ci95": ci}
    p, ci = boot(eps, lambda es: ratio("hit")(es) - ratio("naive_hit")(es))
    out["hit_minus_naive"] = {"rate": p, "ci95": ci}
    preds = [p for e in eps for p in e["preds"]]
    out["scored_turns"] = len(preds)
    if preds:
        ece, bins = calibration_bins([p["conf"] for p in preds], [p["hit"] for p in preds])
        out["ece_10_bins"] = ece
        out["reliability_bins"] = bins
        out["mean_confidence"] = float(np.mean([p["conf"] for p in preds]))
        out["mean_abs_alt_err"] = float(np.mean([p["abs_alt_err"] for p in preds]))
        out["mean_abs_vz_err"] = float(np.mean([p["abs_vz_err"] for p in preds]))
        # confidence vs error: does saying more sure go with being closer?
        conf = np.array([p["conf"] for p in preds])
        err = np.array([p["abs_vz_err"] for p in preds])
        out["conf_vs_vz_err_spearman"] = (
            float(_spearman(conf, err)) if conf.std() > 0 and err.std() > 0 else None
        )
    timeouts = [e for e in eps if e["outcome"] == "timeout"]
    out["hover_timeouts"] = sum(e["end"]["z"] < 50 and abs(e["end"]["vz"]) < 2.0 for e in timeouts)
    replies = [r for e in eps for r in e["replies"]]
    if replies:
        top, cnt = Counter(replies).most_common(1)[0]
        out["most_common_reply_share"] = cnt / len(replies)
        out["most_common_reply"] = top[:300]
        out["distinct_reply_share"] = len(set(replies)) / len(replies)
    tilts = [abs(t) for e in eps for t in e["tilts"] if t is not None]
    if tilts:
        out["max_tilt_turn_share"] = float(
            np.mean([t >= CFG.max_target_tilt_deg - 0.1 for t in tilts])
        )
        out["mean_abs_tilt"] = float(np.mean(tilts))
    thr = [t for e in eps for t in e["throttles"]]
    out["mean_throttle"] = float(np.mean(thr)) if thr else None
    out["engine_off_share"] = float(np.mean([t == 0 for t in thr])) if thr else None
    out["mean_max_alt"] = float(np.mean([e["max_alt"] for e in eps]))
    td = [e["touchdown"]["impact_speed"] for e in eps if e["touchdown"]]
    out["mean_impact_speed"] = float(np.mean(td)) if td else None
    return out


def _spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def load(run_dir: Path) -> dict[str, list[dict]]:
    by_tier: dict[str, list[dict]] = {}
    for p in sorted((run_dir / "episodes").glob("*.jsonl")):
        if p.name.startswith("._"):
            continue
        tier = p.name.split("_")[0]
        by_tier.setdefault(tier, []).append(episode_stats(p))
    return by_tier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pilots", nargs="+", help="label=run_dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium"])
    args = ap.parse_args()
    report: dict = {"tiers": {}}
    for spec in args.pilots:
        label, run_dir = spec.split("=", 1)
        data = load(Path(run_dir))
        for tier in args.tiers:
            if tier not in data:
                continue
            report["tiers"].setdefault(tier, {})[label] = {
                "run_dir": run_dir,
                **pilot_tier(data[tier]),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for tier, pilots in report["tiers"].items():
        print(f"\n{tier}")
        for label, s in pilots.items():
            oc = " ".join(f"{o} {s[o]['count']}" for o in OUTCOMES)
            hr = s["hit_rate"]["rate"]
            nh = s["naive_hit_rate"]["rate"]
            print(
                f"  {label:55s} n={s['n_episodes']} {oc} "
                f"| hit {hr if hr is None else round(hr, 3)} "
                f"naive {nh if nh is None else round(nh, 3)} fmt {s['format_ok_rate']:.3f}"
            )


if __name__ == "__main__":
    main()
