"""Summary statistics for a set of episodes (SPEC section 8).

Everything here is per model x tier: success rate, reward and its components, prediction
errors, calibration (ECE with 10 bins plus reliability bins), touchdown speed, fuel used and
format errors, with 95% bootstrap confidence intervals over episodes.
"""

from __future__ import annotations

import math

import numpy as np

from rocketland.config import RewardConfig, SimConfig
from rocketland.episode import EpisodeResult, TurnRecord
from rocketland.reward import compute_reward


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap CI of the mean, resampling episodes."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return [math.nan, math.nan]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def calibration_bins(confidences, hits, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error and per bin stats for a reliability diagram."""
    conf = np.asarray(confidences, dtype=float)
    hit = np.asarray(hits, dtype=float)
    if conf.size == 0:
        return math.nan, []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    bins = []
    for b in range(n_bins):
        mask = which == b
        count = int(mask.sum())
        if count == 0:
            bins.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "count": 0})
            continue
        mean_conf = float(conf[mask].mean())
        acc = float(hit[mask].mean())
        ece += count / conf.size * abs(mean_conf - acc)
        bins.append(
            {
                "lo": float(edges[b]),
                "hi": float(edges[b + 1]),
                "count": count,
                "mean_confidence": mean_conf,
                "hit_rate": acc,
            }
        )
    return float(ece), bins


def _mean(xs) -> float | None:
    return float(np.mean(xs)) if len(xs) else None


def naive_prediction_errors(t: TurnRecord) -> tuple[float, float]:
    """Errors of the "nothing changes" guess: keep the current vertical speed for one more
    interval. A world model is only worth something if it beats this. Returns
    (alt error, vz error), predicted minus actual like the model's errors."""
    dt = t.result_state.t - t.state.t
    return (t.state.z + t.state.vz * dt - t.result_state.z, t.state.vz - t.result_state.vz)


def summarise(
    results: list[EpisodeResult],
    reward_cfg: RewardConfig | None = None,
    sim_cfg: SimConfig | None = None,
) -> dict:
    sim_cfg = sim_cfg or SimConfig()
    rewards = [compute_reward(r, reward_cfg) for r in results]
    success = [1.0 if r.success else 0.0 for r in results]
    outcomes: dict[str, int] = {}
    for r in results:
        outcomes[r.outcome.value] = outcomes.get(r.outcome.value, 0) + 1

    def comp(name: str) -> dict:
        vals = [getattr(rw, name) for rw in rewards]
        return {"mean": float(np.mean(vals)), "ci95": bootstrap_ci(vals)}

    turns = [t for r in results for t in r.turn_records]
    alt_err = [abs(t.alt_err) for t in turns if t.alt_err is not None]
    vz_err = [abs(t.vz_err) for t in turns if t.vz_err is not None]
    confs, hits = [], []
    naive_alt, naive_vz, naive_hits = [], [], []
    for t in turns:
        if t.output.format_ok and t.output.prediction is not None:
            confs.append(t.output.prediction.confidence)
            hits.append(1.0 if t.hit else 0.0)
            # the same turns scored for a guess with no physics in it at all
            a, v = naive_prediction_errors(t)
            naive_alt.append(abs(a))
            naive_vz.append(abs(v))
            naive_hits.append(
                1.0 if abs(a) <= sim_cfg.pred_tol_alt and abs(v) <= sim_cfg.pred_tol_vz else 0.0
            )
    ece, bins = calibration_bins(confs, hits)
    touch = [r.touchdown.impact_speed for r in results if r.touchdown is not None]
    return {
        "n_episodes": len(results),
        "success_rate": float(np.mean(success)),
        "success_rate_ci95": bootstrap_ci(success),
        "outcomes": outcomes,
        "reward": comp("total"),
        "reward_components": {k: comp(k) for k in ("landing", "fuel", "prediction", "calibration")},
        "mean_abs_alt_err_m": _mean(alt_err),
        "mean_abs_vz_err_mps": _mean(vz_err),
        "prediction_hit_rate": _mean(hits),
        "naive_mean_abs_alt_err_m": _mean(naive_alt),
        "naive_mean_abs_vz_err_mps": _mean(naive_vz),
        "naive_hit_rate": _mean(naive_hits),
        "mean_confidence": _mean(confs),
        "ece_10_bins": None if math.isnan(ece) else ece,
        "reliability_bins": bins,
        "mean_touchdown_speed": _mean(touch),
        "mean_fuel_used_kg": float(np.mean([r.fuel_start - r.fuel_end for r in results])),
        "mean_turns": float(np.mean([r.turns for r in results])),
        "format_error_rate": float(np.mean([r.format_error_rate for r in results])),
        "total_clamps": int(sum(r.n_clamps for r in results)),
    }
