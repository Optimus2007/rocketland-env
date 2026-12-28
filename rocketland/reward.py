"""Training reward (experimental), in [0, 1]. Not the benchmark score.

Two training runs gamed the prediction part of this reward without learning to land (runs
A and D in RESULTS.md), so it is a signal to train on and study, not a number to rank
models by. The official number is ``rocketland.score.benchmark_score``.

    landing      0.70  1 on success, 0.3 * exp(-impact / 10) on a crash, 0 otherwise
    fuel         0.10  fraction of the starting fuel left, only on success
    prediction   0.15  per turn exp(-|alt_err| / 20) * exp(-|vz_err| / 4)
    calibration  0.05  per turn 1 - (confidence - hit)^2, a Brier score

One change from the spec, to close a reward hack: prediction and calibration only earn
credit on turns where the engine was burning, and they are averaged over all turns.
Without this, a policy can switch the engine off and predict free fall, which is trivial
physics, and collect almost all 0.20 of those two terms while making no attempt to land.
Malformed turns earn 0 on both terms, so bad formatting is never better than any well
formed reply.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from rocketland.config import RewardConfig, SimConfig
from rocketland.episode import EpisodeResult, TurnRecord
from rocketland.sim import Outcome


@dataclass(frozen=True)
class RewardBreakdown:
    landing: float
    fuel: float
    prediction: float
    calibration: float
    total: float
    # reported, not rewarded
    format_error_rate: float
    n_clamps: int
    turns: int
    powered_turns: int

    def to_dict(self) -> dict:
        return asdict(self)


def landing_score(cfg: RewardConfig, result: EpisodeResult) -> float:
    if result.outcome == Outcome.SUCCESS:
        return 1.0
    if result.outcome == Outcome.CRASH and result.touchdown is not None:
        return cfg.crash_credit * math.exp(-result.touchdown.impact_speed / cfg.crash_scale)
    return 0.0


def turn_prediction_score(cfg: RewardConfig, rec: TurnRecord) -> float:
    if not rec.output.format_ok or rec.alt_err is None or rec.vz_err is None:
        return 0.0
    return math.exp(-abs(rec.alt_err) / cfg.pred_alt_scale) * math.exp(
        -abs(rec.vz_err) / cfg.pred_vz_scale
    )


def turn_calibration_score(rec: TurnRecord) -> float:
    pred = rec.output.prediction
    if not rec.output.format_ok or pred is None:
        return 0.0
    hit = 1.0 if rec.hit else 0.0
    return 1.0 - (pred.confidence - hit) ** 2


def compute_reward(
    result: EpisodeResult, cfg: RewardConfig | None = None, sim_cfg: SimConfig | None = None
) -> RewardBreakdown:
    """Training reward (experimental). The default config is the v0 reward."""
    cfg = cfg or RewardConfig()
    del sim_cfg  # reserved, the tolerances already live in the turn records
    records = result.turn_records
    n = len(records)
    powered = [r for r in records if r.applied_throttle > 0.0]

    landing = landing_score(cfg, result)
    fuel = 0.0
    if result.outcome == Outcome.SUCCESS and result.fuel_start > 0:
        fuel = max(0.0, min(1.0, result.fuel_end / result.fuel_start))
    prediction = sum(turn_prediction_score(cfg, r) for r in powered) / n if n else 0.0
    calibration = sum(turn_calibration_score(r) for r in powered) / n if n else 0.0

    total = (
        cfg.w_landing * landing
        + cfg.w_fuel * fuel
        + cfg.w_prediction * prediction
        + cfg.w_calibration * calibration
    )
    return RewardBreakdown(
        landing=landing,
        fuel=fuel,
        prediction=prediction,
        calibration=calibration,
        total=total,
        format_error_rate=result.format_error_rate,
        n_clamps=result.n_clamps,
        turns=result.turns,
        powered_turns=len(powered),
    )


# The clearer name. ``compute_reward`` stays because the training code and old scripts use it.
training_reward = compute_reward
