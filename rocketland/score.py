"""The official RocketLand benchmark score, in [0, 1]. Landing and fuel only.

    score = (0.70 * landing + 0.10 * fuel) / 0.80

    landing  1 on a landing, 0.3 * exp(-impact speed / 10) on a crash, 0 otherwise
    fuel     fraction of the starting fuel left, only on a landing

So a landing scores at least 0.875 and nothing else can score more than 0.2625, however good
the predictions are. Predictions are reported next to the score as a separate diagnostic
(``rocketland.stats.prediction_diagnostic``) and never added to it: two training runs learned
to game a reward that paid for them (runs A and D in RESULTS.md).

The training reward in ``rocketland.reward`` is a different number for a different job.
"""

from __future__ import annotations

import math

from rocketland.config import ScoreConfig
from rocketland.episode import EpisodeResult
from rocketland.sim import Outcome

SCORE_V1 = ScoreConfig()


def benchmark_score(result: EpisodeResult) -> float:
    """Score one finished episode. Reads only how the flight ended, never the replies."""
    c = SCORE_V1
    landing = fuel = 0.0
    if result.outcome == Outcome.SUCCESS:
        landing = 1.0
        if result.fuel_start > 0:
            fuel = max(0.0, min(1.0, result.fuel_end / result.fuel_start))
    elif result.outcome == Outcome.CRASH and result.touchdown is not None:
        landing = c.crash_credit * math.exp(-result.touchdown.impact_speed / c.crash_scale)
    return (c.w_landing * landing + c.w_fuel * fuel) / (c.w_landing + c.w_fuel)
