"""The official RocketLand benchmark score, in [0, 1]. Landing and fuel only.

    score = (0.70 + 0.10 * fuel) / 0.80   on a landing
    score = 0                             on anything else

``fuel`` is the fraction of the starting fuel left. So a landing scores 0.875 to 1, and a
crash, however soft, scores the same as flying away.

Predictions are reported next to the score as a separate diagnostic
(``rocketland.stats.prediction_diagnostic``) and never added to it: two training runs learned
to game a reward that paid for them (runs A and D in RESULTS.md).

The training reward in ``rocketland.reward`` is a different number for a different job. It
still gives partial credit for soft crashes.
"""

from __future__ import annotations

from rocketland.config import ScoreConfig
from rocketland.episode import EpisodeResult
from rocketland.sim import Outcome

SCORE_V1 = ScoreConfig()


def benchmark_score(result: EpisodeResult) -> float:
    """Score one finished episode. Reads only how the flight ended, never the replies."""
    if result.outcome != Outcome.SUCCESS:
        return 0.0
    c = SCORE_V1
    fuel = 0.0
    if result.fuel_start > 0:
        fuel = max(0.0, min(1.0, result.fuel_end / result.fuel_start))
    return (c.w_landing + c.w_fuel * fuel) / (c.w_landing + c.w_fuel)
