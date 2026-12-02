import json
import math
from pathlib import Path

import numpy as np
import pytest

from rocketland.config import EVAL_SEEDS, TIERS, TRAIN_SEEDS, SimConfig
from rocketland.tiers import episode_streams, sample_initial
from rocketland.wind import OUWind


def _inside(value: float, lo_hi: tuple[float, float]) -> bool:
    lo, hi = lo_hi
    return lo <= value <= hi


@pytest.mark.parametrize("tier", list(TIERS.values()), ids=list(TIERS))
def test_initial_conditions_inside_ranges(tier):
    cfg = SimConfig()
    v = tier.hidden_variation
    for seed in list(EVAL_SEEDS) + list(range(300)):
        ic = sample_initial(cfg, tier, episode_streams(seed).initial)
        assert _inside(ic.z, tier.alt)
        assert _inside(ic.x, tier.x)
        assert _inside(ic.vz, tier.vz)
        assert _inside(ic.vx, tier.vx)
        assert _inside(math.degrees(ic.theta), tier.tilt_deg)
        assert abs(ic.wind_mean) <= tier.wind_mean_max
        assert ic.fuel == pytest.approx(cfg.fuel_capacity * tier.fuel_frac)
        assert ic.omega == 0.0
        assert cfg.dry_mass * (1 - v) <= ic.dry_mass <= cfg.dry_mass * (1 + v)
        assert cfg.T_max * (1 - v) <= ic.T_max <= cfg.T_max * (1 + v)


def test_easy_and_medium_have_no_hidden_variation():
    cfg = SimConfig()
    for name in ("easy", "medium"):
        ic = sample_initial(cfg, TIERS[name], episode_streams(5).initial)
        assert (ic.dry_mass, ic.T_max) == (cfg.dry_mass, cfg.T_max)


def test_train_and_eval_seeds_disjoint():
    assert set(TRAIN_SEEDS).isdisjoint(EVAL_SEEDS)
    assert len(EVAL_SEEDS) == 200


def test_committed_eval_seed_file_matches_config():
    path = Path(__file__).parents[1] / "rocketland" / "eval_seeds.json"
    data = json.loads(path.read_text())
    for name in TIERS:
        assert data[name] == list(EVAL_SEEDS)


def test_sampling_is_deterministic():
    cfg, tier = SimConfig(), TIERS["hard"]
    a = sample_initial(cfg, tier, episode_streams(42).initial)
    b = sample_initial(cfg, tier, episode_streams(42).initial)
    assert a == b


def test_wind_zero_sigma_is_constant():
    w = OUWind(0.4, 0.0, 5.0, np.random.default_rng(0))
    for _ in range(100):
        assert w.step(0.05) == pytest.approx(0.4)


def test_wind_long_run_statistics():
    w = OUWind(0.5, 0.8, 5.0, np.random.default_rng(0))
    samples = np.array([w.step(0.05) for _ in range(400_000)])
    assert samples.mean() == pytest.approx(0.5, abs=0.06)
    assert samples.std() == pytest.approx(0.8, rel=0.08)


def test_wind_deterministic_per_seed():
    a = OUWind(0.0, 0.3, 5.0, np.random.default_rng(7))
    b = OUWind(0.0, 0.3, 5.0, np.random.default_rng(7))
    assert [a.step(0.05) for _ in range(50)] == [b.step(0.05) for _ in range(50)]
