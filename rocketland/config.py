"""All physical constants, termination thresholds and tier definitions.

Nothing else in the package should hard code a number that belongs here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    """Vehicle, physics and termination constants (SPEC section 4.3 and 4.6)."""

    # vehicle
    dry_mass: float = 1000.0  # kg
    fuel_capacity: float = 500.0  # kg
    T_max: float = 37000.0  # N
    # SPEC started at 0.4, but then min thrust is above the weight even with a full tank,
    # so the rocket can never hover. With 1 s holds that turns the last few metres into a
    # trap (min throttle climbs, engine off drops 9.8 m/s per second). 0.25 lets it hover
    # at every mass from full to dry. Changed in M1, recorded in the README.
    min_throttle: float = 0.25
    Isp: float = 250.0  # s
    g0: float = 9.80665  # m/s^2, used only for the rocket equation
    g: float = 9.81  # m/s^2, gravity on the rocket
    max_gimbal_deg: float = 10.0
    L_arm: float = 5.0  # m, engine to centre of mass
    inertia_k: float = 8.0  # m^2, I = inertia_k * mass
    drag_coeff: float = 0.02  # 1/s, linear drag on velocity
    ang_damping: float = 0.1  # 1/s

    # time
    dt: float = 0.05  # s, physics step
    decision_interval: float = 1.0  # s, one policy turn

    # success at touchdown
    success_vz: float = 2.0  # m/s
    success_vx: float = 1.0  # m/s
    success_x: float = 10.0  # m
    success_theta_deg: float = 5.0
    success_omega_deg: float = 10.0  # deg/s

    # out of bounds
    oob_x: float = 1000.0  # m
    oob_z: float = 2000.0  # m
    oob_theta_deg: float = 90.0

    # tilt autopilot, used when the policy asks for a target tilt instead of a gimbal angle.
    # A PD loop on tilt and spin that runs every physics step (20 Hz), like the attitude loop
    # of a real lander. It only knows the nominal mass and thrust. With these gains it
    # settles in about 2 s with little overshoot.
    autopilot_kp: float = 4.0  # 1/s^2
    autopilot_kd: float = 3.6  # 1/s
    max_target_tilt_deg: float = 30.0

    # prediction tolerance used for a "hit" (SPEC 5.3)
    pred_tol_alt: float = 10.0  # m
    pred_tol_vz: float = 2.0  # m/s

    @property
    def steps_per_interval(self) -> int:
        n = round(self.decision_interval / self.dt)
        if abs(n * self.dt - self.decision_interval) > 1e-9:
            raise ValueError("decision_interval must be a whole number of physics steps")
        return n


@dataclass(frozen=True)
class TierConfig:
    """Initial condition ranges and disturbances for one difficulty tier (SPEC section 6).

    Ranges are (low, high) and sampled uniformly. Symmetric ranges like "x within 20 m"
    are written as (-20, 20).
    """

    name: str
    alt: tuple[float, float]  # m
    x: tuple[float, float]  # m
    vz: tuple[float, float]  # m/s
    vx: tuple[float, float]  # m/s
    tilt_deg: tuple[float, float]
    wind_mean_max: float  # per episode mean drawn uniformly from [-max, max], m/s^2
    wind_sigma: float  # long run std of the wind around its mean, m/s^2
    wind_tau: float  # s, how long a gust is remembered
    wind_obs_noise: float  # std of the noise on the wind reading shown to the policy, m/s^2
    fuel_frac: float  # starting fuel as a fraction of capacity
    hidden_variation: float  # dry mass and T_max each scaled by U(1-v, 1+v), never revealed
    max_turns: int


EASY = TierConfig(
    name="easy",
    alt=(300.0, 400.0),
    x=(-20.0, 20.0),
    vz=(-30.0, -20.0),
    vx=(-2.0, 2.0),
    tilt_deg=(-2.0, 2.0),
    wind_mean_max=0.0,
    wind_sigma=0.0,
    wind_tau=5.0,
    wind_obs_noise=0.0,
    fuel_frac=1.0,
    hidden_variation=0.0,
    max_turns=30,
)

MEDIUM = TierConfig(
    name="medium",
    alt=(400.0, 600.0),
    x=(-150.0, 150.0),
    vz=(-45.0, -30.0),
    vx=(-8.0, 8.0),
    tilt_deg=(-6.0, 6.0),
    wind_mean_max=0.5,
    wind_sigma=0.3,
    wind_tau=5.0,
    wind_obs_noise=0.0,
    fuel_frac=0.8,
    hidden_variation=0.0,
    max_turns=40,
)

HARD = TierConfig(
    name="hard",
    alt=(500.0, 800.0),
    x=(-300.0, 300.0),
    vz=(-60.0, -40.0),
    vx=(-15.0, 15.0),
    tilt_deg=(-12.0, 12.0),
    wind_mean_max=1.0,
    wind_sigma=0.8,
    wind_tau=5.0,
    wind_obs_noise=0.3,
    fuel_frac=0.6,
    hidden_variation=0.1,
    max_turns=50,
)

# Short debug variant of easy for training on a small GPU (SPEC section 10): lower, slower
# start and half the turns, so an episode is cheap and a small model gets some signal.
SHORT = TierConfig(
    name="short",
    alt=(130.0, 170.0),
    x=(-10.0, 10.0),
    vz=(-15.0, -10.0),
    vx=(-1.0, 1.0),
    tilt_deg=(-1.0, 1.0),
    wind_mean_max=0.0,
    wind_sigma=0.0,
    wind_tau=5.0,
    wind_obs_noise=0.0,
    fuel_frac=1.0,
    hidden_variation=0.0,
    max_turns=15,
)

TIERS: dict[str, TierConfig] = {t.name: t for t in (EASY, MEDIUM, HARD, SHORT)}

# Seeds (SPEC section 6). Train and eval never overlap.
TRAIN_SEEDS = range(0, 10_000)
EVAL_SEEDS = range(100_000, 100_200)


@dataclass(frozen=True)
class RewardConfig:
    """Weights and scales of the training reward (experimental). Weights must sum to 1.

    The defaults are the v0 reward, the one every run before v1.0 was trained and reported
    with. They stay as they are so those runs reproduce. The official benchmark score has
    its own config, ``ScoreConfig``, and never uses the prediction or calibration weights.
    """

    w_landing: float = 0.70
    w_fuel: float = 0.10
    w_prediction: float = 0.15
    w_calibration: float = 0.05
    crash_credit: float = 0.3  # crash landing score = crash_credit * exp(-impact / crash_scale)
    crash_scale: float = 10.0  # m/s
    pred_alt_scale: float = 20.0  # m
    pred_vz_scale: float = 4.0  # m/s

    @property
    def total_weight(self) -> float:
        return self.w_landing + self.w_fuel + self.w_prediction + self.w_calibration


REWARD_V0 = RewardConfig()


@dataclass(frozen=True)
class ScoreConfig:
    """The benchmark score, version v1: landing and fuel only, no credit for a crash
    (rocketland/score.py).

    Frozen. Changing a number here means a new score version.
    """

    w_landing: float = 0.70
    w_fuel: float = 0.10


ACTION_MODES = ("tilt", "gimbal")
# "v1": the reply format example uses placeholders. "v0": the prompt every run before v1.0
# saw, whose example was a real action (throttle 0.8, tilt -2) that weak models copied.
PROMPT_VERSIONS = ("v1", "v0")
# "v1": landing and fuel only. "v0": the old headline number, the training reward total.
SCORE_VERSIONS = ("v1", "v0")
# What the system prompt says the model is scored on. "both" is the standard prompt: in v1 it
# states the benchmark score exactly, in v0 it says predictions and confidence count. The
# other two are for the dark room probe (analysis/dark_room.py): does a model told it is
# scored only on predictions make its rocket easier to predict instead of landing it?
SCORING_MODES = ("both", "prediction", "landing")


@dataclass(frozen=True)
class PromptConfig:
    max_history_turns: int = 6  # older turns are squashed to one line each (SPEC 5.2)
    # "tilt": the model asks for a target tilt and the autopilot steers (default).
    # "gimbal": the model sets the engine gimbal directly, the expert mode.
    action_mode: str = "tilt"
    scoring: str = "both"  # see SCORING_MODES
    prompt_version: str = "v1"  # see PROMPT_VERSIONS

    def __post_init__(self) -> None:
        if self.action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        if self.scoring not in SCORING_MODES:
            raise ValueError(f"scoring must be one of {SCORING_MODES}")
        if self.prompt_version not in PROMPT_VERSIONS:
            raise ValueError(f"prompt_version must be one of {PROMPT_VERSIONS}")
