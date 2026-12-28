"""Multi turn GRPO with a reverse curriculum: the model starts close to the ground first.

    python -m train.grpo_curriculum --tier easy --init-adapter path/to/sft --out out/R

Why: in the earlier multi turn run every one of 960 training flights crashed, so GRPO had
no landing to reinforce. Here the scripted controller flies the first part of a training
flight and hands over ``k`` seconds before its own touchdown. ``k`` starts at 3 s, so a
landing is within reach, and moves to the next level (5, 8, 12, 16, 20 s, then the whole
flight) once the model lands at least ``advance_at`` of its training flights at the
current level. A share of every batch replays earlier levels so they aren't forgotten.

Reward: landing and fuel only (prediction and calibration weights are 0), so there is no
prediction term for the model to game. Predictions are still scored and logged.

Everything else (sampling, the update, adapter syncing) is ``train.grpo.Trainer``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from baselines.pd_controller import PDController
from rocketland.batch import EpisodeRun, TurnSample
from rocketland.config import TIERS, TRAIN_SEEDS, PromptConfig, RewardConfig
from rocketland.episode import EpisodeStepper, PolicyOutput
from rocketland.reward import compute_reward
from rocketland.single_step import Action, replay
from train.grpo import GRPOConfig, Trainer, _count, build_samples, distinct_first_replies

LEVELS = (3, 5, 8, 12, 16, 20, 0)  # seconds of model control before touchdown, 0 = all
TASK_REWARD = RewardConfig(w_landing=0.9, w_fuel=0.1, w_prediction=0.0, w_calibration=0.0)


def task_reward(crash_credit: float, crash_scale: float) -> RewardConfig:
    """Landing and fuel only. ``crash_credit`` and ``crash_scale`` set how much a crash is
    worth: crash_credit * exp(-impact / crash_scale). A flight that runs out of time
    still scores 0, so with a bigger credit and a smaller scale a touchdown a little too
    fast ranks clearly above both a hard crash and hovering until time runs out."""
    return RewardConfig(
        w_landing=0.9,
        w_fuel=0.1,
        w_prediction=0.0,
        w_calibration=0.0,
        crash_credit=crash_credit,
        crash_scale=crash_scale,
    )


def scripted_flight(tier: str, seed: int) -> tuple[list[Action], bool]:
    """The scripted controller's actions for a whole flight (rounded like a written
    reply), and whether it landed."""
    stepper = EpisodeStepper(TIERS[tier], seed)
    pd = PDController(tilt_mode=True)
    actions: list[Action] = []
    while not stepper.done:
        out = pd(stepper.policy_input())
        thr, tilt = round(out.throttle, 2), round(float(out.target_tilt_deg or 0.0), 1)
        stepper.apply(PolicyOutput(throttle=thr, gimbal_deg=0.0, target_tilt_deg=tilt))
        actions.append((thr, tilt))
    return actions, bool(stepper.result().success)


def start_prefix(actions: list[Action], k: int) -> list[Action]:
    """Scripted actions to replay so the model gets the last ``k`` seconds (0 = all)."""
    if k <= 0 or k >= len(actions):
        return []
    return actions[: len(actions) - k]


def run_from_starts(
    generate,
    starts,
    group_size: int,
    reward_cfg: RewardConfig = TASK_REWARD,
    prompt_cfg: PromptConfig | None = None,
) -> list[EpisodeRun]:
    """Like ``rocketland.batch.run_batch`` but each flight begins from a replayed state.
    ``starts`` is a list of (tier, seed, prefix)."""
    slots = []
    for tier, seed, prefix in starts:
        for k in range(group_size):
            stepper, iface = replay(tier, seed, prefix, prompt_cfg=prompt_cfg)
            obs = iface.observation(stepper.policy_input())
            slots.append([seed, k, stepper, iface, obs, []])
    active = [s for s in slots if not s[2].done]
    while active:
        batch = [s[3].messages(s[4]) for s in active]
        replies = generate(batch)
        still = []
        for s, msgs, reply in zip(active, batch, replies, strict=True):
            s[5].append(TurnSample(msgs, reply))
            rec = s[2].apply(s[3].to_output(reply, s[4]))
            s[3].remember(rec)
            if not s[2].done:
                s[4] = s[3].observation(s[2].policy_input())
                still.append(s)
        active = still
    runs = []
    for seed, k, stepper, _, _, turns in slots:
        result = stepper.result()
        runs.append(EpisodeRun(seed, k, result, compute_reward(result, reward_cfg), turns))
    return runs


def parse_levels(text: str) -> tuple[int, ...]:
    """ "5,6,7,0" -> (5, 6, 7, 0). Seconds of model control, easiest first, 0 = all."""
    levels = tuple(int(x) for x in text.split(",") if x.strip())
    if not levels:
        raise ValueError("no levels given")
    return levels


@dataclass
class CurriculumConfig(GRPOConfig):
    tier: str = "easy"
    seeds_per_step: int = 8
    advance_at: float = 0.5  # landing rate at the current level needed to move on
    replay_share: float = 0.25  # share of seeds per step drawn from earlier levels
    time_budget_s: float = 0.0  # stop and save after this long, 0 = off
    turns_per_episode: int = 0  # use every model turn, flights here are short
    levels: str = ",".join(str(k) for k in LEVELS)  # handover seconds, easiest first, 0 = all
    start_level: int = 0  # index into levels, to resume a curriculum from a saved adapter
    crash_credit: float = TASK_REWARD.crash_credit  # crash score = credit * exp(-impact / scale)
    crash_scale: float = TASK_REWARD.crash_scale  # m/s


class CurriculumTrainer(Trainer):
    def __init__(self, cfg: CurriculumConfig, out: Path) -> None:
        super().__init__(cfg, out)
        self.ccfg = cfg
        self.levels = parse_levels(cfg.levels)
        if not 0 <= cfg.start_level < len(self.levels):
            raise ValueError(f"start_level {cfg.start_level} outside {self.levels}")
        self.level = cfg.start_level
        self._scripted: dict[int, list[Action]] = {}
        self.reward_cfg = task_reward(cfg.crash_credit, cfg.crash_scale)

    def _pick_seeds(self, n: int) -> list[int]:
        """Training seeds where the scripted controller lands, so every start is landable."""
        out: list[int] = []
        while len(out) < n:
            seed = self.rng.choice(list(TRAIN_SEEDS))
            if seed in out:
                continue
            if seed not in self._scripted:
                actions, ok = scripted_flight(self.ccfg.tier, seed)
                if not ok:
                    continue
                self._scripted[seed] = actions
            out.append(seed)
        return out

    def train(self) -> None:
        cfg = self.ccfg
        t_start = time.time()
        self.log({"step": 0, **self.evaluate(0)})
        history: list[float] = []
        step = 0
        for step in range(1, cfg.steps + 1):
            t0 = time.time()
            seeds = self._pick_seeds(cfg.seeds_per_step)
            n_replay = round(cfg.replay_share * len(seeds)) if self.level > 0 else 0
            levels = [self.levels[self.level]] * (len(seeds) - n_replay) + [
                self.levels[self.rng.randrange(0, self.level)] for _ in range(n_replay)
            ]
            starts = [
                (cfg.tier, s, start_prefix(self._scripted[s], k))
                for s, k in zip(seeds, levels, strict=True)
            ]
            runs = run_from_starts(
                self.generate,
                starts,
                cfg.group_size,
                self.reward_cfg,
                PromptConfig(prompt_version=cfg.prompt_version),
            )
            t_roll = time.time() - t0
            samples, kept = build_samples(
                runs, self.tokenizer, cfg.group_size, cfg.turns_per_episode, self.rng
            )
            stats = {"loss": 0.0, "grad_norm": 0.0, "samples": 0}
            if samples:
                stats = self.update(samples)
                self.sync_adapter(step)
            cur = [
                r
                for r, k in zip(runs, np.repeat(levels, cfg.group_size), strict=True)
                if k == self.levels[self.level]
            ]
            cur_success = float(np.mean([r.result.success for r in cur])) if cur else 0.0
            history.append(cur_success)
            row = {
                "step": step,
                "level": self.level,
                "handover_s": self.levels[self.level],
                "success_at_level": cur_success,
                "success": float(np.mean([r.result.success for r in runs])),
                "reward": float(np.mean([r.reward.total for r in runs])),
                "landing": float(np.mean([r.reward.landing for r in runs])),
                "outcomes": _count(r.result.outcome.value for r in runs),
                "outcomes_at_level": _count(r.result.outcome.value for r in cur),
                "model_turns": float(np.mean([len(r.turns) for r in runs])),
                "groups_kept": kept,
                "distinct_first_replies": distinct_first_replies(runs),
                **stats,
                "rollout_s": round(t_roll, 1),
                "step_s": round(time.time() - t0, 1),
            }
            # move on after two steps in a row at or above the bar
            if (
                len(history) >= 2
                and min(history[-2:]) >= cfg.advance_at
                and self.level < len(self.levels) - 1
            ):
                self.level += 1
                history = []
                row["advanced_to"] = self.levels[self.level]
            if step % cfg.eval_every == 0:
                row.update(self.evaluate(step))
            self.log(row)
            if cfg.time_budget_s and time.time() - t_start > cfg.time_budget_s:
                print(f"time budget reached after step {step}", flush=True)
                break
        self.model.save_pretrained(self.out / "adapter_final")
        (self.out / "curriculum.json").write_text(
            json.dumps(
                {"final_level": self.level, "handover_s": self.levels[self.level], "steps": step},
                indent=2,
            )
        )
        print(f"done, adapter in {self.out / 'adapter_final'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name, value in asdict(CurriculumConfig()).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    ap.add_argument("--out", type=Path, required=True)
    args = vars(ap.parse_args())
    out = args.pop("out")
    CurriculumTrainer(CurriculumConfig(**args), out).train()


if __name__ == "__main__":
    main()
