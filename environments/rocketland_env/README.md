# rocketland-env

Land a 2D rocket with a language model as the flight computer. Every turn the model reads the telemetry as text, predicts where the rocket will be one second later and how sure it is, then sets throttle and the tilt it wants. A deterministic physics simulator grades the landing, so the reward can't be talked into anything.

It measures two things at once: control (can the model land?) and world modelling (does it understand the physics well enough to predict its own next state, and does it know when it's unsure?).

Source, simulator and baselines: https://github.com/Optimus2007/rocketland-env

## Quickstart

```bash
prime env install optimus2007/rocketland-env       # from the Environments Hub
# or: uv pip install -e environments/rocketland_env   (from a clone of the repo)
vf-eval rocketland-env -m <model> -b <base_url> -k <API_KEY_ENV> -n 20 -a '{"tier": "easy"}'
```

## Arguments

| arg | default | meaning |
|---|---|---|
| `tier` | `"easy"` | `easy`, `medium`, `hard`, or `short` (a quick low start used for training small models) |
| `num_train_episodes` | 1000 | training rows, from train seeds 0 to 9999 |
| `num_eval_episodes` | 200 | eval rows, from the fixed eval seeds 100000 to 100199 |
| `max_history_turns` | 6 | recent turns kept in full, older ones squashed to one line each |
| `action_mode` | `"tilt"` | `tilt`: the model asks for a target tilt and an autopilot moves the gimbal 20 times a second. `gimbal`: the model sets the gimbal directly, much harder |
| `mode` | `"eval"` | what `reward` is. `eval`: the benchmark score. `train`: the training reward (experimental) |
| `prompt_version` | `"v1"` | `v0` is the prompt used before v1.0, needed for adapters trained on it |

Each row is one seeded episode. The episode ends on touchdown, out of bounds, or the tier's turn limit (15 on short, then 30, 40 or 50).

## What the model sees

A system prompt with the physics, units, sign conventions, controls, success criteria and reply format. Then one observation per turn:

```
T+12s | alt 312.4 m | x -41.2 m | vz -38.1 m/s | vx 4.3 m/s
tilt 2.1° | spin 0.4°/s | fuel 61% | wind accel ~ +1.2 m/s² | time left 28 s
last prediction: alt err +6.2 m, vz err -1.1 m/s (you said 70% confident; it was within tolerance)
```

On hard the wind reading is noisy, and the rocket's mass and thrust are secretly off by up to 10%.

## What the model must reply

Anything, as long as it ends with one JSON object:

```json
{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "throttle": 0.8, "tilt_deg": -2.0}
```

`confidence` is the probability that both predictions land within 10 m and 2 m/s. Missing or broken JSON means the engine is off for that second. Out of range values are clamped.

## Which tier to report

**Use medium as the headline tier.** The no steering baseline, a script that comes down softly but never leans and ignores the pad, lands about 0% there, so a landing rate clearly above that needs real steering. On the 200 eval seeds per tier it lands:

| tier | no steering lands | scripted controller lands (tilt mode) |
|---|---|---|
| short | 81.0% | 100.0% |
| easy | 38.0% | 100.0% |
| medium | 0.5% | 98.5% |
| hard | 0.0% | 50.5% |

The default tier is `easy`, so pass `{"tier": "medium"}` for a number to report, and read any landing rate next to `no_steering_success`.

## Score and reward

**`mode="eval"` (the default): `reward` is the benchmark score**, the number to report. A landing scores 0.875 plus 0.125 × the share of the starting fuel that is left. Everything else scores 0, soft crashes included. Predictions never change it.

**`mode="train"`: `reward` is the training reward (experimental)**, for RL. Pass it when you train:

```python
env = vf.load_environment("rocketland-env", tier="easy", mode="train")
```

It also pays for soft crashes and for predictions, and those parts can be collected without landing (see the Hall of Hacks in the repo), so don't rank models by it. Its parts:

| component | weight | definition |
|---|---|---|
| landing | 0.70 | 1 on success. A crash gets 0.3 × exp(−impact speed / 10). Timeout or out of bounds gets 0. |
| fuel | 0.10 | fraction of starting fuel left, only on success |
| prediction | 0.15 | exp(−abs alt err / 20) × exp(−abs vz err / 4), summed over turns with the engine on, divided by all turns |
| calibration | 0.05 | 1 − (confidence − hit)², summed over turns with the engine on, divided by all turns |

Prediction and calibration only count on powered turns. Otherwise a model can switch the engine off and predict free fall, which is trivial physics, and collect most of those two terms without trying to land. Malformed turns score 0 on both. All four anti reward hacking checks are tests in the repo.

Logged in both modes: `benchmark_score`, `training_reward`, `landing`, `fuel`, `prediction`, `calibration`, `success`, `no_steering_success` (whether a pilot that never steers lands the same seed), `prediction_hit_rate`, `constant_speed_hit_rate` (what the "keeps its current speed" guess gets on the same turns), `format_error_rate`, `n_clamps`, `powered_turns`, `num_turns`.

## Hall of Hacks

Eight known cheats (never lighting the engine, hovering until time runs out, making the future easy to predict and so on) are scripted policies in the repo. All of them score 0 on the benchmark, and tests check that. The table is in [`results/hall_of_hacks.md`](https://github.com/Optimus2007/rocketland-env/blob/main/results/hall_of_hacks.md).

## Baselines

Scripted controller on 200 eval seeds per tier, gimbal mode: easy 100%, medium 97.5%, hard 45.5%. Tilt mode: 100%, 98.5%, 50.5%. Random: 0% on every tier. LLM numbers are in the repo README.
