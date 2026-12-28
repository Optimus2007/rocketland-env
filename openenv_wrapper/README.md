---
title: RocketLand
emoji: 🚀
colorFrom: gray
colorTo: blue
sdk: docker
pinned: false
app_port: 8000
base_path: /web
license: mit
short_description: An LLM is the flight computer of a landing rocket
tags:
  - openenv
  - reinforcement-learning
  - llm
---

# RocketLand for OpenEnv

A language model lands a 2D rocket. Every second it reads the telemetry as text, predicts where the rocket will be one second later and how sure it is, then sets throttle and the tilt it wants. A deterministic physics sim grades the flight, so there is no judge model to talk round.

Code, results and the 3D replay viewer: https://github.com/Optimus2007/rocketland-env

## Use it

```bash
pip install "openenv-core[core]" "git+https://github.com/Optimus2007/rocketland-env.git#subdirectory=openenv_wrapper"
```

```python
from rocketland_openenv import RocketAction, RocketLandEnv

env = RocketLandEnv(base_url="http://localhost:8000").sync()  # start the server first, see below
with env:
    result = env.reset(seed=100003, tier="easy")
    while not result.done:
        reply = my_model(result.observation.messages)  # a chat list: system + recent turns
        result = env.step(RocketAction(reply=reply))
    print(result.observation.outcome, result.observation.benchmark_score)
```

Start the server with `uvicorn server.app:app --port 8000` from this folder, or in Docker with `docker build -t rocketland -f server/Dockerfile . && docker run -p 8000:8000 rocketland`. `openenv push` will put it on a Hugging Face Space if your account can host Docker Spaces.

## reset

| arg | default | meaning |
|---|---|---|
| `seed` | 100000 | the flight. Eval seeds are 100000 to 100199, training seeds 0 to 9999 |
| `tier` | `"easy"` | `easy`, `medium`, `hard` or `short` |
| `action_mode` | `"tilt"` | `tilt`: the model asks for a tilt and an autopilot steers. `gimbal`: it moves the engine itself |
| `max_history_turns` | 6 | recent turns kept in full, older ones squashed to one line |
| `mode` | `"eval"` | what `reward` is. `eval`: the benchmark score. `train`: the training reward (experimental) |
| `prompt_version` | `"v1"` | `v0` is the prompt used before v1.0 |

## step

The action is the model's whole reply as text. It can think out loud first, as long as it ends with one JSON object:

```json
{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "throttle": 0.8, "tilt_deg": -2.0}
```

Broken or missing JSON means the engine is off for that second.

## What comes back

| field | what it is |
|---|---|
| `messages` | the chat to send to the model next |
| `text` | this second's telemetry as text |
| `telemetry` | the true state in SI units (x, z, vx, vz, theta, omega, fuel, t) |
| `last_turn` | whether the last reply parsed, what was applied, prediction errors |
| `outcome` | `success`, `crash`, `timeout` or `oob` once the flight is over |
| `benchmark_score` | the number to report, set when the flight ends: landing and fuel only, 0 to 1 |
| `prediction_diagnostic` | prediction hit rate and the constant speed guess's, never part of the score |
| `reward` | 0 until the end, then the benchmark score with `mode="eval"` or the training reward with `mode="train"` |
| `no_steering_landed` | whether a pilot that never steers lands the same seed |
| `reward_breakdown` | the training reward's parts: landing, fuel, prediction, calibration and the total |

The benchmark score is 0.875 plus 0.125 × the share of fuel left for a landing, and 0 for everything else. For RL, pass `mode="train"` to `reset`.

The training reward is 0.70 landing, 0.10 fuel left, 0.15 prediction accuracy and 0.05 calibration of the confidence. A crash gets a little partial credit for a slow impact. Running out of time gets nothing.

This wrapper uses the same simulator, parser and reward as the Verifiers package and every result in the repo, and a test checks that a flight through it matches the core episode exactly.
