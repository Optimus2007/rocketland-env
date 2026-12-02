# RocketLand-Env

An RL environment where a language model is the flight computer for a rocket landing. Every second it reads the telemetry as text, guesses where the rocket will be one second later and how sure it is, then picks a throttle and the tilt it wants. A deterministic physics sim grades the landing, so there's no judge model to fool.

This is a work in progress. Done so far: the simulator, scripted baselines, the text interface, the reward, and a Verifiers environment package. Training a small Qwen with GRPO and the 3D replay viewer come next.

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras    # numpy, rerun for the debug view, verifiers and openai for LLM evals
uv run pytest           # all tests, including the slow PD acceptance checks
uv run pytest -m "not slow"
uv run ruff check .
```

If the repo lives on an exFAT drive (common for external SSDs on macOS), keep the virtualenv on your internal disk. macOS writes `._` files on exFAT and they break uv's install check:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/rocketland-env"
```

## Run the baselines

```bash
uv run python scripts/run_baseline.py --policy pd       # scripted controller
uv run python scripts/run_baseline.py --policy random
```

This runs the 200 fixed eval seeds per tier, writes one replay file per episode to `runs/<run_name>/episodes/`, and writes a summary with bootstrap confidence intervals to `results/<run_name>.json`.

To watch a replay in Rerun:

```bash
uv run python -m rocketland.rerun_viz runs/m1_pd_eval/episodes/hard_100002.jsonl
```

## Evaluate a model

Any OpenAI compatible endpoint works (OpenAI, OpenRouter, Groq, Gemini, a local vLLM server).

```bash
export OPENROUTER_API_KEY=...
uv run python -m baselines.eval_api --base-url https://openrouter.ai/api/v1 \
    --api-key-env OPENROUTER_API_KEY --model <model> --tier easy --n 20 --rpm 20
uv run python -m analysis.make_tables      # rebuilds the results table below
```

Every response is cached in `runs/api_cache`, so rerunning an eval is free. Or use the Verifiers CLI with the package in `environments/rocketland_env`:

```bash
uv pip install -e environments/rocketland_env
vf-eval rocketland-env -m <model> -b <base_url> -k <API_KEY_ENV> -n 20 -a '{"tier": "easy"}'
```

## The simulator

A 2D rigid body rocket. x points right, z points up, the pad is at x = 0. The state is position, velocity, tilt (positive means leaning right), spin rate and fuel. The policy sets throttle (0 means engine off) and gimbal angle, and that action is held for one second (20 physics steps of 0.05 s). A positive gimbal angle pushes the thrust further right and rotates the rocket toward leaning left.

The physics is simple on purpose: thrust, gravity, linear drag, angular damping, fuel burn from the rocket equation, and on the medium and hard tiers a gusty sideways wind. Everything random comes from one seed per episode, so the same seed and the same actions give a bit for bit identical flight.

A landing counts as a success if, at the moment of contact, the descent speed is under 2 m/s, the sideways speed is under 1 m/s, the rocket is within 10 m of the pad centre, tilted less than 5° and spinning slower than 10°/s.

### Tiers

| | easy | medium | hard |
|---|---|---|---|
| start altitude | 300 to 400 m | 400 to 600 m | 500 to 800 m |
| start x | ±20 m | ±150 m | ±300 m |
| start descent speed | 20 to 30 m/s | 30 to 45 m/s | 40 to 60 m/s |
| start sideways speed | ±2 m/s | ±8 m/s | ±15 m/s |
| start tilt | ±2° | ±6° | ±12° |
| wind mean / gustiness | none | ±0.5 / 0.3 m/s² | ±1.0 / 0.8 m/s² |
| start fuel | 100% | 80% | 60% |
| hidden mass and thrust change | none | none | ±10% |
| max turns | 30 | 40 | 50 |

Train seeds are 0 to 9999. Eval seeds are 100000 to 100199, listed in `rocketland/eval_seeds.json`. I tuned the scripted controller on train seeds only and ran the eval seeds once at the end.

## The task for the model

Each turn the model gets a short text observation:

```
T+12s | alt 312.4 m | x -41.2 m | vz -38.1 m/s | vx 4.3 m/s
tilt 2.1° | spin 0.4°/s | fuel 61% | wind accel ~ +1.2 m/s² | time left 28 s
last prediction: alt err +6.2 m, vz err -1.1 m/s (you said 70% confident; it was within tolerance)
```

It can think for a bit, then has to end its reply with one JSON object:

```json
{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "throttle": 0.8, "tilt_deg": -2.0}
```

`tilt_deg` is the tilt the model wants. An autopilot inside the sim moves the engine gimbal 20 times a second to get there, the same split between guidance and attitude control that real landers use. There's also an expert mode (`--action-mode gimbal`) where the model sets the gimbal angle directly and holds it for the whole second.

`predict` is where it thinks the rocket will be one second from now, and `confidence` is the chance that both numbers come out within 10 m and 2 m/s. Broken or missing JSON means the engine is off for that second. Only the last 6 turns are kept in full, older ones are squashed to one line each, so the prompt stays short enough for small models.

## Reward

The episode reward is between 0 and 1:

| part | weight | how it's scored |
|---|---|---|
| landing | 0.70 | 1 for a successful landing. A crash gets 0.3 × exp(−impact speed / 10), so a gentle miss still earns something. Timeout or flying off gets 0. |
| fuel | 0.10 | fraction of the starting fuel left, only if it landed |
| prediction | 0.15 | per turn exp(−abs alt err / 20) × exp(−abs vz err / 4) |
| calibration | 0.05 | per turn 1 − (confidence − hit)², a Brier score, so honest confidence wins |

Prediction and calibration only earn credit on turns where the engine is burning, divided by all turns. I added this after spotting a hack: with the engine off the rocket is in free fall, which is trivial to predict, so a model could just never light the engine and still pick up most of those 0.20 points. Malformed replies score 0 on both, so bad formatting never pays.

The four anti reward hacking checks are tests in `tests/test_reward.py`:

1. Always engine off scores under 0.05, even with perfect free fall predictions.
2. Perfect oracle predictions with a crash score at most 0.25.
3. Always saying confidence 1.0, or always 0.5, scores worse on calibration than honest confidence.
4. A malformed reply never earns more than a well formed one with the same action.

## Results

Generated by `analysis/make_tables.py` from the files in `results/`. 95% bootstrap confidence intervals over episodes. Per flight details (how high flights ended, confidence each turn, and the model quotes word for word) are in `results/flight_notes.json`. Runs marked partial stopped early on a free tier quota.

<!-- results:start -->
**easy**

| policy | episodes | success % (95% CI) | reward (95% CI) | landing | fuel | prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | ECE | format errors % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 0.068 (0.066 to 0.069) | 0.000 | 0.000 | 0.201 | 0.750 | 18.8 | 4.50 | 0.415 | 0.0 |
| scripted controller (gimbal) | 200 | 100.0 (100.0 to 100.0) | 0.938 (0.938 to 0.939) | 1.000 | 0.798 | 0.795 | 0.787 | 0.0 | 0.00 | 0.100 | 0.0 |
| gemini-flash-lite-latest (tilt, T=0.7) | 14 | 0.0 (0.0 to 0.0) | 0.162 (0.154 to 0.169) | 0.000 | 0.000 | 0.785 | 0.885 | 0.9 | 1.10 | 0.070 | 0.0 |
| openai/gpt-oss-120b (gimbal, T=0.7) | 15 | 0.0 (0.0 to 0.0) | 0.117 (0.108 to 0.126) | 0.000 | 0.000 | 0.529 | 0.753 | 3.3 | 3.05 | 0.133 | 0.5 |
| scripted controller (tilt) | 200 | 100.0 (100.0 to 100.0) | 0.938 (0.937 to 0.939) | 1.000 | 0.798 | 0.794 | 0.786 | 0.0 | 0.00 | 0.100 | 0.0 |

**medium**

| policy | episodes | success % (95% CI) | reward (95% CI) | landing | fuel | prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | ECE | format errors % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 0.059 (0.058 to 0.061) | 0.000 | 0.000 | 0.144 | 0.750 | 27.8 | 4.81 | 0.439 | 0.0 |
| scripted controller (gimbal) | 200 | 97.5 (95.0 to 99.5) | 0.933 (0.919 to 0.945) | 0.981 | 0.653 | 0.907 | 0.898 | 0.0 | 0.00 | 0.100 | 0.0 |
| scripted controller (tilt) | 200 | 98.5 (96.5 to 100.0) | 0.941 (0.930 to 0.949) | 0.989 | 0.659 | 0.915 | 0.905 | 0.0 | 0.00 | 0.100 | 0.0 |

**hard**

| policy | episodes | success % (95% CI) | reward (95% CI) | landing | fuel | prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | ECE | format errors % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 0.054 (0.053 to 0.056) | 0.000 | 0.000 | 0.111 | 0.750 | 36.8 | 5.14 | 0.450 | 0.0 |
| scripted controller (gimbal) | 200 | 45.5 (38.5 to 52.0) | 0.608 (0.568 to 0.646) | 0.580 | 0.215 | 0.905 | 0.895 | 0.0 | 0.00 | 0.100 | 0.0 |
| scripted controller (tilt) | 200 | 50.5 (44.0 to 57.0) | 0.639 (0.599 to 0.678) | 0.619 | 0.244 | 0.907 | 0.898 | 0.0 | 0.00 | 0.100 | 0.0 |
<!-- results:end -->

## Milestone 1 results

From `results/m1_pd_eval.json` and `results/m1_random_eval.json`, 200 eval episodes per tier, 95% bootstrap confidence intervals.

| tier | scripted controller | random |
|---|---|---|
| easy | 100% (100 to 100) | 0% |
| medium | 97.5% (95.0 to 99.5) | 0% |
| hard | 45.5% (38.5 to 52.0) | 0% |

The scripted controller isn't the point of the project. It exists to show that every tier can be landed, and it's the ceiling the LLMs get compared against. It only sees what an LLM would see (the state, the wind reading and the nominal vehicle numbers), so on hard it doesn't know the hidden mass and thrust change. It has to work it out from how the last second went.

How it works, briefly:

* Vertical: a target descent speed that shrinks with altitude, and the throttle that reaches it by the end of each second.
* Sideways: position error gives a target sideways speed, that gives a target sideways acceleration, and that gives a target tilt. The observed wind is cancelled out.
* Attitude: the gimbal is held for a whole second, which makes the rotation very twitchy (one degree of gimbal at full throttle spins the rocket at about 18°/s after a second). A plain PD loop on tilt overshoots badly, so it uses the exact one second model of tilt and spin and picks the gimbal that puts the tilt on target with zero spin two seconds later.

Hard tops out somewhere around 55% for any controller. To touch down you need less than 5° of tilt, and at 5° the engine can push sideways at about g·tan(5°) ≈ 0.86 m/s². Hard tier gusts are often stronger than that near the ground, so the rocket drifts no matter what. In the failed hard landings the average wind over the last 5 seconds was 0.86 m/s², against 0.38 m/s² in the successful ones.

## Changes from the original spec

* **The model picks a target tilt, not a gimbal angle.** The first real model I tried, gpt-oss-120b, set the gimbal directly and tipped the rocket over in 15 out of 15 easy episodes, about 8 seconds in on average. Its altitude predictions were only about 3 m off, so it understood the vertical physics fine. The steering was the problem: when the rocket was already tipping over, it pushed it further 79% of the time (the scripted controller does that 12% of the time, see `analysis/steering.py`). One degree of gimbal held for a second spins the rocket at about 18°/s, which is too twitchy to fly at one decision per second. If every model scores 0%, there's nothing for RL to learn from. With a target tilt the scripted controller still lands 100% / 98.5% / 50.5% on the eval seeds, so the task is no easier at the top end, the controls are just humane. The gimbal mode stays as an expert setting.

* **The model is told about the time limit.** The spec's prompt never mentioned it. Gemini Flash Lite flew a clean, centred, upright descent at 1.5 m/s (it took the 2 m/s touchdown rule as a speed to hold all the way down) and ran out of time 237 m up. The system prompt now states the limit and every observation shows the time left.
* **Prediction and calibration only count on powered turns.** See the reward section, it closes a free fall prediction hack.

* **Minimum throttle is 0.25, not 0.4.** At 0.4 the engine's lowest setting pushes harder than the rocket weighs, even with a full tank, so it can never hover. With the action held for a whole second, the last few metres became a trap: min throttle carries you back up, engine off drops you 9.8 m/s in one second, and nothing in between works. The scripted controller spent whole episodes bouncing at 2 to 10 m until it timed out. At 0.25 the rocket can hover at every mass from full to empty, which is also what the spec's own hover test assumes.
* **Wind time constant.** The spec didn't give one. I used 5 s, and read the wind "sigma" as the long run spread of the wind around its mean, so 0.3 m/s² means what it says.

## License

MIT, see [LICENSE](LICENSE).
