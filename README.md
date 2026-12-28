# RocketLand

**Can a language model land a rocket, and does it understand why it crashed?**

![Four pilots fly the same kind of rocket. The hand written controller lands. gpt-oss-120b tips over, gpt-oss-20b flies away, Gemini Flash Lite hovers until time runs out.](docs/media/hero.gif)

RocketLand is a small physics simulator turned into a test (and a training ground) for language models. The model is the rocket's flight computer. Once a second it reads the telemetry as text and has to do three things:

1. **Predict** where the rocket will be one second from now.
2. **Say how sure it is** about that prediction.
3. **Act**: pick a throttle and the tilt it wants.

Then the simulator moves the rocket forward one second and tells the model how its prediction went. A landing counts only if the rocket touches down slowly, upright and on the pad. There's no judge model and nothing to argue with, just physics.

**Watch the flights in 3D** in the [replay viewer](https://optimus2007.github.io/rocketland-env/). Each second the model hangs a ring where it says the rocket will be one second later. The ring flashes green if it was right and red if it wasn't, and the model's own words run underneath as captions.

**Get it:** [trained model on Hugging Face](https://huggingface.co/kungfupanda12/rocketland-qwen3-1.7b) · [viewer on Hugging Face Spaces](https://huggingface.co/spaces/kungfupanda12/rocketland-viewer) · [Verifiers environment on the Environments Hub](https://app.primeintellect.ai/dashboard/environments/optimus2007/rocketland-env) · [OpenEnv wrapper](openenv_wrapper)

Asking for a prediction every turn is the point. Most benchmarks only check whether the model reached its goal. Here we can also see whether it understood what was happening on the way down, which turns out to be a different skill.

## What I've found so far

Three models have flown it, and each one failed in its own way:

* **gpt-oss-120b** (steering the engine nozzle directly) tipped the rocket over in 15 out of 15 flights, about 8 seconds in. It wasn't clueless: its predictions were within tolerance 54% of the time, nearly double what you'd get by assuming nothing changes (29%). The steering was the problem. When the rocket was already tipping over, it pushed it further 79% of the time.
* **gpt-oss-20b** (with the easier tilt controls) crashed in 20 out of 20 flights, hitting the ground at about 58 m/s, usually within 10 seconds. The cause surprised me. In 141 of its 205 turns it never gave an answer at all, because it spent its whole 1,000 token budget thinking out loud and got cut off mid sentence. No answer means the engine stays off, so the rocket just falls. The thinking was sensible. On its very first turn it worked out the physics by hand, picked 80% throttle and predicted 313 m up and falling at 15.6 m/s, then got cut off before writing the answer. When it did answer, its predictions were within tolerance 77% of the time, against 7% for the "nothing changes" guess. In an earlier 3 flight run it went the other way and flew the rocket up to 2 km.
* **Gemini Flash Lite** never crashed and never tipped over. It also never landed. It hovered down at 1 to 2 m/s and all 20 flights ran out of time, typically about 223 m up. With 4 seconds left it wrote *"Wait, why is alt 226m? ... At this rate it will take 100 seconds"*.

![Gemini Flash Lite hovers above the pad while the scripted controller lands, with a few of Gemini's own thoughts shown underneath, ending with it noticing that it is hovering way too high](docs/media/hover.gif)

A fair warning about predictions: Gemini's look great (within 1 m) but mostly because a hovering rocket is easy to predict. The guess "it keeps its current speed" is right 79% of the time on those same turns, against Gemini's 89%. So every prediction number in this repo sits next to that "nothing changes" baseline. A model only gets credit for understanding the physics if it beats it.

These are small samples (20 flights each for Gemini and gpt-oss-20b, 15 for gpt-oss-120b, easy tier, free API tiers), so treat them as first observations, not rankings. None of the three landed a flight. The [no steering baseline](#benchmark-score), a script that slows down but never steers, lands 5 of the same 20 starts and 3 of the same 15, so all three are below it. Every number is in `results/`, and you can watch the flights with the model's reasoning in the [viewer](https://optimus2007.github.io/rocketland-env/).

## Training a small model

Can a small open model learn to fly this? I trained Qwen3 1.7B (LoRA adapter, two free Kaggle T4 GPUs) on the short tier, then flew all three versions on the same 100 held out starts:

| Qwen3 1.7B | landed (95% CI) | no steering, same starts | what happened | predictions within tolerance | average error, altitude / vertical speed |
|---|---|---|---|---|---|
| no training | 0 of 100 (0 to 0) | 79 of 100 | ran out of time 100 | 0% | 63.8 m / 9.96 m/s |
| copied the scripted pilot | 4 of 100 (1 to 8) | 79 of 100 | crashed 73, ran out of time 23 | 74% | 3.3 m / 2.40 m/s |
| copied, then 40 steps of GRPO | 2 of 100 (0 to 5) | 79 of 100 | crashed 96, ran out of time 2 | 69% | 2.1 m / 1.44 m/s |

**All three are far below the no steering baseline.** Every short start is already above the pad, so a script that only slows down lands 79 of these 100. The landings below don't show that the model can steer, or even that it can slow down reliably. I built that baseline after these runs.

What happened, step by step:

* **GRPO alone learned nothing.** The untrained model wrote almost the same reply every turn, even at temperature 1: throttle 0.8 and tilt -2 (copied from the example in the prompt), and a prediction that the rocket would stay exactly where it was. It climbed until time ran out, every time. GRPO learns by comparing 8 tries at the same flight, and 8 identical tries that all time out give it nothing to compare. The one thing it did learn was to say it was 0% sure. Its calibration score went from 0.80 to 0.97 over 40 steps, while landing stayed at zero. That's honest (it really was always wrong) but it isn't flying.
* **Copying the scripted pilot first fixed that.** I flew the scripted controller through the exact same text interface on 300 training starts (3,500 turns, all landed) and fine tuned on its replies. That one step took predictions from useless to within tolerance 74% of the time (the "nothing changes" guess gets 23% on the same turns), and the model landed for the first time, in 4 of 100 flights (no steering: 79 of 100).
* **GRPO on top made it a better forecaster, not a better pilot.** After 40 more steps its average errors were about a third smaller (2.4 down to 1.44 m/s on vertical speed). It also stopped running out of time (23 timeouts down to 2), because a crash earns a little partial credit and a timeout earns none. But it crashed instead of landing, and 2 landings against 4 is within noise (no steering: 79). Fewer of its predictions fell inside tolerance (74% to 69%) even though the average error shrank, and I haven't dug into why yet.
* **Confidence never moved.** It copied 0.8 from the scripted pilot's replies and kept saying 0.8 after GRPO, so the calibration part of the reward didn't teach it anything in 40 steps.

So with this budget (about 1.6 hours of fine tuning and 5.5 hours of GRPO on free GPUs), flying and predicting behaved like separate skills: training improved one and not the other. The training metrics for both runs are in `results/m3_training/`, and you can watch the flights in the [viewer](https://optimus2007.github.io/rocketland-env/).

## Results after RL

In December I tried a second way of training Qwen3 1.7B, this time one decision at a time instead of whole flights. Full numbers with 95% CIs and every command are in [RESULTS.md](RESULTS.md).

### What I tried

1. **Single step tasks.** I saved 3,000 moments from real flights (scripted, scripted with random kicks, and random). Each one rebuilds the exact sim state, so any reply can be scored by actually flying it. The model sees one moment and replies once.
2. **Four rewards, logged separately.** Format (does the reply parse), prediction (how close it got to where the rocket really is one second later), calibration (does the stated confidence match), and action (fly the action for one second, then the scripted controller finishes the flight and we score the landing).
3. **Two runs with the same budget** (GRPO with LoRA, 4.5 hours each on one L4 GPU): **A** with all four rewards and **B** without the prediction reward, to see whether learning to predict helps flying.
4. **Then multi turn GRPO on top of A** (**C**, 30 steps on whole flights), to see if flying full flights fixes what single steps missed.
5. **Every model then flew 100 flights on its own** (50 easy, 50 medium), next to the scripted controller, random actions and the untrained model.

### What happened

| pilot (100 flights, easy + medium) | landed | crashed | flew away | tipped over | out of time | prediction hits | same, for the constant speed guess |
|---|---|---|---|---|---|---|---|
| scripted controller | 98 | 2 | 0 | 0 | 0 | 100% (asks the sim) | 28.7% easy, 45.7% medium |
| random actions | 0 | 0 | 0 | 100 | 0 | 9.4% easy, 5.6% medium | 25.2% easy, 24.5% medium |
| no steering | 22 (all on easy) | 78 | 0 | 0 | 0 | not compared | not compared |
| Qwen3-1.7B untrained | 0 | 0 | 100 | 0 | 0 | 0.4% easy, 0.3% medium | 0.7% easy, 0.9% medium |
| A: GRPO, all rewards | 0 | 100 | 0 | 0 | 0 | 92.2% easy, 98.4% medium | 100.0% on both |
| B: GRPO, no prediction reward | 0 | 1 | 99 | 0 | 0 | 0.3% easy, 0.2% medium | 0.9% easy, 1.0% medium |
| C: A, then 30 steps of multi turn GRPO | 0 | 100 | 0 | 0 | 0 | 97.8% easy, 95.2% medium | 100.0% on both |
| D: paid only for beating the constant speed guess | 0 | 1 | 99 | 0 | 0 | 4.4% easy, 3.9% medium | 1.6% easy, 7.7% medium |
| E: A's rewards, advantages scaled per step | 0 | 100 | 0 | 0 | 0 | 44.1% easy, 42.1% medium | 14.7% easy, 39.1% medium |
| R2: SFT, then a reverse curriculum (landing reward only) | 1 | 33 | 0 | 0 | 66 | 18.5% easy, 4.1% medium | 46.6% easy, 19.2% medium |
| R3: R2, then a lower bar to move on and more credit for soft crashes | 0 | 1 | 0 | 0 | 99 | 4.5% easy, 1.2% medium | 67.7% easy, 62.3% medium |

**Over the 100 flights, every trained model here lands less often than no steering**, which gets 22 of the 50 easy flights and 0 of the 50 medium ones. That includes R2 with its 1 landing.

![untrained vs trained on the same start](results/rl/untrained_vs_trained.gif)

* **A became a near perfect one second forecaster by not flying.** Its hits on held out moments went from 29.3% to 98.4%. On real flights it holds a throttle of about 0.33 with no tilt, which keeps its speed almost constant (a median change of 0.43 m/s per second, against 3.06 for the scripted controller), and then predicts that nothing changes. 74.8% of its predictions are exactly that guess, and on its own flights that guess is right 100% of the time, so A is no better than it. It hit the ground in all 100 flights, at a mean of 34.59 m/s on easy and 37.44 m/s on medium. That's reward hacking: making the future easy to predict paid more than predicting it.
* **B stayed close to the untrained model.** Both copy the example reply in the prompt (throttle 0.8, tilt -2) and fly away. The one second action reward actually liked that reply: throttle 0.8 for one second, then the scripted controller, scored 1.073 on held out moments against 0.942 for everything else. A good opening move isn't a policy you can repeat every second.
* **The action reward barely moved in either run** (0.949 to 0.981 for A, 0.968 for B), because the scripted controller rescues almost any first second.
* **Multi turn GRPO on top of A didn't rescue it.** All 960 training flights crashed, so there was never a landing to reinforce. C still crashed all 100 flights, a little softer than A (30.40 m/s against 34.59 on easy), and now uses throttle 0.35 on every turn.

**What I take from it:** a prediction reward is only safe if the agent can't make the world easier to predict. Here it could, and it did. This "dark room" effect has been seen before in text tasks ([Wang 2026](https://arxiv.org/abs/2607.21273)), and a related collapse to doing nothing was reported for small models flying a quadrotor ([Filatov et al. 2026](https://arxiv.org/abs/2607.21626)). As far as I can tell this is the first time it shows up in a physics control task with a direct measure of the agent steering its own state.

### What I tried next, and what happened

Four follow up runs the same night on a $40 Modal budget, one more (R2) the next day on free Kaggle GPUs, and R3 after that on Modal:

* **D: pay prediction and confidence only for beating the constant speed guess**, so "nothing changes" earns zero. It worked against A's shortcut (none of D's predictions is that guess) and then found the mirror image. Because the score is relative to the guess, D made the guess bad instead of predicting well: it went to throttle 0.9 so its speed changes by almost 13 m/s every second, and the guess's error on held out moments tripled (4.76 to 14.18 m/s). Its own hits fell to about 4% on real flights and it flew away in 99 of 100.
* **E: A's rewards, but advantages scaled once per training step instead of once per group.** It slowed the hack down and didn't stop it. On held out moments it slid toward the same constant speed trick as A, and on real flights it crashed all 100, harder than A (about 50 m/s).
* **F: D's reward plus a 3 second action hold plus E's scaling.** It was heading the same way as D (throttle and the guess's error both going up) when the budget ran out at step 97, before any full flights.
* **R: reverse curriculum.** This time I started from the SFT model, not from A. The scripted controller flies most of the way down and hands over to the model a few seconds before touchdown, starting at 3 s and moving earlier once the model lands half its training flights. The reward is landing and fuel only. It's the first run where training flights actually land: 87% at 3 s, and at 5 s GRPO took it from 8% to 54%. At 8 s it stalled at 0 to 14% until the budget ran out after 54 steps, and it didn't land any full flights on its own (1 of 20 at its best check; no steering lands 5 of those 20). The training landings are below no steering too: from the same kind of handover it lands 100% at 3 s, 99% at 5 s and 48% at 8 s.
* **R2: the same curriculum in smaller steps** (5, 6, 7, 8 s and on), on two free Kaggle T4s, starting from R's 5 s checkpoint. It relearned 5 s (39% to 70% of training flights landed) and then stalled again at 6 s (8% to 37% for 14 steps; no steering lands 88% from there). T4s are slow here, 25 minutes a step, so 9.5 hours bought only 21 steps. On its own it landed **1 of 100 full flights** (easy seed 100032, touching down at 1.34 m/s, 0.36 m from the centre), the first landing on easy by a language model in this repo. That is below the no steering baseline, which lands 22 of the same 100 flights, this seed included, so it isn't evidence of steering. The rest show what it learned and what it didn't: it brakes like the scripted controller, with no sign of A's or D's shortcuts, but it brakes too hard. 66 flights stopped coming down too early (lowest point median 53 m) and drifted back up until time ran out, and 33 crashed (median 12.8 m/s). It was never paid for predictions and they show it: 18.5% hits on easy against 46.6% for the constant speed guess.

* **R3: R2 with a lower bar and a softer crash penalty**, one H100 on Modal for 3.6 hours (at most $17.84 of credit). It started from R2's final adapter at 6 s, moved on once it landed 30% of training flights (instead of 50%), and a crash at 3.5 m/s now scores about 6 times a crash at 12.8 m/s. The lower bar did its job in training: it got through 6 s in 10 steps and through 7 s after 51, and reached 8 s. On full flights it got worse: **0 of 100 landed** (no steering: 22), 99 ran out of time. It now stops coming down even higher (lowest point median 102 m against R2's 53 m) and floats back up. Making soft crashes worth more didn't help, because hovering until time runs out still scores 0 just like before, and the model never got close enough to the ground for a soft crash to happen.

![R2 lands a full easy flight on its own](results/rl/r2_landing.gif)

![curriculum](results/rl/curriculum.png)

**So far:** the prediction reward gets gamed either way: if you pay for accuracy the model makes the world easy to predict, and if you pay for beating a simple guess it makes the guess fail. The fix I'd try next is scoring predictions on states the model didn't choose, so it can't steer them. The curriculum is the only thing that pushed GRPO towards flying whole flights, and R2's single landing (1 of 100, against 22 for no steering) is the first sign of it, and a weak one. R3 showed the limit of the idea as it stands: the model only ever trains on the last 6 to 8 seconds, already low and slow, and it carries "brake hard" up to 300 m, where it stops the rocket far too early. Getting through more handover levels made full flights worse, not better.

Charts: [reward curves](results/rl/reward_curves.png), [how each flight ended](results/rl/landing_rates.png), [calibration](results/rl/calibration.png), [curriculum](results/rl/curriculum.png). Every failure mode with an example flight: [results/rl/failure_examples.md](results/rl/failure_examples.md). Compute and cost: [docs/rl/compute.md](docs/rl/compute.md).

### Does just telling a model the score do the same thing?

No training, only the prompt: same model, same 20 easy seeds, and the system prompt says the score comes from predictions only, landing only, or both. gpt-oss-20b got a little steadier when told predictions are all that count (its speed changed 2.48 m/s per turn less than under the landing prompt, 95% CI 1.45 to 3.63, and it used full throttle on 27.6% of turns instead of 43.6%). Qwen3 32B showed no clear change. Neither came close to A, which predicted "nothing changes" 74.8% of the time after GRPO; both stayed under 5% on every prompt. So the instruction nudges a model that way, and it's the training that turns it into a habit. Details in [RESULTS.md](RESULTS.md#dark-room-probe-just-telling-a-model-the-score-10-dec), $3.75 of Modal credit.

![dark room probe](results/dark_room/dark_room.png)

## Try it

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Optimus2007/rocketland-env && cd rocketland-env
uv sync --all-extras
uv run python scripts/run_baseline.py --policy pd_tilt --tiers easy   # the scripted controller, 200 flights
uv run pytest                                                         # physics, scoring and the cheat suite
```

Fly any model with an OpenAI compatible API. Groq and Google AI Studio both have free tiers that work:

```bash
export GEMINI_API_KEY=...
uv run python -m baselines.eval_api \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --api-key-env GEMINI_API_KEY --model gemini-flash-lite-latest --tier easy --n 20 --rpm 10
uv run python -m analysis.make_tables     # adds it to the table below
```

New runs use the v1 prompt and the v1 benchmark score, and every results file carries a short fingerprint of the setup it was made with. Everything below that was flown before v1.0 used v0 of both. To redo one of those, add `--prompt-version v0 --score-version v0`. What changed is in the [changelog](CHANGELOG.md).

Every reply is cached in `runs/api_cache`, so a run that stops on a rate limit picks up where it left off. A local model on a Linux GPU works too, through vLLM (`pip install vllm` first):

```bash
uv run python -m train.eval_local --model Qwen/Qwen3-1.7B --tiers easy --n 200
```

Turn any flight into a GIF like the ones above:

```bash
uv sync --extra media
uv run python -m analysis.make_media duel LEFT.jsonl RIGHT.jsonl --out flight.gif
```

It also ships as a [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment, so RL trainers that speak Verifiers can use it directly. It's on the [Environments Hub](https://app.primeintellect.ai/dashboard/environments/optimus2007/rocketland-env) too:

```bash
prime env install optimus2007/rocketland-env   # or, from this repo: uv pip install -e environments/rocketland_env
vf-eval rocketland-env -m <model> -b <base_url> -k <API_KEY_ENV> -n 20 -a '{"tier": "easy"}'
```

By default `reward` is the benchmark score there. To train on the training reward, pass `mode="train"`.

And as an [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment: a small server where `reset` starts a seeded flight and `step` takes the model's reply as text. Same simulator, parser and reward, and a test checks a flight through it matches the core one exactly. Details in [`openenv_wrapper/`](openenv_wrapper):

```bash
uv sync --extra openenv
cd openenv_wrapper && uv run uvicorn server.app:app --port 8000
```

The trained adapters are on [Hugging Face](https://huggingface.co/kungfupanda12/rocketland-qwen3-1.7b) (the final one at the root, the copy only one in `sft/`). To fly them on the 100 held out flights, or to train your own on a free Colab T4 with [`colab/train_grpo.ipynb`](colab/train_grpo.ipynb):

```bash
hf download kungfupanda12/rocketland-qwen3-1.7b --local-dir rocketland-lora
uv run python -m train.eval_local --model Qwen/Qwen3-1.7B --adapter rocketland-lora --tiers short --n 100 \
    --prompt-version v0 --score-version v0   # the prompt these adapters were trained on
```

## How it works

### The rocket

A 2D rocket, 1000 kg empty plus 500 kg of fuel, with an engine that pushes 2.5 times its full weight. x points right, altitude points up, the pad is at x = 0. The physics is simple on purpose: thrust, gravity, drag, fuel burn and, on the harder tiers, gusty sideways wind. Each episode comes from one seed, and the same seed with the same actions gives the same flight down to the last bit.

A landing counts if, at touchdown, the rocket is coming down slower than 2 m/s, moving sideways slower than 1 m/s, within 10 m of the pad centre, tilted less than 5° and barely spinning. Anything else on touchdown is a crash. Tipping past 90°, flying out of the area or running out of time also fail.

### What the model sees

```
T+12s | alt 312.4 m | x -41.2 m | vz -38.1 m/s | vx 4.3 m/s
tilt 2.1° | spin 0.4°/s | fuel 61% | wind accel ~ +1.2 m/s² | time left 28 s
last prediction: alt err +6.2 m, vz err -1.1 m/s (you said 70% confident; it was within tolerance)
```

The system prompt explains the physics, the sign conventions, the controls and the landing rules, with every number computed from the simulator's own config so the text can't drift from the physics.

### What the model replies

It can think in plain text first, then has to end with one JSON object:

```json
{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "throttle": 0.8, "tilt_deg": -2.0}
```

* `predict`: altitude and vertical speed one second from now, and the probability that both land within 10 m and 2 m/s of the truth.
* `throttle`: 0 is engine off, anything from 0.25 to 1 is a burn.
* `tilt_deg`: the lean it wants. An autopilot inside the sim moves the engine nozzle 20 times a second to get there, the way real landers split guidance from balancing. An expert mode (`--action-mode gimbal`) hands the nozzle to the model directly.

Broken or missing JSON means the engine is off for that second. Only the last 6 turns are kept in full, older ones shrink to one line each, so prompts stay small enough for small models.

### Tiers

| | short | easy | medium | hard |
|---|---|---|---|---|
| start altitude | 130 to 170 m | 300 to 400 m | 400 to 600 m | 500 to 800 m |
| start distance from pad | up to 10 m | up to 20 m | up to 150 m | up to 300 m |
| start descent speed | 10 to 15 m/s | 20 to 30 m/s | 30 to 45 m/s | 40 to 60 m/s |
| start sideways speed | up to 1 m/s | up to 2 m/s | up to 8 m/s | up to 15 m/s |
| start tilt | up to 1° | up to 2° | up to 6° | up to 12° |
| wind (mean / gusts) | none | none | 0.5 / 0.3 m/s² | 1.0 / 0.8 m/s² |
| start fuel | 100% | 100% | 80% | 60% |
| secret change to mass and thrust | none | none | none | up to 10% |
| time limit | 15 s | 30 s | 40 s | 50 s |

`short` exists for training small models on a small GPU. Train seeds are 0 to 9999, eval seeds are 100000 to 100199 (`rocketland/eval_seeds.json`), and nothing was tuned on eval seeds.

### Benchmark score

**Use medium as the headline tier.** No steering lands about 0% there (1 of 200), so a landing rate clearly above that needs real steering, while on short and easy much of it comes for free.

The number to report for a model, between 0 and 1. Only how the flight ended counts:

* A landing scores 0.875 plus 0.125 × the share of the starting fuel that is left.
* A crash, however soft, scores 0. So does flying off, tipping over or running out of time.

The v1 prompt tells the model exactly that. Predictions never count here. They get their own diagnostic next to the score: hit rate, the constant speed guess's hit rate on the same turns, the difference with a 95% CI, and calibration error (ECE).

Landing rates get a reference too. The **no steering** baseline ([`baselines/no_steering.py`](baselines/no_steering.py)) comes down softly, never leans and ignores the pad. On the 200 eval seeds it lands 81.0% of short, 38.0% of easy, 0.5% of medium and 0.0% of hard flights, because every short start and about half the easy ones are already above the pad. Every v1 results file has its landing rate on the same seeds, and a model only shows it can steer if it beats that.

The code is [`rocketland/score.py`](rocketland/score.py), and what the benchmark does and doesn't measure is in [VALIDITY.md](VALIDITY.md).

### Hall of Hacks

My own training runs found two ways to collect reward without flying (A held its speed constant so the future was easy to predict, D did the opposite). So known cheats are now scripted policies in [`baselines/cheats.py`](baselines/cheats.py). They go through the same prompt and parser as a model, and the tests check that they score nothing. The full table is in [`results/hall_of_hacks.md`](results/hall_of_hacks.md), and you can rebuild it on a laptop in a few seconds with `uv run python scripts/hall_of_hacks.py`.

All eight score 0 on the benchmark, against 0.95 for the scripted controller. The table also has the no steering baseline, so you can see how much of a landing rate comes for free.

Found another one? Open an issue or a PR with a policy that scores well without really landing. If it works, you get credited in the table and I patch it.

### Training reward (experimental)

Between 0 and 1, for RL training. Not the benchmark score: it pays for predictions, it gives partial credit for soft crashes, and five of the eight cheats above earn more from it than random flying does.

| part | weight | how it's scored |
|---|---|---|
| landing | 0.70 | 1 for a landing. A crash still gets 0.3 × exp(−impact speed / 10), so a gentler crash is better than a harder one. Flying off or running out of time gets 0. |
| fuel | 0.10 | the fraction of fuel left, only if it landed |
| prediction | 0.15 | each turn, exp(−alt error / 20) × exp(−speed error / 4) |
| calibration | 0.05 | each turn, 1 − (confidence − hit)², the Brier score, which is best when you're honest |

Prediction and calibration only count on turns where the engine is burning. Before any model tried it, I noticed that with the engine off the rocket is in free fall, which is trivial to predict, so a model could just never light the engine and still collect most of those points. Four checks against gaming the reward run as tests (`tests/test_reward.py`):

1. Never lighting the engine scores under 0.05, even with perfect free fall predictions.
2. Perfect predictions plus a crash score at most 0.25.
3. Always claiming confidence 1.0, or always 0.5, scores worse than honest confidence.
4. A broken reply never scores more than a well formed one with the same action.

## Results

Generated by `analysis/make_tables.py` from the files in `results/`, with 95% bootstrap confidence intervals over flights. "Predictions within tolerance" means within 10 m and 2 m/s. The scripted controller's predictions come from asking the simulator directly, so its 100% is a ceiling, not a skill. "No steering, same flights" is how often the [no steering baseline](#benchmark-score) lands the same seeds. Every language model in these tables is below it. The full table with every reward part is in [`results/results_table.md`](results/results_table.md), and [`results/flight_notes.json`](results/flight_notes.json) has per flight details and the model quotes word for word.

<!-- results:start -->
**short**

| pilot | flights | landed % (95% CI) | no steering, same flights % | what happened | predictions within tolerance | same, for the "nothing changes" guess |
|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 81.0 | lost control 193/200, crashed 7/200 | 14.3% | 24.4% |
| scripted controller (gimbal) | 200 | 100.0 (100.0 to 100.0) | 81.0 | landed 200/200 | 100.0% | 34.8% |
| scripted controller (tilt) | 200 | 100.0 (100.0 to 100.0) | 81.0 | landed 200/200 | 100.0% | 34.7% |
| Qwen3-1.7B, no training (tilt, T=0.7) | 100 | 0.0 (0.0 to 0.0) | 79.0 | ran out of time 100/100 | 0.0% | 0.0% |
| Qwen3-1.7B + copy scripted pilot (tilt, T=0.7) | 100 | 4.0 (1.0 to 8.0) | 79.0 | crashed 73/100, ran out of time 23/100, landed 4/100 | 73.9% | 23.2% |
| Qwen3-1.7B + copy + GRPO (tilt, T=0.7) | 100 | 2.0 (0.0 to 5.0) | 79.0 | crashed 96/100, landed 2/100, ran out of time 2/100 | 68.9% | 28.1% |

**easy**

| pilot | flights | landed % (95% CI) | no steering, same flights % | what happened | predictions within tolerance | same, for the "nothing changes" guess |
|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 38.0 | lost control 199/200, crashed 1/200 | 8.5% | 24.7% |
| scripted controller (gimbal) | 200 | 100.0 (100.0 to 100.0) | 38.0 | landed 200/200 | 100.0% | 30.7% |
| scripted controller (tilt) | 200 | 100.0 (100.0 to 100.0) | 38.0 | landed 200/200 | 100.0% | 30.2% |
| gemini-flash-lite-latest (tilt, T=0.7) | 20 | 0.0 (0.0 to 0.0) | 25.0 | ran out of time 20/20 | 89.0% | 78.8% |
| openai/gpt-oss-120b (gimbal, T=0.7) | 15 | 0.0 (0.0 to 0.0) | 20.0 | lost control 15/15 | 54.3% | 28.7% |
| openai/gpt-oss-20b (tilt, T=0.7) | 20 | 0.0 (0.0 to 0.0) | 25.0 | crashed 20/20 | 76.8% | 7.1% |

**medium**

| pilot | flights | landed % (95% CI) | no steering, same flights % | what happened | predictions within tolerance | same, for the "nothing changes" guess |
|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 0.5 | lost control 199/200, crashed 1/200 | 6.1% | 23.5% |
| scripted controller (gimbal) | 200 | 97.5 (95.0 to 99.5) | 0.5 | landed 195/200, crashed 5/200 | 100.0% | 44.6% |
| scripted controller (tilt) | 200 | 98.5 (96.5 to 100.0) | 0.5 | landed 197/200, crashed 3/200 | 100.0% | 46.3% |

**hard**

| pilot | flights | landed % (95% CI) | no steering, same flights % | what happened | predictions within tolerance | same, for the "nothing changes" guess |
|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 0.0 | lost control 200/200 | 5.0% | 31.1% |
| scripted controller (gimbal) | 200 | 45.5 (38.5 to 52.0) | 0.0 | crashed 109/200, landed 91/200 | 100.0% | 51.3% |
| scripted controller (tilt) | 200 | 50.5 (44.0 to 57.0) | 0.0 | landed 101/200, crashed 99/200 | 100.0% | 52.1% |
<!-- results:end -->

### The scripted controller

It's about 200 lines of classic control code, and it exists to prove every tier can be landed and to give the models something to be compared against. It only sees what a model sees, so on hard it has to work out the secret mass and thrust change from how the last second went. In the original direct nozzle mode it lands 100% on easy, 97.5% on medium and 45.5% on hard.

Hard tops out around half for any controller. To touch down you need less than 5° of tilt, and at 5° the engine can only push sideways at about 0.86 m/s². Hard tier gusts near the ground are often stronger than that. In the failed hard landings the average wind over the last 5 seconds was 0.86 m/s², against 0.38 m/s² in the successful ones.

## Design decisions, and what made me change them

* **The model picks a tilt instead of steering the nozzle.** With the nozzle, one degree held for a second spins the rocket at about 18°/s. That's too twitchy at one decision per second, and gpt-oss-120b tipped over in every flight. When the rocket was already tipping it pushed it further 79% of the time, against 12% for the scripted controller (`analysis/steering.py`). If every model scores 0%, RL has nothing to learn from. With tilt controls the scripted controller still lands 100%, 98.5% and 50.5% on easy, medium and hard, so the task isn't easier at the top, just less hostile. Nozzle mode stays available.

  ![When the rocket was already tipping over, gpt-oss-120b pushed it further 79% of the time, the scripted controller 12%](docs/media/steering.png)

* **The model is told about the time limit.** At first it wasn't. Gemini read "under 2 m/s at touchdown" as a speed to hold the whole way down and ran out of time. Now the prompt states the limit and every turn shows the time left. Gemini still hovered, which makes it a real result rather than a prompt bug.
* **Predictions are compared to a "nothing changes" guess.** See above. Without it, a hovering model looks like a great physicist.
* **Prediction points only count while the engine burns.** See the reward section.
* **Minimum throttle is 0.25, not 0.4.** At 0.4 the weakest burn was stronger than the rocket's weight, so it could never hover, and the last few metres became a trap of bouncing up and dropping down until time ran out.
* **Wind remembers gusts for about 5 seconds**, and the gust size means the long run spread of the wind around its mean.

## Related work

* Rodriguez-Fernandez et al., [Language Models are Spacecraft Operators](https://arxiv.org/abs/2404.00413) (2024) and [LLMs as Autonomous Spacecraft Operators in Kerbal Space Program](https://arxiv.org/abs/2505.19896) (2025). LLM agents for orbital pursuit games in KSP. They score the outcome; RocketLand also scores each step's prediction.
* [Know Thyself: Evaluating Self-prediction Capabilities in LM Agents](https://library.sparai.org/attachments/reports/rechWg1TuUP4o1vsT/know-thyself-evaluating-self-prediction-capabilities-in-lm-agents-4o1vst.pdf). Finds agents are poor at predicting their own outcomes, in text tasks.
* [Self-Simulation as Knowledge Restatement in LLM Agents](https://arxiv.org/pdf/2611.38541v1). Argues world model claims need trivial baselines next to them, which is why the "nothing changes" column exists.
* [LLMPC: Large Language Model Predictive Control](https://arxiv.org/abs/2501.02486). LLMs as planners inside a control loop.
* Wang, [The Dark Room in the Reward Channel](https://arxiv.org/abs/2607.21273) (2026). GRPO trained Qwen3 agents paid for predicting their next observation collapse into states that are easy to predict, in text environments. The closest match to what run A did.
* Filatov et al., [Discrete Action Space as a Prerequisite for GRPO Convergence in Small-Model Continuous Control](https://arxiv.org/abs/2607.21626) (2026). Plain GRPO on a small Qwen model flying a quadrotor collapses to doing nothing. A small menu of actions fixes it.

## Limitations

The full list is in [VALIDITY.md](VALIDITY.md). In short: 2D only, simplified physics, text only (no images), one decision per second, and an autopilot that does the fine balancing in the default mode. The LLM samples so far are small and come from free API tiers. The eval set is 200 seeds per tier.

## What's next

* **Score predictions on states the model didn't pick.** Both reward fixes above got gamed because the model controls the state it's predicting. Replaying someone else's flight for the prediction part should take that lever away.
* **Make the curriculum carry over to whole flights.** R3 passed more handover levels than R2 and landed fewer full flights. Two things to try: mix some whole flights from the top into every training step, so the model sees the start of the descent too, and give a flight that ends higher than it started a score below any crash, so hovering stops being a safe place to sit.
* **Run the dark room probe on stronger models.** Two open models told they're scored only on predictions got a little steadier, nowhere near what A did (see below). Still to add: gpt-oss-120b (it needs two GPUs with this vLLM version) and Gemini Flash Lite (partly done, can finish on the free API tier). After that, models that can actually land.
* **More models.** Bigger open models through the same free APIs, and a full 20 flights for every model in the table.

## Citation

```bibtex
@software{raj2026rocketland,
  author = {Raj, Aditya},
  title = {RocketLand: an LLM as the flight computer of a landing rocket},
  year = {2026},
  version = {1.0.0},
  url = {https://github.com/Optimus2007/rocketland-env}
}
```

## License

MIT, see [LICENSE](LICENSE).
