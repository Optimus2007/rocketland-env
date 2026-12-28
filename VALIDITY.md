# What RocketLand measures, and what it doesn't

This follows the ideas in the Agentic Benchmark Checklist ([Zhu et al. 2025](https://arxiv.org/abs/2507.02825)) that apply to a simulator with no judge model: is the task solvable only with the skill it claims to test, does the check at the end get the outcome right, and what should a reader know before trusting a number.

## Task validity

**It can be solved.** The scripted controller sees only what a model sees, plus a copy of the simulator that it uses for its predictions and never for its actions. On all 200 eval seeds per tier it lands 100% on easy, 98.5% on medium and 50.5% on hard (`results/m1_pd_tilt_eval.json`). Nobody has shown how much of hard is solvable, so 50.5% is a reference there, not a ceiling.

**Trivial policies don't solve it.** Random actions land 0 of 200 on easy, medium and hard (`results/m1_random_eval.json`). Engine off, full throttle, hovering, constant throttle, broken replies and copying the old prompt example all land 0 of 100 and score 0 ([Hall of Hacks](results/hall_of_hacks.md)).

**Easy only partly tests steering.** The pad reaches 10 m to each side and easy starts are within 20 m of its centre, so about half of the easy flights (53% of the eval seeds) start above the pad and may need no steering at all. The no steering baseline (`baselines/no_steering.py`) controls its descent, never leans and ignores the pad. On the 200 eval seeds per tier it lands:

| tier | starts above the pad | no steering lands (95% CI) | scripted controller lands |
|---|---|---|---|
| short | 100.0% | 81.0% (76.0% to 86.0%) | 100.0% |
| easy | 53.0% | 38.0% (32.0% to 44.5%) | 100.0% |
| medium | 6.5% | 0.5% (0.0% to 1.5%) | 98.5% |
| hard | 3.0% | 0.0% (0.0% to 0.0%) | 50.5% |

So read every landing rate next to this one, the way a prediction hit rate is read next to the constant speed guess. The Hall of Hacks table and every v1 results file show it on the same seeds (`no_steering_baseline`), with the difference and its 95% CI. A model that lands 40% of easy flights has shown it can slow down, not that it can steer. Medium and hard almost always need steering. `short`, the training tier, hardly tests it at all: every start is above the pad. The seeds are the same as before v1.0.

**Use medium as the headline tier.** No steering lands about 0% there (1 of 200), so a landing rate clearly above that needs real steering, and the scripted controller shows the tier can be solved (98.5%).

## Outcome validity

* **The landing check** is five strict limits at the moment of contact: vertical speed under 2 m/s, sideways speed under 1 m/s, within 10 m of the pad, tilt under 5°, spin under 10°/s. `test_success_thresholds` tests each limit just inside and just outside, in both directions.
* **Touchdown** falls between two physics steps, so the state is interpolated back to altitude 0. Tests check it against exact linear motion, and that the speed reported is the contact speed and not the speed after passing through the ground.
* **Only a landing scores.** A crash gets 0 however soft it is. The training reward still gives partial credit for soft crashes, because a weak model needs some signal, and a soft touchdown in the wrong place collects it.
* **The score reads only how the flight ended.** `test_predictions_never_change_the_score` flies the same actions with perfect, missing and absurd predictions and gets the same score.
* **Broken replies** turn the engine off for that second. They never beat a readable reply with the same action.
* **Same seed, same flight.** The same seed and actions give identical states bit for bit on one machine. Another operating system can differ in the last bits of sin, cos and exp.

## Does the physics step size matter?

`scripts/dt_sensitivity.py` flies the scripted controller on the same 200 seeds per tier with each 0.05 s step cut into 2 and 4. Wind and autopilot stay on the 0.05 s grid, so only the integration error changes.

| tier | step (s) | landed | stopped landing | started landing | mean touchdown speed (m/s) | change on the same seed: median / 95th percentile / max (m/s) |
|---|---|---|---|---|---|---|
| easy | 0.05 | 200 of 200 | 0 | 0 | 0.984 | 0.000 / 0.000 / 0.000 |
| easy | 0.025 | 200 of 200 | 0 | 0 | 0.984 | 0.001 / 0.002 / 0.005 |
| easy | 0.0125 | 200 of 200 | 0 | 0 | 0.984 | 0.001 / 0.003 / 0.005 |
| medium | 0.05 | 197 of 200 | 0 | 0 | 1.062 | 0.000 / 0.000 / 0.000 |
| medium | 0.025 | 196 of 200 | 1 | 0 | 1.060 | 0.003 / 0.018 / 0.171 |
| medium | 0.0125 | 195 of 200 | 2 | 0 | 1.060 | 0.004 / 0.025 / 0.176 |
| hard | 0.05 | 101 of 200 | 0 | 0 | 1.943 | 0.000 / 0.000 / 0.000 |
| hard | 0.025 | 102 of 200 | 0 | 1 | 1.927 | 0.018 / 0.131 / 0.490 |
| hard | 0.0125 | 100 of 200 | 3 | 2 | 1.928 | 0.029 / 0.177 / 0.897 |

Typical touchdown speeds barely move. A few flights change outcome: none on easy, at most 2 of 200 on medium and 5 of 200 on hard. All of them flip on sideways speed, and all were within 0.2 m/s of the 1 m/s limit at the default step. That is far below the sampling error of 200 flights, so the step is fine for comparing models, but a single flight's outcome near a limit shouldn't be read closely. The benchmark keeps 0.05 s. This was checked for the scripted controller only.

## Known limitations

* **2D and simplified.** Semi implicit Euler at 0.05 s, drag proportional to speed, wind as one sideways acceleration that is the same at every altitude.
* **An autopilot does the balancing.** In the default tilt mode the model picks a lean and a 20 Hz controller moves the nozzle. That tests guidance, not stabilisation. Gimbal mode tests both.
* **The prompt gives hover throttles** (0.40 full, 0.27 empty). They're facts about the rocket, but a model can still use them as an action without thinking.
* **Prediction hit rates depend on the flight.** A policy chooses the states it predicts, so it can make them easy (run A) or make the comparison guess fail (run D). Neither the hit rate nor the difference proves skill alone.
* **Small samples.** API models have 15 to 20 flights each. The bootstrap interval for zero landings is "0 to 0", which is too narrow: for 0 of 20 the exact 95% upper limit is 16.8%, for 0 of 100 it is 3.6%.
* **Single seed RL runs.** Every training run in RESULTS.md was done once. They show that a failure can happen, not how often.
* **Public eval seeds.** Anyone can train on them. Nothing in the repo was tuned on them, but a submitted result has to be taken on trust.
* **Results from before v1.0** used the v0 prompt, whose example reply was a usable action that weak models copied. They aren't directly comparable with v1 results.

## Not modeled

3D motion and roll, engine start up and throttle lag, limits on relights, fuel slosh, bending, landing legs and ground contact after touchdown, ground effect, air density changing with altitude, lift and other aerodynamic forces from tilt, wind changing with altitude, sensor noise other than the wind reading on hard, and delay between the model's reply and the action. Time stands still while the model thinks.
