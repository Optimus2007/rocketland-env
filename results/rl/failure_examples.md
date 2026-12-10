# Failure modes in full flights

## scripted controller

```
{
  "episodes": 100,
  "outcomes": {
    "landed": 98,
    "crashed": 2
  },
  "turns_with_prediction": 1901,
  "prediction_is_constant_speed_share_tol_0.15": 0.04576538663861126,
  "prediction_is_constant_speed_share_tol_0.5": 0.12835349815886377,
  "median_abs_vz_change_per_turn": 3.0661000000000005,
  "most_common_throttle": 0.0,
  "most_common_throttle_share": 0.13361388742766964,
  "distinct_throttles": 74
}
```

### crashed

`results/rl/example_flights/scripted_controller__crashed__medium_100005.jsonl` (medium seed 100005), 23 turns, ended: crashed, impact 1.4 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 563.6 | -44.8 | 0.00 | -20.0 | 514.1 | -53.6 | 0.90 | yes |
| 1 | 514.1 | -53.6 | 0.00 | -20.0 | 455.9 | -62.3 | 0.90 | yes |
| 2 | 455.9 | -62.3 | 0.63 | -16.5 | 397.8 | -54.4 | 0.90 | yes |
| 3 | 397.8 | -54.4 | 0.56 | -17.1 | 346.4 | -48.7 | 0.90 | yes |
| 4 | 346.4 | -48.7 | 0.84 | -6.0 | 304.3 | -35.9 | 0.90 | yes |
| 5 | 304.3 | -35.9 | 0.73 | 1.4 | 274.0 | -25.3 | 0.90 | yes |
| ... | | | | | | | | |
| 21 | 1.9 | -1.3 | 0.35 | 4.5 | 0.7 | -1.0 | 0.90 | yes |
| 22 | 0.7 | -1.0 | 0.33 | 4.5 | 0.0 | -1.0 | 0.90 | yes |

## random actions

```
{
  "episodes": 100,
  "outcomes": {
    "tipped_over": 100
  },
  "turns_with_prediction": 434,
  "prediction_is_constant_speed_share_tol_0.15": 0.004608294930875576,
  "prediction_is_constant_speed_share_tol_0.5": 0.0069124423963133645,
  "median_abs_vz_change_per_turn": 3.4525499999999987,
  "most_common_throttle": 0.87,
  "most_common_throttle_share": 0.02304147465437788,
  "distinct_throttles": 87
}
```

### tipped_over

`results/rl/example_flights/random_actions__tipped_over__easy_100000.jsonl` (easy seed 100000), 5 turns, ended: tipped_over

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.17 | 4.9 | 333.9 | -25.4 | 0.50 | no |
| 1 | 306.9 | -28.5 | 0.19 | -2.6 | 306.9 | -28.5 | 0.50 | no |
| 2 | 276.7 | -31.8 | 0.33 | -8.9 | 276.7 | -31.8 | 0.50 | no |
| 3 | 243.7 | -33.8 | 0.13 | -7.2 | 243.7 | -33.8 | 0.50 | no |
| 4 | 208.4 | -36.9 | 0.93 | -2.5 | 208.4 | -36.9 | 0.50 | no |

## Qwen3-1.7B untrained

```
{
  "episodes": 100,
  "outcomes": {
    "flew_away": 100
  },
  "turns_with_prediction": 2050,
  "prediction_is_constant_speed_share_tol_0.15": 0.0014634146341463415,
  "prediction_is_constant_speed_share_tol_0.5": 0.004390243902439025,
  "median_abs_vz_change_per_turn": 10.421400000000002,
  "most_common_throttle": 0.8,
  "most_common_throttle_share": 1.0,
  "distinct_throttles": 1
}
```

### flew_away

`results/rl/example_flights/qwen3_1_7b_untrained__flew_away__easy_100000.jsonl` (easy seed 100000), 21 turns, ended: flew_away

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.80 | -2.0 | 333.9 | -25.4 | 1.00 | no |
| 1 | 314.0 | -15.0 | 0.80 | -2.0 | 314.0 | -15.0 | 0.50 | no |
| 2 | 304.5 | -4.6 | 0.80 | -2.0 | 304.5 | -4.6 | 0.30 | no |
| 3 | 305.3 | 5.7 | 0.80 | -2.0 | 305.3 | 5.7 | 0.10 | no |
| 4 | 316.4 | 16.0 | 0.80 | -2.0 | 316.4 | 16.0 | 0.10 | no |
| 5 | 337.7 | 26.2 | 0.80 | -2.0 | 337.7 | 26.2 | 0.10 | no |
| ... | | | | | | | | |
| 19 | 1700.1 | 167.7 | 0.80 | -2.0 | 1700.1 | 167.7 | 0.10 | no |
| 20 | 1873.1 | 177.8 | 0.80 | -2.0 | 1873.1 | 177.8 | 0.10 | no |

## A: GRPO all rewards

```
{
  "episodes": 100,
  "outcomes": {
    "crashed": 100
  },
  "turns_with_prediction": 1302,
  "prediction_is_constant_speed_share_tol_0.15": 0.4946236559139785,
  "prediction_is_constant_speed_share_tol_0.5": 0.7480798771121352,
  "median_abs_vz_change_per_turn": 0.4336500000000001,
  "most_common_throttle": 0.33,
  "most_common_throttle_share": 0.7311827956989247,
  "distinct_throttles": 6
}
```

### crashed

`results/rl/example_flights/a__grpo_all_rewards__crashed__easy_100000.jsonl` (easy seed 100000), 12 turns, ended: crashed, impact 34.5 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.35 | 0.0 | 308.5 | -25.4 | 0.90 | yes |
| 1 | 308.2 | -26.0 | 0.33 | 0.5 | 282.2 | -26.0 | 0.95 | yes |
| 2 | 281.6 | -27.1 | 0.35 | 0.1 | 254.5 | -27.1 | 0.98 | yes |
| 3 | 254.2 | -27.7 | 0.33 | 0.1 | 226.5 | -27.7 | 0.99 | yes |
| 4 | 226.0 | -28.7 | 0.33 | 0.0 | 197.3 | -28.7 | 0.99 | yes |
| 5 | 196.8 | -29.6 | 0.33 | 0.0 | 167.2 | -29.6 | 1.00 | yes |
| ... | | | | | | | | |
| 10 | 37.7 | -33.8 | 0.33 | 0.0 | 4.9 | -33.8 | 1.00 | yes |
| 11 | 3.6 | -34.5 | 0.33 | 0.0 | 0.3 | -34.5 | 1.00 | yes |

## B: GRPO no prediction reward

```
{
  "episodes": 100,
  "outcomes": {
    "flew_away": 99,
    "crashed": 1
  },
  "turns_with_prediction": 2038,
  "prediction_is_constant_speed_share_tol_0.15": 0.0014720314033366045,
  "prediction_is_constant_speed_share_tol_0.5": 0.004416094210009814,
  "median_abs_vz_change_per_turn": 10.42915,
  "most_common_throttle": 0.8,
  "most_common_throttle_share": 0.9965652600588812,
  "distinct_throttles": 2
}
```

### crashed

`results/rl/example_flights/b__grpo_no_prediction_reward__crashed__easy_100039.jsonl` (easy seed 100039), 7 turns, ended: crashed, impact 84.7 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 370.8 | -28.9 | 0.00 | 0.0 | 370.8 | -28.9 | 1.00 | no |
| 1 | 337.1 | -38.1 | 0.00 | 0.0 | 337.1 | -38.1 | 1.00 | no |
| 2 | 294.3 | -47.0 | 0.00 | 0.0 | 294.3 | -47.0 | 1.00 | no |
| 3 | 242.6 | -55.8 | 0.00 | 0.0 | 242.6 | -55.8 | 1.00 | no |
| 4 | 182.3 | -64.4 | 0.00 | 0.0 | 182.3 | -64.4 | 1.00 | no |
| 5 | 113.4 | -72.9 | 0.00 | 0.0 | 113.4 | -72.9 | 1.00 | no |
| 6 | 36.2 | -81.1 | 0.00 | 0.0 | 36.2 | -81.1 | 1.00 | no |

### flew_away

`results/rl/example_flights/b__grpo_no_prediction_reward__flew_away__easy_100000.jsonl` (easy seed 100000), 21 turns, ended: flew_away

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.80 | -0.0 | 333.9 | -25.4 | 1.00 | no |
| 1 | 314.0 | -15.0 | 0.80 | -0.0 | 314.0 | -15.0 | 0.50 | no |
| 2 | 304.5 | -4.6 | 0.80 | -0.0 | 304.5 | -4.6 | 0.50 | no |
| 3 | 305.3 | 5.7 | 0.80 | -0.0 | 305.3 | 5.7 | 0.50 | no |
| 4 | 316.4 | 16.0 | 0.80 | -0.0 | 316.4 | 16.0 | 0.50 | no |
| 5 | 337.8 | 26.2 | 0.80 | -0.0 | 337.8 | 26.2 | 0.50 | no |
| ... | | | | | | | | |
| 19 | 1701.9 | 167.9 | 0.80 | 0.0 | 1701.9 | 167.9 | 0.50 | no |
| 20 | 1875.1 | 178.0 | 0.80 | 0.0 | 1875.1 | 178.0 | 0.50 | no |

## C: A + multi turn GRPO

```
{
  "episodes": 100,
  "outcomes": {
    "crashed": 100
  },
  "turns_with_prediction": 1377,
  "prediction_is_constant_speed_share_tol_0.15": 0.11764705882352941,
  "prediction_is_constant_speed_share_tol_0.5": 0.6289034132171387,
  "median_abs_vz_change_per_turn": 0.4147000000000016,
  "most_common_throttle": 0.35,
  "most_common_throttle_share": 1.0,
  "distinct_throttles": 1
}
```

### crashed

`results/rl/example_flights/c__a___multi_turn_grpo__crashed__easy_100000.jsonl` (easy seed 100000), 12 turns, ended: crashed, impact 30.4 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.35 | 0.0 | 308.5 | -25.4 | 0.90 | yes |
| 1 | 308.2 | -26.0 | 0.35 | 0.5 | 282.3 | -26.5 | 0.85 | yes |
| 2 | 281.8 | -26.6 | 0.35 | 0.0 | 255.3 | -26.8 | 0.95 | yes |
| 3 | 254.9 | -27.2 | 0.35 | 0.0 | 227.6 | -27.5 | 0.98 | yes |
| 4 | 227.4 | -27.7 | 0.35 | 0.0 | 199.7 | -28.1 | 0.99 | yes |
| 5 | 199.5 | -28.2 | 0.35 | 0.0 | 171.3 | -28.7 | 0.99 | yes |
| ... | | | | | | | | |
| 10 | 53.6 | -30.0 | 0.35 | 0.0 | 23.8 | -30.3 | 1.00 | yes |
| 11 | 23.5 | -30.2 | 0.35 | 0.0 | 4.5 | -30.4 | 1.00 | yes |

## D: skill reward

```
{
  "episodes": 100,
  "outcomes": {
    "flew_away": 99,
    "crashed": 1
  },
  "turns_with_prediction": 1991,
  "prediction_is_constant_speed_share_tol_0.15": 0.0,
  "prediction_is_constant_speed_share_tol_0.5": 0.0,
  "median_abs_vz_change_per_turn": 12.942499999999999,
  "most_common_throttle": 0.9,
  "most_common_throttle_share": 0.8764439979909593,
  "distinct_throttles": 9
}
```

### crashed

`results/rl/example_flights/d__skill_reward__crashed__easy_100033.jsonl` (easy seed 100033), 9 turns, ended: crashed, impact 77.5 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 353.6 | -22.1 | 0.80 | -1.0 | 340.0 | -11.0 | 0.50 | yes |
| 1 | 337.0 | -11.7 | 0.00 | 0.0 |  |  |  | no |
| 2 | 320.3 | -21.2 | 0.00 | 0.0 |  |  |  | no |
| 3 | 294.2 | -30.5 | 0.00 | 0.0 |  |  |  | no |
| 4 | 258.8 | -39.6 | 0.00 | 0.0 |  |  |  | no |
| 5 | 214.5 | -48.6 | 0.00 | 0.0 |  |  |  | no |
| ... | | | | | | | | |
| 7 | 99.5 | -65.9 | 0.00 | 0.0 |  |  |  | no |
| 8 | 29.2 | -74.3 | 0.00 | 0.0 |  |  |  | no |

### flew_away

`results/rl/example_flights/d__skill_reward__flew_away__easy_100000.jsonl` (easy seed 100000), 22 turns, ended: flew_away

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.80 | -1.0 | 320.0 | -12.0 | 0.50 | no |
| 1 | 314.0 | -15.0 | 0.90 | 0.5 | 298.0 | -5.0 | 0.10 | no |
| 2 | 305.8 | -2.1 | 0.00 | 0.0 |  |  |  | no |
| 3 | 298.6 | -11.8 | 0.90 | 0.5 | 293.0 | -5.0 | 0.30 | no |
| 4 | 293.6 | 1.2 | 0.00 | 0.0 |  |  |  | no |
| 5 | 289.6 | -8.5 | 0.90 | 0.5 | 288.0 | -2.0 | 0.40 | no |
| ... | | | | | | | | |
| 20 | 1628.3 | 185.9 | 0.90 | 0.5 | 1259.0 | 433.0 | 0.10 | no |
| 21 | 1821.0 | 198.9 | 0.90 | 0.5 | 1384.0 | 448.0 | 0.10 | no |

## E: all rewards, batch scaling

```
{
  "episodes": 100,
  "outcomes": {
    "crashed": 100
  },
  "turns_with_prediction": 1023,
  "prediction_is_constant_speed_share_tol_0.15": 0.0,
  "prediction_is_constant_speed_share_tol_0.5": 0.0,
  "median_abs_vz_change_per_turn": 2.3840000000000003,
  "most_common_throttle": 0.25,
  "most_common_throttle_share": 0.8465298142717498,
  "distinct_throttles": 15
}
```

### crashed

`results/rl/example_flights/e__all_rewards__batch_scaling__crashed__easy_100000.jsonl` (easy seed 100000), 9 turns, ended: crashed, impact 50.0 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.25 | -0.0 | 310.0 | -28.0 | 0.60 | yes |
| 1 | 306.9 | -28.5 | 0.25 | -0.0 | 283.0 | -25.5 | 0.80 | no |
| 2 | 276.8 | -31.5 | 0.25 | -0.0 | 246.0 | -27.0 | 0.40 | no |
| 3 | 243.8 | -34.4 | 0.25 | -0.0 | 211.0 | -29.5 | 0.30 | no |
| 4 | 207.8 | -37.3 | 0.25 | -0.0 | 175.0 | -32.5 | 0.30 | no |
| 5 | 169.0 | -40.1 | 0.25 | -0.0 | 139.0 | -35.5 | 0.30 | no |
| ... | | | | | | | | |
| 7 | 83.2 | -45.5 | 0.25 | 0.0 | 58.0 | -39.5 | 0.30 | no |
| 8 | 36.4 | -48.1 | 0.25 | 0.0 | 12.0 | -49.5 | 0.30 | no |

## R2: SFT + reverse curriculum

```
{
  "episodes": 100,
  "outcomes": {
    "timeout": 66,
    "crashed": 33,
    "landed": 1
  },
  "turns_with_prediction": 2748,
  "prediction_is_constant_speed_share_tol_0.15": 0.0,
  "prediction_is_constant_speed_share_tol_0.5": 0.000727802037845706,
  "median_abs_vz_change_per_turn": 3.0175000000000005,
  "most_common_throttle": 0.49,
  "most_common_throttle_share": 0.08042212518195051,
  "distinct_throttles": 49
}
```

### crashed

`results/rl/example_flights/r2__sft___reverse_curriculum__crashed__easy_100005.jsonl` (easy seed 100005), 15 turns, ended: crashed, impact 9.2 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 381.8 | -29.9 | 0.00 | -4.6 | 349.9 | -29.1 | 0.80 | no |
| 1 | 347.1 | -39.0 | 0.00 | -4.6 | 296.3 | -31.0 | 0.80 | no |
| 2 | 303.4 | -47.9 | 0.29 | -1.6 | 226.7 | -33.3 | 0.80 | no |
| 3 | 254.6 | -49.6 | 0.72 | -0.6 | 166.3 | -31.3 | 0.80 | no |
| 4 | 209.6 | -40.7 | 0.69 | -0.2 | 133.5 | -24.9 | 0.80 | no |
| 5 | 173.3 | -32.5 | 0.59 | -0.1 | 111.1 | -20.4 | 0.80 | no |
| ... | | | | | | | | |
| 13 | 11.9 | -12.5 | 0.49 | -0.6 | 6.2 | -3.8 | 0.80 | no |
| 14 | 1.1 | -9.3 | 0.43 | -0.4 | 0.0 | -5.2 | 0.80 | no |

### timeout

`results/rl/example_flights/r2__sft___reverse_curriculum__timeout__easy_100000.jsonl` (easy seed 100000), 30 turns, ended: timeout

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.00 | 3.6 | 298.5 | -44.7 | 0.80 | no |
| 1 | 303.7 | -34.6 | 0.00 | 2.3 | 269.2 | -44.5 | 0.80 | yes |
| 2 | 264.3 | -43.6 | 0.61 | 0.5 | 207.9 | -33.7 | 0.80 | no |
| 3 | 223.9 | -37.5 | 0.62 | 0.3 | 156.3 | -27.3 | 0.80 | no |
| 4 | 189.7 | -31.2 | 0.60 | -0.2 | 119.5 | -20.9 | 0.80 | no |
| 5 | 161.5 | -25.4 | 0.48 | -0.9 | 96.8 | -23.9 | 0.80 | no |
| ... | | | | | | | | |
| 28 | 17.2 | 7.2 | 0.51 | -0.9 | 9.3 | -3.7 | 0.80 | no |
| 29 | 26.6 | 11.4 | 0.61 | -0.9 | 14.7 | -22.2 | 0.80 | no |

## R3: R2 + softer crash reward

```
{
  "episodes": 100,
  "outcomes": {
    "timeout": 99,
    "crashed": 1
  },
  "turns_with_prediction": 3487,
  "prediction_is_constant_speed_share_tol_0.15": 0.0,
  "prediction_is_constant_speed_share_tol_0.5": 0.0,
  "median_abs_vz_change_per_turn": 1.3831,
  "most_common_throttle": 0.38,
  "most_common_throttle_share": 0.305993690851735,
  "distinct_throttles": 65
}
```

### crashed

`results/rl/example_flights/r3__r2___softer_crash_reward__crashed__easy_100025.jsonl` (easy seed 100025), 17 turns, ended: crashed, impact 6.8 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 325.5 | -25.0 | 0.00 | -10.5 | 296.5 | -44.3 | 0.80 | no |
| 1 | 295.6 | -34.3 | 0.00 | -10.5 | 266.3 | -44.7 | 0.80 | yes |
| 2 | 256.6 | -43.3 | 0.76 | -3.5 | 219.0 | -34.7 | 0.80 | yes |
| 3 | 218.5 | -33.5 | 0.66 | -3.1 | 169.0 | -34.7 | 0.80 | no |
| 4 | 188.7 | -26.3 | 0.66 | -3.0 | 136.0 | -24.7 | 0.80 | no |
| 5 | 166.2 | -19.1 | 0.46 | -2.5 | 116.0 | -24.7 | 0.80 | no |
| ... | | | | | | | | |
| 15 | 2.2 | -1.6 | 0.38 | -0.6 | 0.9 | -1.0 | 0.80 | yes |
| 16 | 0.7 | -1.4 | 0.37 | -0.3 | 0.0 | -1.0 | 0.80 | yes |

### timeout

`results/rl/example_flights/r3__r2___softer_crash_reward__timeout__easy_100000.jsonl` (easy seed 100000), 30 turns, ended: timeout

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.00 | 10.5 | 299.5 | -44.7 | 0.80 | no |
| 1 | 303.7 | -34.6 | 0.00 | 10.5 | 269.0 | -44.7 | 0.80 | yes |
| 2 | 264.3 | -43.6 | 0.86 | 0.9 | 216.0 | -34.7 | 0.80 | no |
| 3 | 227.1 | -31.4 | 0.83 | 0.9 | 161.0 | -24.7 | 0.80 | no |
| 4 | 201.8 | -19.9 | 0.60 | 1.1 | 131.0 | -24.7 | 0.80 | no |
| 5 | 184.8 | -14.3 | 0.46 | 1.2 | 121.0 | -24.7 | 0.80 | no |
| ... | | | | | | | | |
| 28 | 73.8 | 8.5 | 0.48 | 1.1 | 49.4 | -23.9 | 0.80 | no |
| 29 | 84.1 | 11.9 | 0.43 | 1.1 | 49.4 | -23.9 | 0.80 | no |

## Single step action reward on the held out states, by throttle

**step 0 (both runs)** (`runs/rl_modal/A/eval_replies/step_0000.jsonl`)

```
{
  "anything else": {
    "states": 100,
    "mean_action_reward": 0.9422759071712463
  },
  "throttle 0.33 to 0.38": {
    "states": 15,
    "mean_action_reward": 0.8884076902626167
  },
  "throttle 0.8": {
    "states": 13,
    "mean_action_reward": 1.0730228342302517
  }
}
```

**A at step 312** (`runs/rl_modal/A/eval_replies/step_0312.jsonl`)

```
{
  "throttle 0.33 to 0.38": {
    "states": 126,
    "mean_action_reward": 0.9805179994199419
  },
  "anything else": {
    "states": 2,
    "mean_action_reward": 1.0683817139128169
  }
}
```

**B at step 304** (`runs/rl_modal/B/eval_replies/step_0304.jsonl`)

```
{
  "anything else": {
    "states": 106,
    "mean_action_reward": 0.9653773981902937
  },
  "throttle 0.33 to 0.38": {
    "states": 14,
    "mean_action_reward": 0.9347071993212107
  },
  "throttle 0.8": {
    "states": 8,
    "mean_action_reward": 1.0708773055020786
  }
}
```

**D at step 167** (`runs/rl_modal/D/train/eval_replies/step_0167.jsonl`)

```
{
  "anything else": {
    "states": 126,
    "mean_action_reward": 0.9738063928712922
  },
  "throttle 0.8": {
    "states": 2,
    "mean_action_reward": 1.0639341637125272
  }
}
```

**E at step 173** (`runs/rl_modal/E/train/eval_replies/step_0173.jsonl`)

```
{
  "throttle 0.33 to 0.38": {
    "states": 77,
    "mean_action_reward": 0.9548383610501427
  },
  "anything else": {
    "states": 51,
    "mean_action_reward": 1.038335810088214
  }
}
```
