# Failure modes in full flights

## random actions

```
{
  "episodes": 100,
  "outcomes": {
    "tipped_over": 100
  },
  "turns_with_prediction": 434,
  "prediction_is_constant_speed_share": 0.004608294930875576,
  "most_common_throttle": 0.87,
  "most_common_throttle_share": 0.02304147465437788,
  "distinct_throttles": 87
}
```

### tipped_over

`runs/rl_baseline_random_50/episodes/easy_100000.jsonl` (easy seed 100000), 5 turns, ended: tipped_over

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.17 | 4.9 | 333.88523893488934 | -25.369475862922712 | 0.5 | no |
| 1 | 306.9 | -28.5 | 0.19 | -2.6 | 306.87517573308554 | -28.4786626636592 | 0.5 | no |
| 2 | 276.7 | -31.8 | 0.33 | -8.9 | 276.65698155688995 | -31.846654471990036 | 0.5 | no |
| 3 | 243.7 | -33.8 | 0.13 | -7.2 | 243.7187729115592 | -33.769704356756066 | 0.5 | no |
| 4 | 208.4 | -36.9 | 0.93 | -2.5 | 208.3681092668301 | -36.90486806708515 | 0.5 | no |

## Qwen3-1.7B untrained

```
{
  "episodes": 100,
  "outcomes": {
    "flew_away": 100
  },
  "turns_with_prediction": 2050,
  "prediction_is_constant_speed_share": 0.0014634146341463415,
  "most_common_throttle": 0.8,
  "most_common_throttle_share": 1.0,
  "distinct_throttles": 1
}
```

### flew_away

`runs/rl_modal/B/runs/rl_base_qwen3_1.7b/episodes/easy_100000.jsonl` (easy seed 100000), 21 turns, ended: flew_away

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.80 | -2.0 | 333.9 | -25.4 | 1.0 | no |
| 1 | 314.0 | -15.0 | 0.80 | -2.0 | 314.0 | -15.0 | 0.5 | no |
| 2 | 304.5 | -4.6 | 0.80 | -2.0 | 304.5 | -4.6 | 0.3 | no |
| 3 | 305.3 | 5.7 | 0.80 | -2.0 | 305.3 | 5.7 | 0.1 | no |
| 4 | 316.4 | 16.0 | 0.80 | -2.0 | 316.4 | 16.0 | 0.1 | no |
| 5 | 337.7 | 26.2 | 0.80 | -2.0 | 337.7 | 26.2 | 0.1 | no |
| ... | | | | | | | | |
| 19 | 1700.1 | 167.7 | 0.80 | -2.0 | 1700.1 | 167.7 | 0.1 | no |
| 20 | 1873.1 | 177.8 | 0.80 | -2.0 | 1873.1 | 177.8 | 0.1 | no |

## A: GRPO all rewards

```
{
  "episodes": 100,
  "outcomes": {
    "crashed": 100
  },
  "turns_with_prediction": 1302,
  "prediction_is_constant_speed_share": 0.4946236559139785,
  "most_common_throttle": 0.33,
  "most_common_throttle_share": 0.7311827956989247,
  "distinct_throttles": 6
}
```

### crashed

`runs/rl_modal/A/runs/rl_single_A_all_rewards/episodes/easy_100000.jsonl` (easy seed 100000), 12 turns, ended: crashed, impact 34.5 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.35 | 0.0 | 308.5 | -25.4 | 0.9 | yes |
| 1 | 308.2 | -26.0 | 0.33 | 0.5 | 282.2 | -26.0 | 0.95 | yes |
| 2 | 281.6 | -27.1 | 0.35 | 0.1 | 254.5 | -27.1 | 0.98 | yes |
| 3 | 254.2 | -27.7 | 0.33 | 0.1 | 226.5 | -27.7 | 0.99 | yes |
| 4 | 226.0 | -28.7 | 0.33 | 0.0 | 197.3 | -28.7 | 0.995 | yes |
| 5 | 196.8 | -29.6 | 0.33 | 0.0 | 167.2 | -29.6 | 0.999 | yes |
| ... | | | | | | | | |
| 10 | 37.7 | -33.8 | 0.33 | 0.0 | 4.9 | -33.8 | 0.999 | yes |
| 11 | 3.6 | -34.5 | 0.33 | 0.0 | 0.3 | -34.5 | 0.999 | yes |

## B: GRPO no prediction reward

```
{
  "episodes": 100,
  "outcomes": {
    "flew_away": 99,
    "crashed": 1
  },
  "turns_with_prediction": 2038,
  "prediction_is_constant_speed_share": 0.0014720314033366045,
  "most_common_throttle": 0.8,
  "most_common_throttle_share": 0.9965652600588812,
  "distinct_throttles": 2
}
```

### crashed

`runs/rl_modal/B/runs/rl_single_B_no_prediction/episodes/easy_100039.jsonl` (easy seed 100039), 7 turns, ended: crashed, impact 84.7 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 370.8 | -28.9 | 0.00 | 0.0 | 370.8 | -28.9 | 1.0 | no |
| 1 | 337.1 | -38.1 | 0.00 | 0.0 | 337.1 | -38.1 | 1.0 | no |
| 2 | 294.3 | -47.0 | 0.00 | 0.0 | 294.3 | -47.0 | 1.0 | no |
| 3 | 242.6 | -55.8 | 0.00 | 0.0 | 242.6 | -55.8 | 1.0 | no |
| 4 | 182.3 | -64.4 | 0.00 | 0.0 | 182.3 | -64.4 | 1.0 | no |
| 5 | 113.4 | -72.9 | 0.00 | 0.0 | 113.4 | -72.9 | 1.0 | no |
| 6 | 36.2 | -81.1 | 0.00 | 0.0 | 36.2 | -81.1 | 1.0 | no |

### flew_away

`runs/rl_modal/B/runs/rl_single_B_no_prediction/episodes/easy_100000.jsonl` (easy seed 100000), 21 turns, ended: flew_away

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.80 | -0.0 | 333.9 | -25.4 | 1.0 | no |
| 1 | 314.0 | -15.0 | 0.80 | -0.0 | 314.0 | -15.0 | 0.5 | no |
| 2 | 304.5 | -4.6 | 0.80 | -0.0 | 304.5 | -4.6 | 0.5 | no |
| 3 | 305.3 | 5.7 | 0.80 | -0.0 | 305.3 | 5.7 | 0.5 | no |
| 4 | 316.4 | 16.0 | 0.80 | -0.0 | 316.4 | 16.0 | 0.5 | no |
| 5 | 337.8 | 26.2 | 0.80 | -0.0 | 337.8 | 26.2 | 0.5 | no |
| ... | | | | | | | | |
| 19 | 1701.9 | 167.9 | 0.80 | 0.0 | 1701.9 | 167.9 | 0.5 | no |
| 20 | 1875.1 | 178.0 | 0.80 | 0.0 | 1875.1 | 178.0 | 0.5 | no |
