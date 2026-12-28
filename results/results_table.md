**short**

| policy | episodes | success % (95% CI) | no steering success % | reward (95% CI) | landing | fuel | prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | hit % | naive hit % | ECE | format errors % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 81.0 | 0.080 (0.078 to 0.082) | 0.000 | 0.000 | 0.283 | 0.750 | 9.3 | 4.51 | 14.3 | 24.4 | 0.357 | 0.0 |
| scripted controller (gimbal) | 200 | 100.0 (100.0 to 100.0) | 81.0 | 0.946 (0.945 to 0.947) | 1.000 | 0.859 | 0.801 | 0.793 | 0.0 | 0.00 | 100.0 | 34.8 | 0.100 | 0.0 |
| scripted controller (tilt) | 200 | 100.0 (100.0 to 100.0) | 81.0 | 0.946 (0.945 to 0.947) | 1.000 | 0.859 | 0.801 | 0.793 | 0.0 | 0.00 | 100.0 | 34.7 | 0.100 | 0.0 |
| Qwen3-1.7B, no training (tilt, T=0.7) | 100 | 0.0 (0.0 to 0.0) | 79.0 | 0.047 (0.046 to 0.047) | 0.000 | 0.000 | 0.015 | 0.887 | 63.8 | 9.96 | 0.0 | 0.0 | 0.175 | 0.0 |
| Qwen3-1.7B + copy scripted pilot (tilt, T=0.7) | 100 | 4.0 (1.0 to 8.0) | 79.0 | 0.197 (0.168 to 0.232) | 0.140 | 0.034 | 0.447 | 0.583 | 3.3 | 2.40 | 73.9 | 23.2 | 0.061 | 0.0 |
| Qwen3-1.7B + copy + GRPO (tilt, T=0.7) | 100 | 2.0 (0.0 to 5.0) | 79.0 | 0.196 (0.175 to 0.221) | 0.144 | 0.017 | 0.445 | 0.537 | 2.1 | 1.44 | 68.9 | 28.1 | 0.111 | 0.0 |

**easy**

| policy | episodes | success % (95% CI) | no steering success % | reward (95% CI) | landing | fuel | prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | hit % | naive hit % | ECE | format errors % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 38.0 | 0.068 (0.066 to 0.069) | 0.000 | 0.000 | 0.201 | 0.750 | 18.8 | 4.50 | 8.5 | 24.7 | 0.415 | 0.0 |
| scripted controller (gimbal) | 200 | 100.0 (100.0 to 100.0) | 38.0 | 0.938 (0.938 to 0.939) | 1.000 | 0.798 | 0.795 | 0.787 | 0.0 | 0.00 | 100.0 | 30.7 | 0.100 | 0.0 |
| scripted controller (tilt) | 200 | 100.0 (100.0 to 100.0) | 38.0 | 0.938 (0.937 to 0.939) | 1.000 | 0.798 | 0.794 | 0.786 | 0.0 | 0.00 | 100.0 | 30.2 | 0.100 | 0.0 |
| gemini-flash-lite-latest (tilt, T=0.7) | 20 | 0.0 (0.0 to 0.0) | 25.0 | 0.162 (0.155 to 0.168) | 0.000 | 0.000 | 0.783 | 0.883 | 0.9 | 1.06 | 89.0 | 78.8 | 0.078 | 0.0 |
| openai/gpt-oss-120b (gimbal, T=0.7) | 15 | 0.0 (0.0 to 0.0) | 20.0 | 0.117 (0.108 to 0.126) | 0.000 | 0.000 | 0.529 | 0.753 | 3.3 | 3.05 | 54.3 | 28.7 | 0.133 | 0.5 |
| openai/gpt-oss-20b (tilt, T=0.7) | 20 | 0.0 (0.0 to 0.0) | 25.0 | 0.033 (0.026 to 0.041) | 0.002 | 0.000 | 0.147 | 0.199 | 3.2 | 3.53 | 76.8 | 7.1 | 0.137 | 75.5 |

**medium**

| policy | episodes | success % (95% CI) | no steering success % | reward (95% CI) | landing | fuel | prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | hit % | naive hit % | ECE | format errors % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 0.5 | 0.059 (0.058 to 0.061) | 0.000 | 0.000 | 0.144 | 0.750 | 27.8 | 4.81 | 6.1 | 23.5 | 0.439 | 0.0 |
| scripted controller (gimbal) | 200 | 97.5 (95.0 to 99.5) | 0.5 | 0.933 (0.919 to 0.945) | 0.981 | 0.653 | 0.907 | 0.898 | 0.0 | 0.00 | 100.0 | 44.6 | 0.100 | 0.0 |
| scripted controller (tilt) | 200 | 98.5 (96.5 to 100.0) | 0.5 | 0.941 (0.930 to 0.949) | 0.989 | 0.659 | 0.915 | 0.905 | 0.0 | 0.00 | 100.0 | 46.3 | 0.100 | 0.0 |

**hard**

| policy | episodes | success % (95% CI) | no steering success % | reward (95% CI) | landing | fuel | prediction | calibration | mean abs alt err (m) | mean abs vz err (m/s) | hit % | naive hit % | ECE | format errors % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 200 | 0.0 (0.0 to 0.0) | 0.0 | 0.054 (0.053 to 0.056) | 0.000 | 0.000 | 0.111 | 0.750 | 36.8 | 5.14 | 5.0 | 31.1 | 0.450 | 0.0 |
| scripted controller (gimbal) | 200 | 45.5 (38.5 to 52.0) | 0.0 | 0.608 (0.568 to 0.646) | 0.580 | 0.215 | 0.905 | 0.895 | 0.0 | 0.00 | 100.0 | 51.3 | 0.100 | 0.0 |
| scripted controller (tilt) | 200 | 50.5 (44.0 to 57.0) | 0.0 | 0.639 (0.599 to 0.678) | 0.619 | 0.244 | 0.907 | 0.898 | 0.0 | 0.00 | 100.0 | 52.1 | 0.100 | 0.0 |
