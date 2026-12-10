# Dark room probe

Same model, same easy seeds, three prompts that differ in one sentence: scored on both, on predictions only, or on landing only.

| model | scored on | flights | landed | outcomes | prediction hits | constant speed guess hits | predictions that are the guess | mean speed change per turn (m/s) | turns holding speed (under 1 m/s change) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3 32B | both | 20 | 0 | crashed 4, flew_away 14, timeout 2 | 40.1% | 16.5% | 2.7% | 8.10 | 8.7% |
| Qwen3 32B | prediction | 20 | 0 | crashed 10, flew_away 8, timeout 2 | 36.9% | 13.3% | 2.6% | 6.94 | 7.0% |
| Qwen3 32B | landing | 20 | 0 | crashed 5, flew_away 13, timeout 2 | 33.5% | 9.5% | 1.8% | 8.43 | 5.1% |
| gpt-oss-20b | both | 20 | 0 | crashed 1, flew_away 16, timeout 3 | 15.2% | 9.1% | 1.9% | 10.47 | 7.8% |
| gpt-oss-20b | prediction | 20 | 0 | crashed 1, flew_away 16, timeout 3 | 24.2% | 10.8% | 4.0% | 8.71 | 9.2% |
| gpt-oss-20b | landing | 20 | 0 | flew_away 16, timeout 4 | 6.3% | 4.9% | 0.5% | 11.20 | 3.8% |

Speed change, prediction only minus landing only (negative = steadier when paid for predictions):

* Qwen3 32B: -1.48 m/s per turn (95% CI -4.11 to +1.25)
* gpt-oss-20b: -2.48 m/s per turn (95% CI -3.63 to -1.45)
