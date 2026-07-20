# Adaptive selector validation on `1088279109:1773`

The new adaptive selector restores the correct answer C on the 40-frame failure
case. It holds original-GOP sampling, ViT reuse, and predictive KV fixed.

| Policy | Answer | Mean visual refresh | First-token KL | Correct-label log-prob delta | Prefill |
|---|---:|---:|---:|---:|---:|
| Fixed Top-25% | B | 25.6% incl. anchors | 0.08489 | -0.400998 | 50.89 s |
| Fixed Top-50% | B | 51.3% incl. anchors | 0.11759 | -0.491036 | 77.99 s |
| Adaptive | C | 70.9% incl. anchors | 0.02234 | -0.184984 | 99.93 s |
| Fixed Top-75% | C | 75.6% incl. anchors | 0.00332 | -0.067316 | 108.88 s |
| 100% | C | 100% | 0.00138 | -0.034063 | 131.76 s |

Across the 38 reusable P pictures, the adaptive base ratio ranges from 53.3%
to 75.0% and averages 69.6%. The realized ratio averages 70.1%, before the two
full anchors are included in the record-level 70.9% value. Mean realized delta
mass is 88.2%. Ten stale-token refreshes occur across eight frames, and the
maximum observed pre-selection reuse age is exactly eight.

The answer flip is fixed with slightly less work than fixed Top-75%, but its KL
is higher. This is a successful mechanism validation, not a claim that the
default constants are globally optimal. The next quality evaluation should run
the adaptive policy on the same 30-question shard before replacing the fixed
Top-25% result as the benchmark conclusion.
