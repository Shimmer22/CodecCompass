# Adaptive selector on the other two first-shard answer flips

The first 30-question run has three answer flips. The only baseline-correct to
Full-on-wrong case was already repaired by the adaptive selector. This check
tests the remaining two flips, both of which were baseline-wrong to
fixed-Top-25%-wrong.

Both ground-truth labels are B.

| Sample | Baseline | Fixed Top-25% | Adaptive | Correct? | Adaptive refresh | KL: fixed to adaptive |
|---|---:|---:|---:|---:|---:|---:|
| `1034419625_reverse:3515` | A | C | A | no | 68.3% | 0.00195 to 0.00017 |
| `1076877854_1073914229_0:4859` | A | C | A | no | 62.8% | 0.08171 to 0.03918 |

The adaptive policy restores baseline answer agreement in both cases but does
not make either baseline-wrong question correct. This is the desired behavior
for an acceleration method: it removes the additional answer divergence it had
introduced, while it cannot repair a semantic error already present in the
full-compute baseline.

The first case uses 14 frames, averages 68.3% refresh, and triggers four stale
token refreshes. The second uses eight frames, averages 62.8% refresh, and does
not reach the age limit. These two cases plus the repaired baseline-correct
failure mean that all three observed fixed-Top-25% answer flips return to their
baseline choices under the adaptive policy. This is still a three-case
diagnostic, not a replacement for rerunning the complete shard.
