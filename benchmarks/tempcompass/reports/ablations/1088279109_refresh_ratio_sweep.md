# Post-ViT-delta refresh-ratio sweep on the failing case

## Question

Does sample `1088279109:1773` fail because Top-25% language refresh is too aggressive, or because partial-prefill reuse is fundamentally invalid?

All variants hold original-GOP sampling, accumulated codec motion, context-preserving ViT reuse, post-ViT-delta ranking, and predictive-KV policy fixed. Only the fraction of language visual tokens refreshed per reusable P picture changes.

## Result

The correct answer is C.

| Refresh budget | Answer | First-token KL | Correct-label log-prob delta | Prefill time |
|---:|---:|---:|---:|---:|
| Top-25% | B | 0.084894 | -0.400998 | 50.89 s |
| Top-50% | B | 0.117591 | -0.491036 | 77.99 s |
| Top-75% | C | 0.003321 | -0.067316 | 108.88 s |
| 100% | C | 0.001376 | -0.034063 | 131.76 s |

The answer-recovery boundary lies between 50% and 75%. Distribution error is not monotonic between 25% and 50%, so token count alone does not smoothly control quality; the particular omitted token states matter.

## What the score distribution says

The sample has 40 inputs: two full anchors and 38 reusable P pictures. Across those reusable pictures:

| Selected fraction | Mean fraction of total post-ViT-delta score mass retained |
|---:|---:|
| Top-25% | 47.2% |
| Top-50% | 73.3% |
| Top-75% | 90.8% |

Top-25% score-mass coverage ranges from only 37.9% to 60.2% across frames. This is a broad-change video rather than a case where nearly all post-ViT change is concentrated in a few tokens. Codec motion independently marks 87.0% of P-picture regions dynamic on average, consistent with widespread physical change.

## Diagnosis

For this example, fixed Top-25% is too aggressive. Partial-prefill reuse is not fundamentally broken: retaining 25% reuse (Top-75% refresh) restores the correct answer and gives a first-token distribution close to baseline.

The stronger conclusion is not that the selector is already ideal. Needing 75% refresh means post-ViT delta does not concentrate all speed-relevant information in its highest-ranked 25--50% tokens. The evidence supports an adaptive budget based on score concentration or motion/change extent, rather than a globally fixed Top-25% budget. Establishing whether the ranking itself is suboptimal still requires an equal-budget comparison against codec motion, random selection, or an oracle language-KV delta selector.

For this case, a natural first adaptive rule is to refresh enough tokens to cover about 90% of per-frame post-ViT-delta score mass, with a configured minimum and maximum. The observed Top-75% path approximates that rule and recovers the answer. This proposal needs evaluation across more cases before becoming the default.
