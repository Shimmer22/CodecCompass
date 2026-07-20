# Single-case ablation: language partial-prefill reuse

## Case

- Sample: `1088279109:1773`
- Dimension: speed
- Correct option: C
- Original-GOP input: 40 sampled I/P pictures, including two full anchors

This is the only case in the first 30-question shard where the baseline is correct and the complete CodecCompass path is wrong.

## Controlled change

The original-GOP sampling, motion accumulation, context-preserving ViT reuse, post-ViT token-delta scores, and predictive-KV policy are held fixed. The only changed parameter is language visual-token refresh:

- Full-on failure: refresh post-ViT-delta Top-25%; reuse the remaining 75%.
- Ablation: refresh 100%; perform no language partial-prefill reuse.

Predictive KV replacement is applied only after the first generated token. Therefore it cannot change the first-token A/B/C/D choice measured here.

## Result

| Path | Answer | Correct | First-token KL vs baseline | Correct-label log-prob delta | Top-1 match |
|---|---:|---:|---:|---:|---:|
| Full baseline | C | yes | 0 | 0 | yes |
| Full-on, Top-25% refresh | B | no | 0.084894 | -0.400998 | no |
| No prefill reuse, 100% refresh | C | yes | 0.001376 | -0.034063 | yes |

The 100% refresh implementation also passes its independent equivalence gate against ordinary full prefill on the same ViT-reuse visual inputs: Top-1 matches, KL is `0.0000852`, and correct-label log-prob delta is `-0.000805`.

## Diagnosis

The error is localized to Stage 2 language partial-prefill reuse for this case. ViT reuse alone still yields the correct answer when every language visual token is refreshed. Stage 3 predictive KV cannot be the cause of the incorrect first choice because it is installed only after that choice has already been produced.

This is strong causal evidence for this one example, but it does not establish that every future Full-on regression will have the same cause. The next useful diagnostic is a refresh-ratio sweep on this case (25%, 50%, 75%, 100%) or a token-group localization analysis. Such a sweep was not run here because the requested first gate already returned to the correct answer.

## Timing note

The 100% diagnostic path takes 131.8 seconds versus 50.9 seconds for Top-25% partial prefill; it is a localization control, not a performance configuration. The baseline full prefill is about 137--145 seconds across the two runs.
