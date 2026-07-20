# Historical synthetic `I+7P` first-shard report

This report records the original fixed-eight-frame interface probe. It is
superseded for video conclusions by `original_gop_2fps_first_shard_report.md`.

## Result

The 30-question shard contains six questions from each TempCompass temporal
dimension.

| Metric | Baseline | Full-on / comparison |
|---|---:|---:|
| Accuracy | 66.7% (20/30) | 66.7% (20/30) |
| Net change | - | 0.0pp |
| Answer agreement | - | 80.0% (24/30) |
| Baseline-correct retention | - | 90.0% (18/20) |
| Mean first-token KL | - | 0.03599 |
| Maximum first-token KL | - | 0.27552 |

Outcome transitions are 18 both correct, eight both wrong, two
baseline-correct to Full-on-wrong, and two baseline-wrong to Full-on-correct.
The zero net change is cancellation rather than lossless equivalence.

## Isolated stage measurements

- Language prefill: 34.94 s baseline versus 18.43 s Full-on, or 1.90x.
- ViT per P picture: 37.24 ms baseline versus 30.61 ms Full-on, or 1.22x.
- Visual KV storage compression: 3.44x.
- Mean codec-motion dynamic ratio: 74.5%.
- Mean language visual refresh ratio: 25.3%.

These are isolated stage timings and do not constitute end-to-end TTFT.

## Limitation

The input was created by uniformly sampling eight source frames and transcoding
them into a synthetic strict `I+7P` clip. It did not preserve the original GOP
or B-picture structure and was not a true frame-streaming evaluation. Use the
original-GOP report as the current result.
