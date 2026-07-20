# TempCompass original-GOP 2 fps: first-shard report

## Conclusion

On the same 30-question shard, the full Qwen2.5-VL-3B baseline reaches **70.0% (21/30)** and the complete CodecCompass path reaches **66.7% (20/30)**. The net drop is **3.33 percentage points (one question)**. Answer agreement is **90.0% (27/30)** and Full-on retains **95.2% (20/21)** of baseline-correct questions.

This input is materially closer to the intended video execution than the old synthetic `I+7P` probe. However, one question already represents 3.33 points in this small shard. The defensible conclusion is that one real quality regression appeared, not that the population-level drop has been estimated precisely.

## Original-bitstream input

This run does not transcode videos or construct a derived `I+7P` clip:

- It sequentially decodes the original video and retains picture type, timestamp, and codec motion vectors.
- Adjacent VLM inputs are at least 0.5 seconds apart. Aggregate effective sampling rate is **1.85 fps**.
- Only real I/P pictures are sent to the VLM. B pictures are decoded but are not VLM inputs.
- Motion regions from skipped P pictures between two samples are accumulated with a patchwise maximum.
- Reuse cannot cross a GOP boundary. An eligible I picture, or the first eligible P without a selected I reference in its GOP, becomes a full-compute and dense-BF16-KV anchor.

The 30 videos produce **632 input frames**, instead of the old fixed total of 240. Per-video input length is 7 minimum, 18 median, 21.1 mean, and 70 maximum. There are 124 full anchors (19.6% of frames). Three videos contain only anchors under this sampling rule and therefore offer no cross-frame partial-reuse opportunity.

## Quality

| Metric | Baseline | Full-on / comparison |
|---|---:|---:|
| Accuracy | 70.0% (21/30) | 66.7% (20/30) |
| Net change | - | -3.33pp |
| Answer agreement | - | 90.0% (27/30) |
| Baseline-correct retention | - | 95.2% (20/21) |
| Mean first-token KL | - | 0.02995 |
| Maximum first-token KL | - | 0.17140 |

Outcome transitions are: 20 both correct, 9 both wrong, one baseline-correct to Full-on-wrong, and zero baseline-wrong to Full-on-correct.

| Sample | Dimension | Label | Baseline to Full-on | Outcome | Frames |
|---|---|---:|---|---|---:|
| `1034419625_reverse:3515` | direction | B | A to C | wrong to wrong | 14 |
| `1076877854_1073914229_0:4859` | order | B | A to C | wrong to wrong | 8 |
| `1088279109:1773` | speed | C | C to B | correct to wrong | 40 |

Each dimension has six questions. Action, attribute change, direction, and order have no net drop. Speed changes from 83.3% to 66.7%, which is one question. Six questions are insufficient to attribute a stable failure mode to the speed category.

## Speed and storage

The language tower runs BF16 on CPU and the ViT runs FP16 on the RTX 3060 GPU. Six GiB of VRAM cannot safely hold the BF16 text weights together with long-sequence attention workspaces and KV state. Video decoding remains on CPU to obtain FFmpeg-exported original motion vectors.

| Metric | Baseline | Full-on | Ratio |
|---|---:|---:|---:|
| Mean language prefill per question | 65.44 s | 32.09 s | **2.04x** |
| Mean ViT per P picture | 36.19 ms | 30.38 ms | **1.19x** |
| Visual KV storage | dense BF16 | predictive KV | **3.46x compression** |

These are isolated model-stage timings, not end-to-end TTFT. Video decode, preprocessing, model loading, KV encoding/reconstruction, and complete generation are not combined into one timing boundary.

Mean codec-motion dynamic ratio is **82.5%**, higher than 74.5% in the old synthetic run. Original GOP structure and accumulated motion over each sampling gap leave fewer ViT regions skippable, reducing ViT speedup from 1.22x to 1.19x. GOP anchors must use 100% language refresh, so the measured mean visual refresh ratio is 35.5%, rather than the nominal 25% used by ordinary P pictures. Partial language prefill still reaches 2.04x overall, while all-anchor videos receive little or no Stage-2/Stage-3 cross-frame benefit.

## Comparison with the historical synthetic run

| Protocol | Synthetic fixed `I+7P` | Original GOP, about 2 fps |
|---|---:|---:|
| Total input frames | 240 | 632 |
| Baseline accuracy | 66.7% | 70.0% |
| Full-on accuracy | 66.7% | 66.7% |
| Net drop | 0.0pp | -3.33pp |
| Answer agreement | 80.0% | 90.0% |
| Mean first-token KL | 0.03599 | 0.02995 |
| Language prefill speedup | 1.90x | 2.04x |
| ViT speedup | 1.22x | 1.19x |
| Visual KV compression | 3.44x | 3.46x |

The baseline inputs differ, so the baseline change from 66.7% to 70.0% is not an intrinsic model improvement. The original-GOP result should replace the synthetic result as the current video-protocol conclusion; the synthetic result remains only a historical interface probe.

## Scope of the evidence

This shard establishes that the complete three-stage path runs on original GOPs, variable input lengths, and up to 70 frames. It halves isolated CPU language-prefill time and reduces visual-KV storage to about 29%, at the cost of one net lost question out of 30.

It does **not** by itself prove that post-ViT token diff is superior to a codec-motion or VLCache-like selector. This run intentionally compares only Baseline against Full-on, so it cannot attribute the lost question to ViT reuse, ViT-delta partial prefill, or predictive KV. A paper-level differentiation claim still requires an equal-budget selector comparison on this exact original-GOP input: post-ViT delta versus codec motion at the same Top-25% refresh budget.
