# CodecCompass TempCompass benchmark plan

## Goal

Measure the quality and isolated stage performance of full Qwen2.5-VL-3B
against the complete CodecCompass pipeline on a temporal video benchmark. The
formal first pass compares Baseline with Full-on only; selector ablations are
reported separately.

## Dataset and shard

- Dataset: TempCompass multiple-choice tasks.
- Main deterministic manifest: 120 questions, balanced across action,
  attribute change, direction, order, and speed.
- Formal first shard: indices 0--29, six questions per dimension.
- No subtitles or audio.

## Current video protocol

The current protocol is defined in `ORIGINAL_GOP_PROTOCOL.md`:

- decode the original bitstream without transcoding;
- retain real picture types, timestamps, and exported motion vectors;
- send eligible real I/P pictures at no more than about 2 fps;
- accumulate intervening P-picture motion activity;
- reset reuse at GOP anchors.

The historical synthetic fixed-eight-frame `I+7P` run remains in the repository
as an interface probe, not as the current video conclusion.

## Compared paths

Baseline uses full ViT, ordinary full language prefill, and dense BF16 KV.

Full-on uses:

1. context-preserving recursive ViT reuse with a 2 px codec-motion threshold,
   blocks 0--30 reused selectively, and block 31 fully refreshed;
2. post-ViT-delta language partial prefill;
3. post-ViT-delta predictive KV storage with Top-75% INT4 residuals and
   Bottom-25% reference reuse.

New runs use the adaptive Stage-2 selector in `ADAPTIVE_PREFILL.md`. Historical
Top-25% runs are reproducible with `--refresh-policy fixed`.

## Validity requirements

- Baseline and Full-on receive identical frames, ordering, question, and options.
- All visual slots remain readable context; unrefreshed tokens are not dropped.
- Reused hidden states receive target-position M-RoPE rather than copied
  already-rotated keys.
- A 100% refresh gate must match ordinary full prefill on the same ViT-reuse
  visual inputs within numerical tolerance.
- I/GOP anchors and missing motion information conservatively trigger full
  refresh and are included in metrics.

## Metrics

Primary quality metrics are accuracy, absolute percentage-point change, answer
agreement, baseline-correct retention, per-dimension accuracy, first-token KL,
and correct-label log-probability change.

Diagnostics include sampled frames, effective fps, anchor ratio, motion dynamic
ratio, realized language refresh ratio, ViT and language stage timings, and
visual-KV storage compression. Stage timings are not reported as end-to-end TTFT.

## Artifact boundary

All benchmark-specific manifests, code, tests, formal outputs, and reports live
under `benchmarks/tempcompass/`. Downloaded videos, annotations, and derived
frames are reproducible local data and are excluded from Git.
