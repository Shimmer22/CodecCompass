# CodecCompass

CodecCompass explores three codec/delta-guided components for efficient video multimodal
inference with `Qwen/Qwen2.5-VL-3B-Instruct`:

1. **ViT acceleration** uses H.264 motion information to skip redundant
   current-frame vision computation while keeping a complete token grid.
2. **Partial Prefill** reuses the preceding frame's layer-wise visual hidden/K/V
   and recomputes ViT-delta-selected visual tokens plus all text tokens. This
   stage is currently an isolated correctness and performance prototype.
3. **Memory Reduce** predictively encodes the language tower's visual KV cache.
   Codec structure supplies GOP/reference/refresh boundaries, while cross-frame
   ViT token change ranks which KV residuals receive storage precision.

The central design keeps static regions as cached hidden/K/V context instead of
deleting them. Dynamic queries can still read a complete scene, while static
queries, attention outputs, and MLP updates are skipped until a full-attention
refresh point. In the current best policy, blocks 0–30 use partial-query reuse
and block 31 performs a full refresh.

This is an independent research prototype inspired by CodecSight/CoStream. It
does not contain or claim to reproduce the authors' unreleased implementation.

## Current findings

Experiments use an RTX 3060 Laptop GPU and a `12×18 = 216` patch grid.

- Four recursive P frames introduce a roughly `0.016–0.020` additional cosine
  gap relative to an oracle previous-frame cache; the gap does not grow
  monotonically over four steps.
- On dynamic visual tokens, recursive block-31 reuse remains substantially
  closer to full-frame ViT output than deleting static patches.
- A single-launch block-masked implementation reduces average ViT-trunk latency
  from `40.68 ms` to `33.74 ms`, a measured `1.206×` speedup over 16 P frames.
- At a controlled 13% dynamic ratio, measured speedup grows from `1.30×` at 216
  patches to `4.24×` at 1728 patches. The transformer-MAC upper bound is about
  `6.1×` at that ratio.
- Retaining all post-refresh visual tokens gives substantially better end-to-end
  VLM fidelity than CodecSight-style token deletion, but it accelerates only the
  ViT and does not reduce LLM prefill tokens.
- ViT token change predicts per-token language-KV change with mean per-transition
  Spearman correlation of `0.778–0.905`, substantially above codec motion's
  `0.227–0.294`.
- The current Memory Reduce capacity policy stores the highest-change 75% of KV
  residuals as packed INT4 and reuses the previous frame for the lowest-change
  25%. It compresses persistent visual KV by `2.84×` (`64.8%` fewer bytes).
- With the upstream visual output held fixed, Memory Reduce adds `0.000634` mean
  second-token KL and preserves Top-1 on all 16 measured P frames.
- On two real 1728-patch `I+4P` chains, refreshing the top 25% of visual tokens
  by ViT delta reduces CPU language prefill from 22.87 s to 7.20 s (`3.18×`).
  Mean second-token KL is `0.000164`, with first/second-token Top-1 and forced
  choice preserved on all eight measured P frames. This remains a small probe,
  not a standard VideoQA quality result.
- In the integrated Full/two-stage/three-stage A/B, the three-stage model
  pipeline runs in 7.75 s versus 22.94 s for Full (`2.96×`) and 22.86 s for the
  current two-stage path (`2.95×`). Partial-prefill incremental second-token KL
  is `0.000164`; total three-stage KL is `0.002690`, including upstream ViT and
  Memory Reduce error.

See [the optimized reuse report](docs/optimized_reuse_findings.md) and
[the consolidated ViT report](docs/codec_guided_vit_reuse_report.md) for the
first component. See [the Memory Reduce report](docs/codec_guided_memory_reduce_report.md)
for the persistent-memory component. See
[the partial-prefill report](docs/codec_guided_partial_prefill_report.md) for
the third-stage design, integrated measurements, and experimental limitations.

## Repository layout

```text
CodecCompass/
├── scripts/    # quality probes, chain experiments, benchmarks, plotting
├── tests/      # model-independent Memory Reduce correctness tests
├── experiments/# isolated exploratory experiments and their reports
├── docs/       # design notes and measured findings
├── figures/    # generated paper-style figures
├── outputs/    # small committed JSON measurements
├── data/       # data placement instructions; datasets are not committed
└── AGENTS.md   # repository-specific experimentation instructions
```

## Environment

The measurements in this repository were produced with:

- Python 3.10;
- PyTorch 2.6.0 + CUDA 12.4;
- Transformers 4.57.6;
- FFmpeg with H.264 motion-vector export support;
- locally cached `Qwen/Qwen2.5-VL-3B-Instruct` weights.

Install the Python dependencies with:

```powershell
python -m pip install -r requirements.txt
```

On the original Windows experiment machine, the preferred interpreter is:

```powershell
E:\anaconda\envs\cnn_vit\python.exe
```

The scripts request Hugging Face files with `local_files_only=True`. Download or
cache the model separately before running in offline mode.

## Data

The default experiments expect the UCF101 sample videos at the sibling path:

```text
../Codec/data/generalization_videos/ucf101_test10/
```

The dataset and derived `I + P1 + P2 + P3 + P4` clips are intentionally excluded
from Git. See [data/README.md](data/README.md) for filenames and overrides.

## Reproduce the main experiments

All commands below run from the repository root.

Four-P-frame cache drift and the original correctness prototype:

```powershell
python scripts/probe_chain_reuse.py
```

Optimized single-launch reuse on four video chains:

```powershell
python scripts/benchmark_optimized_reuse.py
```

Operator scaling from 216 to 1728 patches:

```powershell
python scripts/benchmark_optimized_scaling.py
```

End-to-end forced-choice VLM comparison, capped at four images:

```powershell
python scripts/run_end_to_end_ab.py --max-samples 4
```

Model-independent Memory Reduce correctness tests:

```powershell
python tests/test_memory_reduce_core.py
```

Real-Qwen visual-KV compression baseline:

```powershell
python scripts/probe_llm_kv_compression.py --max-clips 1
```

Delta-guided language partial-prefill probe:

```powershell
python experiments/token_kv_correlation/run_combined_end_to_end.py --max-clips 1
python experiments/delta_prefill_reuse/test_partial_prefill_core.py
python experiments/delta_prefill_reuse/run_probe.py
python experiments/delta_prefill_reuse/run_three_stage_end_to_end.py
```

The exploratory `experiments/token_kv_correlation/` folder contains the
ViT-to-KV ranking probe, mixed-precision policy comparison, combined end-to-end
probe, reports, and plotting scripts. The token-level correlation JSON is a
large generated artifact and is intentionally not committed; run `run_probe.py`
to regenerate it.

Generate the committed figures from the JSON outputs:

```powershell
python scripts/plot_paper_figures.py
```

## Scope and caveats

- Timing starts after patch embedding and includes 32 ViT blocks plus the patch
  merger. Decode, preprocessing, motion-mask generation, and LLM time are not
  included unless a document explicitly says otherwise.
- The 432–1728 patch experiment is an operator-scaling probe. Repeated temporal
  inputs are not equivalent to parallel execution of causally dependent P frames.
- The current single-launch implementation uses a dense Boolean block mask.
  Packed variable-length attention is the next kernel-level optimization target.
- Motion magnitude is not semantic importance. A high-quality system still
  needs refresh policies and protection for static but task-relevant evidence.

## License

No license has been selected yet. Until one is added, normal copyright rules
apply to this repository.
