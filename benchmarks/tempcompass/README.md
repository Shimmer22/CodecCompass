# TempCompass benchmark

This directory is the self-contained quality benchmark for comparing the full
Qwen2.5-VL-3B baseline with the complete CodecCompass pipeline. See
[`PLAN.md`](PLAN.md) for the validity contract and fixed configuration.

The current original-bitstream, variable-frame experiment is specified in
[`ORIGINAL_GOP_PROTOCOL.md`](ORIGINAL_GOP_PROTOCOL.md). It replaces synthetic
`I+7P` construction for new runs without changing historical result files.

New runs use the adaptive post-ViT-delta selector documented in
[`ADAPTIVE_PREFILL.md`](ADAPTIVE_PREFILL.md). Pass `--refresh-policy fixed` to
reproduce historical fixed-ratio runs.

All commands run from the `CodecCompass` repository root with the `cnn_vit`
environment.

```powershell
E:\anaconda\envs\cnn_vit\python.exe benchmarks\tempcompass\scripts\prepare_data.py
```

Generated data, manifests, logs, outputs, and reports remain under this
directory. Model weights continue to use the existing Hugging Face cache.
