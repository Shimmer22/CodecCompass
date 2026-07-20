# Delta-guided partial prefill

This experiment adds a third CodecCompass stage between optimized ViT reuse and
Memory Reduce. It reuses the previous frame's layer-wise visual hidden/K/V
states, recomputes selected visual tokens, and always recomputes text tokens.
Text queries attend to the full mixed K/V grid in original causal order.

Run the fast model-independent tests:

```powershell
E:\anaconda\envs\cnn_vit\python.exe experiments\delta_prefill_reuse\test_partial_prefill_core.py
```

Run the 1728-patch probe from the repository root:

```powershell
E:\anaconda\envs\cnn_vit\python.exe experiments\delta_prefill_reuse\run_probe.py `
  --clip E:\experiments\codecsight\outputs\ipppp_clips\01_applyeyemakeup_f10_ipppp.mp4 `
  --policies reuse,delta25,delta50,random25,motion25,oracle25
```

The active cache is intentionally BF16 and contains only the preceding frame.
Memory Reduce remains responsible for older persistent visual K/V. This keeps
partial-prefill error separate from recursive residual-quantization error.

Run the integrated Full/two-stage/three-stage A/B:

```powershell
E:\anaconda\envs\cnn_vit\python.exe experiments\delta_prefill_reuse\run_three_stage_end_to_end.py `
  --clips E:\experiments\codecsight\outputs\ipppp_clips `
  --max-clips 2
```

See [report.md](report.md) for the early two-clip findings and
[the consolidated stage report](../../docs/codec_guided_partial_prefill_report.md)
for the integrated measurements and limitations.
