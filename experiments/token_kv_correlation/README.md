# Full-token change → LLM KV change exploratory probe

This isolated experiment asks whether the full-output ViT token difference
between adjacent frames predicts the language tower's per-token K/V difference.
It keeps all code, raw results, figures, and the report in this directory.

## Hypotheses

1. Same-position full ViT token change is more correlated with LLM visual-KV
   change than raw codec motion magnitude.
2. Codec-dynamic tokens have larger average KV changes than codec-static tokens,
   but the two groups overlap substantially.
3. Correlation varies by LLM depth because later K/V includes more prompt and
   global-context mixing.

All frames use a stable `6×9` visual-token grid and identical canonical
single-frame M-RoPE positions. This isolates content change from time-position
rotation. The probe measures correlation; it does not claim causality.

## Run

```powershell
E:\anaconda\envs\cnn_vit\python.exe run_probe.py
E:\anaconda\envs\cnn_vit\python.exe plot_results.py
E:\anaconda\envs\cnn_vit\python.exe test_metrics.py
E:\anaconda\envs\cnn_vit\python.exe run_memory_policy.py
E:\anaconda\envs\cnn_vit\python.exe plot_memory_policy.py
E:\anaconda\envs\cnn_vit\python.exe test_memory_policy.py
E:\anaconda\envs\cnn_vit\python.exe run_combined_end_to_end.py
E:\anaconda\envs\cnn_vit\python.exe plot_combined_end_to_end.py
```

The default run processes all four existing strict `I+4P` clips. Raw results
are written under `outputs/`, figures under `figures/`, and the interpretation
under `report.md`.

The follow-up mixed-precision storage experiment is documented in
`memory_policy_report.md`. It evaluates ViT-ranked INT8/INT4/INT2 residuals and
previous-frame reuse with recursive reconstruction and real one-step cache reads.

The final two-module A/B is documented in `combined_end_to_end_report.md`. It
combines optimized recursive Block31 full output with the Top-75% INT4 / Bottom-25%
reuse memory policy and reports model-pipeline latency, output KL, forced-choice
accuracy, persistent KV bytes, and active ViT cache overhead.
