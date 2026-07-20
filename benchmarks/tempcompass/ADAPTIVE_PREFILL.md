# Adaptive post-ViT-delta partial prefill

New benchmark runs default to `--refresh-policy adaptive`. Historical fixed-ratio
results remain reproducible with `--refresh-policy fixed --refresh-ratio 0.25`.

For each reusable P picture, the selector sorts non-negative normalized
post-ViT token-delta scores and finds the smallest prefix covering 90% of total
score mass. A continuous magnitude gate moves the requested ratio from a 25%
floor toward that mass-derived ratio, capped at 75%:

```text
gate = 1 - exp(-mean_score / 0.25)
ratio = clamp(0.25 + gate * (mass_ratio - 0.25), 0.25, 0.75)
```

This gate prevents uniformly tiny numerical noise from requesting most tokens.
Every spatial token also tracks consecutive reuse age. A token reused for eight
frames is force-refreshed on the next frame; this correctness override may take
the realized ratio above 75%. Full anchors always refresh 100% and reset age.

Defaults are exposed as command-line options:

- `--target-score-mass 0.90`
- `--refresh-min-ratio 0.25`
- `--refresh-max-ratio 0.75`
- `--delta-magnitude-scale 0.25`
- `--max-reuse-age 8`

Each output record includes `selector_diagnostics` with per-frame magnitude,
effective support, mass-required ratio, base and realized refresh ratios,
realized score mass, stale-token overrides, and reuse ages.
