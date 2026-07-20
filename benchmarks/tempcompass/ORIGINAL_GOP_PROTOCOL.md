# Original-GOP 2 fps protocol

This protocol supersedes the synthetic eight-frame `I+7P` input for the new
comparison. Historical outputs remain unchanged and retain their old meaning.

## Sampling

- Decode the original compressed video sequentially with FFmpeg/PyAV motion
  vector export enabled. Do not transcode or construct a derived GOP.
- The 0.5-second minimum interval applies to every frame sent to the VLM. An
  eligible original I picture is selected as a new GOP anchor and resets
  recursive ViT and predictive-KV reference state.
- Within a GOP, select the first actual P picture whose presentation timestamp
  is at least 0.5 seconds after the previous selected picture. Repeat until the
  next I picture. B pictures are decoded but are not VLM inputs.
- The resulting rate is at most approximately 2 fps. It may be lower when the
  source has no eligible reference picture. If a short GOP's I picture falls
  inside the 0.5-second exclusion interval, it is decoded but not sent to the
  VLM; the first later eligible P picture in that GOP becomes a conservative
  full-compute, dense-KV anchor.
- Motion activity for a selected P picture is the patchwise maximum over all
  intervening P-picture motion-vector records since the preceding selected
  input. Any missing P-picture MV record causes a conservative full-ViT refresh.

## Baseline and full-on contract

Baseline and full-on receive exactly the same variable-length selected frame
sequence. Baseline runs full ViT, full language prefill, and dense BF16 KV.
Full-on uses the fixed CodecCompass configuration (2 px MV threshold, recursive
blocks 0--30 plus full block 31, post-ViT-delta Top-25% language refresh, and
Top-75% INT4 residual/Bottom-25% reuse predictive KV). Every I picture is fully
refreshed and stored as a dense BF16 anchor.

The text tower remains BF16 on CPU because the 6 GiB RTX 3060 cannot hold its
weights plus long-sequence attention workspaces and KV state. The ViT remains
FP16 on CUDA. This device split must be reported with timing results.
