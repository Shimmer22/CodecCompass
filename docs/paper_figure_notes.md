# 论文配图建议

本轮保留两张图，避免把方法、误差和性能全部塞入一张大图。

## Figure 1：方法主图

`method_overview.pdf` 用于方法章节。阅读顺序为：当前 P 帧 → 编码器运动热力 → CodecSight 与本文方法两条分支。

上分支突出 CodecSight 的不足：静态 token 在进入 ViT 前被删除，因此 full attention 也只能在剩余动态 token 内进行，静态上下文无法恢复。

下分支突出本文方法：前 31 层只重算动态 Q，同时读取完整的动态/缓存 K/V；block 31 对全部 token 做 full attention，最后向 LLM 输出完整刷新后的视觉 token。

建议图注：

> Comparison between CodecSight-style token dropping and recursive hidden/KV reuse. CodecSight removes static tokens before the ViT, whereas our method retains them as cached context, recomputes only motion-selected queries in blocks 0–30, and performs a full-token refresh at block 31.

## Figure 2：实验结果图

`result_summary.pdf` 适合放在实验章节，由三个小图组成：

1. 单步 oracle 与递归缓存的差距，解释四个连续 P 帧中的误差传播；
2. 本文方法与 CodecSight 的动态 token 保真度；
3. 216–1728 patch 下的实际 ViT 加速和理论 MAC 上界。

建议图注：

> Quality and vision-only speed results. Recursive cache reuse introduces a small additional drift relative to the one-step oracle, while preserving dynamic-token features substantially better than CodecSight. The measured speedup increases from 1.30× to 4.24× as the visual sequence grows from 216 to 1728 patches.

PNG 用于快速预览，PDF 为矢量格式，适合论文排版和后续在 Illustrator/Inkscape 中调整。
