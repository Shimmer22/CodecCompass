# 大图片下的 CodecCompass 整体系实测

## 实验从算子扩展到真实空间网格

此前的 1728-patch 结果通过重复时间维输入观察算子缩放，证明 partial-query ViT 在序列变长后能够从 1.30× 提升到 4.24×。这类实验控制了动态比例，适合研究 kernel 和理论计算量，却没有让语言塔真正接收更多视觉 token。本次实验改为真实空间扩图：同一条 `01_applyeyemakeup_f10_ipppp` 严格 I+4P 视频分别使用 `[1,12,18]` 和 `[1,36,48]` 的 Qwen 视觉网格。ViT patch 从 216 增至 1728，patch merge 后的语言视觉 token 从 54 增至 432，ViT acceleration、LLM prefill 和 Memory Reduce 因而同时面对 8 倍视觉序列。

两档实验都使用当前系统配置。ViT 采用 recursive Block31 full refresh，静态位置复用上一帧缓存；Memory Reduce 按跨帧 ViT token 差分排序，Top-75% residual 使用 INT4，Bottom-25% 直接复用。速度范围包含 ViT trunk、CPU LLM prefill、KV 编码和一次 cache-read decode，不包含视频解码与图像预处理。大图档完整处理 1 个五帧 GOP 和 4 个 P-frame，没有用单帧或单算子结果代替整体系测量。

## 高分辨率接口暴露了两个固定尺寸假设

第一次运行在模型加载后发现默认 clip 目录为空。原因是派生 MP4 没有纳入 Git，CodecCompass 迁移后不能再依赖旧目录。联合脚本现在会在加载模型前检查输入目录，没有视频时直接报告路径错误，本次运行显式使用已有的严格 I+4P clips。

第二个问题出现在 ViT 与语言 prompt 的交界处。高分辨率 ViT 已经输出 432 个视觉 token，`make_prompt_inputs()` 仍按 224×224 固定预算生成 54 个 image placeholder，导致 LLM 输入无法对齐。修复后，视觉塔和 prompt processor 共用相同的 `min_pixels`、`max_pixels`，脚本同时把 `grid_thw`、ViT patch 数和语言视觉 token 数写入结果。这个问题说明，大图片支持不能只修改视觉前端；token placeholder、M-RoPE 坐标和语言 KV 提取必须使用同一空间网格。

## 1728 patch 让 ViT 加速兑现，但没有消除 prefill 瓶颈

| 指标 | 216 patch | 1728 patch |
|---|---:|---:|
| 语言视觉 token/帧 | 54 | 432 |
| 平均动态比例 | 15.74% | 9.38% |
| Full ViT | 37.55 ms | 186.09 ms |
| Reuse ViT | 30.99 ms | 44.17 ms |
| **ViT 实测加速** | **1.21×** | **4.21×** |
| Full 模型流水线 | 4,853.23 ms | 23,186.23 ms |
| Combined 模型流水线 | 4,834.50 ms | 23,085.58 ms |
| **模型流水线加速** | **1.0039×** | **1.0044×** |

真实空间扩图的 ViT 加速为 4.21×，与旧受控算子实验的 4.24× 几乎一致。这证明此前的增长趋势能够迁移到真正更密的空间 token 网格，并非只由时间维重复造成。真实视频在 1728 patch 下只有 9.38% 动态位置，对应的一阶 MAC 上限为 10.24×；旧受控实验保持 12.96% 动态比例，上限为 6.12×。实测与理论仍有较大距离，剩余损失来自 dense Boolean mask、完整 Block31 refresh、cache copy、merger 和 kernel 固定开销。

整条流水线没有获得同等幅度的提升。1728 patch 下，CPU LLM prefill 平均约为 22.6 秒，而 Full ViT 只有 186 ms。ViT 即使节省约 142 ms，也只占总时间的 0.6%左右；KV 编码另需约 47.9 ms，最终把端到端结果限制在 1.0044×。这不是 ViT acceleration 在大图下失效，而是完整 token 网格把计算压力移动到了语言塔。在当前 CPU prefill 配置下，继续优化 ViT kernel 很难显著改变端到端延迟。

## Memory Reduce 的绝对收益随图片规模线性扩大

| 指标（单个五帧 GOP） | 216 patch | 1728 patch |
|---|---:|---:|
| Dense BF16 视觉 KV | 9.49 MiB | 75.94 MiB |
| 分级压缩视觉 KV | 3.34 MiB | 26.58 MiB |
| 压缩比 | 2.84× | 2.86× |
| 持久化节省 | 6.15 MiB | 49.35 MiB |
| ViT 活跃运行缓存 | 51.15 MiB | 409.22 MiB |

固定 Top-75% INT4、Bottom-25% 复用时，压缩倍数不会因为图片变大而显著变化；2.84× 和 2.86× 的小差异来自元数据与分组开销。绝对容量则近似按视觉 token 数线性增长：单个五帧 GOP 从节省 6.15 MiB 增至 49.35 MiB。活跃 ViT 缓存同样扩大到 409.22 MiB，按每新增历史帧的持久化节省计算，约 41.5 帧后可覆盖一个活跃流的固定运行缓存。这与低分辨率约 41.6 帧的 break-even 基本一致。

## 输出分布在大图下仍保持稳定

1728-patch Combined 对 Full 的第二 token 平均 KL 为 0.001256，216-patch 同视频为 0.001103，两者处于同一量级。单独隔离 Memory Reduce 后，大图平均增量 KL 为 0.000297，低于 216-patch 的 0.000722；4 个 P-frame 的 forced-choice 均与 Full 一致，Full 与 Combined 也都回答正确。当前结果没有显示分辨率提高会放大 Memory Reduce 误差。

质量结论仍受样本规模限制。这里只验证了一条视频、一个二选一问题和第二 token 分布，不能代表长生成或标准 VideoQA。动态比例从 15.74% 降到 9.38% 也说明 MV rasterization 会随网格改变，更多视频中未必出现同样趋势。

## 当前判断：大图强化容量价值，速度价值需要语言塔配合

这次实测支持“大图片更适合 ViT acceleration”这一判断：在完全真实的 1728 空间 patch 上，ViT 加速从 1.21× 提升到 4.21×，并复现了旧算子实验的趋势。Memory Reduce 的压缩倍数保持稳定，绝对节省扩大 8 倍，因而在高分辨率长视频中更有价值。

整体系速度暂时没有同步改善。系统坚持输出完整 token 网格，LLM prefill 随分辨率增长，最终遮蔽了 ViT 节省。下一步不应只继续提高 ViT 上限，而应在 Block31 full 输出后增加语言侧 token merge/prune，或把 LLM prefill 迁移到 GPU 并测量真实 GPU attention。只有让第二阶段减少当前帧参与 prefill 的 token 数，4.21× 的视觉收益才可能转化为可见的端到端加速。

原始结果位于 `outputs/large_image/combined_1728.json`，汇总数据和图位于 `figures/large_image/`。
