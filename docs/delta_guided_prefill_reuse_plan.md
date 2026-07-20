# 从 ViT token delta 到语言塔 partial prefill：CodecCompass 第三阶段方案

## 大 patch 已把瓶颈完整地推到语言塔

本轮先按现有联合脚本重跑一条严格 `I+P1+P2+P3+P4` 视频，输入使用真实的 `36×48=1728` ViT patch 网格。经过 Qwen2.5-VL 的 patch merge 后，每帧形成 432 个语言视觉 token。测试设备仍为 RTX 3060 Laptop GPU，ViT 在 CUDA 上运行，语言塔 prefill 在 CPU 上运行；计时不包含视频解码和图像预处理。

重跑结果与历史大图实验的结论一致。Full ViT 平均为 202.82 ms，当前 recursive Block31 reuse 为 50.15 ms，ViT 加速达到 4.04×。完整 Full 流水线平均为 24.40 s，其中 LLM prefill 为 23.79 s，占 97.49%。ViT 节省了 152.66 ms，Memory Reduce 编码又消耗 51.19 ms；在两条路径采用相同 prefill 成本时，净结构性节省约为 101.48 ms，对应 1.0042× 的流水线加速。

| 指标 | 历史 1728 patch | 2026-07-20 重跑 |
|---|---:|---:|
| Full ViT | 186.09 ms | 202.82 ms |
| Reuse ViT | 44.17 ms | 50.15 ms |
| ViT 加速 | 4.21× | 4.04× |
| Full LLM prefill | 22.60 s | 23.79 s |
| Full 流水线 | 23.19 s | 24.40 s |
| 归一化结构性加速 | 1.0044× | 1.0042× |

本次脚本给出的原始流水线加速是 1.022×，但这个数不能归因于现有方法。当前脚本对 Full 和 Reuse prefill 各计时一次，而且先运行全部 Full，再运行全部 Reuse。两条路径的 token 数完全相同，逐帧 prefill 差值却在 `-1036 ms` 到 `+127 ms` 之间波动。报告因此使用“相同 prefill 成本”的归一化结果，后续第三阶段 benchmark 需要把 Full 与 Partial 交错运行，并增加 warmup 和重复次数。

原始重跑结果保存在 `experiments/token_kv_correlation/outputs/large_image/combined_1728_rerun_20260720.json`。

## 三阶段系统的合适分工

CodecCompass 可以扩展为三阶段，但新增阶段不宜只是把静态视觉 token 从 prompt 中删除。当前 ViT 路径的优势在于保留完整视觉网格：变化区域可以读取静态背景，静态但与问题相关的物体也不会消失。直接 prune 虽然能缩短 prefill，却会重新引入此前 CodecSight compact 路径中的证据丢失问题。

更合适的结构是把现有 Memory Reduce 后移，形成下面的顺序：

1. **Codec-guided ViT reuse**：只更新运动区域，最后仍输出完整的视觉 token 网格，同时产生相邻帧 token delta。
2. **Delta-guided partial prefill**：保存上一帧语言塔逐层视觉 hidden/K/V，只重算高 delta 的视觉位置；图像之后的问题 token 始终重算，并读取“本帧更新 K/V + 上帧复用 K/V”组成的完整视觉上下文。
3. **Memory Reduce**：将本帧形成的视觉 K/V 编码为 Top-75% INT4 residual 与 Bottom-25% reuse，用于历史帧持久化、检索和后续 cache read。

这种 partial prefill 与 CacheBlend 的“复用大部分缓存、选择性重算少量 token”思路接近，但 CodecCompass 不需要在语言塔内部重新寻找候选位置。ViT token delta 已经是现成的跨模态先验，而且现有实验显示，它与逐层语言 KV change 的逐帧 Spearman 相关性为 0.778—0.905，明显高于 codec motion 的 0.227—0.294。CacheBlend 证明了选择性 KV 重算可以降低 TTFT；CodecCompass 的区别在于选择信号来自同一视频相邻帧的视觉表示，而不是 RAG 文本块。[CacheBlend 论文](https://arxiv.org/abs/2405.16444)

## partial prefill 如何保持完整上下文

当前大图 prompt 一共 469 个 token，其中图像前固定前缀 15 个、视觉 token 432 个、图像后问题与回答前缀 22 个。15-token 固定前缀可以采用普通 prefix cache。432 个视觉位置按 delta 选出 refresh 集合；其余位置复用上一帧同层 hidden、Key 和 Value。22 个图像后 token 每层都重新计算，因为最终答案正是通过这些 query 汇聚当前帧信息。

每一层先对 refresh 视觉位置和 22 个后缀位置生成 Q/K/V，再把新视觉 K/V scatter 回上一帧缓存。后缀 query 读取原始顺序下的完整 K/V，因此它看到的不是一条被删短的视觉序列，而是一张由新旧状态混合构成的完整图。MLP 也只对 refresh 视觉 token 和后缀 token 执行。下一层继续使用更新后的动态 hidden 与复用的静态 hidden。

Qwen2.5-VL 的 Key 已带 M-RoPE 位置旋转，复用必须满足两个条件：相邻帧采用相同的规范视觉坐标，token 仍回填到原位置。当前联合实验本来就为每帧使用相同单帧规范位置，具备这一前提。若以后把多个视频帧放入同一条带真实时间坐标的 prompt，需要先对 Key 逆旋转再重定位，不能直接复制缓存。

partial prefill 还需要一份短期活跃缓存。432 个视觉 token 的 36 层 BF16 hidden 约为 60.75 MiB，K/V 约为 15.19 MiB，合计约 75.94 MiB。它小于当前 409.22 MiB 的 ViT 活跃复用缓存。短期缓存应保持 BF16/FP16，并只保留上一帧；Memory Reduce 继续负责更老帧的压缩历史。若直接用递归量化后的历史 K/V 驱动下一帧 partial prefill，量化误差和选择性重算误差会耦合，不利于判断方法本身。

## token delta 应控制重算预算，而不是固定删除比例

固定 Top-K 可以作为第一轮 A/B，但最终策略更适合按 delta 能量自适应。普通 P-frame 选择覆盖主要 delta 能量的最小 token 集合，同时把 codec dynamic mask 并入强制 refresh 集合；全局 delta 突升、场景切换、GOP I-frame 或依赖链达到上限时回退 full prefill。这样能避免平静镜头浪费固定预算，也不会让剧烈变化帧仍强行复用 75%。

当前 9.375% 平均动态比例下，如果只重算同等数量的视觉 token，再加上 22 个问题后缀，重计算的重型线性投影与 MLP token 数约为完整 prefill 的 13.3%，对应约 7.5× 的算术上限。更保守的 Top-25% refresh 需要处理 108 个视觉 token，加上 22 个后缀后占 27.7%，上限约 3.6×。Top-50% 和 Top-75% 的相应上限约为 2.0× 和 1.35×。这些只是按 token 数估计的 projection/MLP 上限，不包含 gather/scatter、cache 搬运、稀疏小矩阵利用率和 attention mask 开销，不能当作实测延迟。

为了控制逐层误差，可以借用 ViT Block31 的经验，在少数语言层加入 full visual refresh。36 层全部 partial 是速度档；第 18 层做一次 full refresh 是平衡档；第 12、24 层各做一次 full refresh 是质量档。一次完整层只占 36 层模型的一小部分，可能比把所有层的 refresh 比例从 25% 提高到 50% 更划算。这个判断需要通过真实 KL 和生成质量验证。

## 下一轮实验应先回答质量，再投入 kernel

第一轮原型可以继续使用当前 CPU prefill 口径，比较 Full、直接复用、随机选择、codec motion 选择、ViT delta 选择和 oracle KV-delta 选择。ViT delta 分别测试 10%、25%、50%、75% refresh，并加入能量自适应策略。Oracle 不用于部署，只用来判断“selector 不准”还是“partial prefill 机制本身不成立”。

质量侧至少记录首 token 与第二 token KL、forced-choice 一致率、多 token 生成一致性和标准 VideoQA。速度侧应把 selector、cache gather/scatter、逐层 partial forward、Memory Reduce 编码和一次 decode 分开计时。Full 与 Partial 必须交错执行，CPU 绑定相同线程数并报告中位数。只有纯 Python partial forward 已经显示正收益，才值得继续实现 single-launch 或 packed kernel。

Token merge/prune 仍应保留为对照组。PruneVid 等工作说明时空 merge 与 query-aware prune 能显著缩短 VideoLLM 输入，但它改变了序列内容和长度；delta-guided partial prefill 的目标则是在原位置复用缓存，保持问题 token 可访问完整视觉 K/V。[PruneVid 论文](https://arxiv.org/abs/2412.16117)

## 当前判断

三阶段方案在结构上可行，而且新增阶段正好命中 1728 patch 下 97.49% 的 prefill 占比。推荐主线是 **ViT delta-guided partial prefill**，而不是直接做输入级 token pruning。现有 token delta 与语言 KV change 的相关性已经为 selector 提供了依据，432/469 的视觉 token 占比也给出了足够大的理论空间。

现在还不能宣称三阶段已经获得 3× 或更高端到端加速。最关键的不确定性是：选择性复用的逐层误差能否在 25% 左右 refresh 预算下保持生成质量，以及当前硬件能否高效执行小规模 gather—matmul—scatter。下一步应先实现逐层正确性原型和交错计时 benchmark；若 Top-25% delta refresh 在质量上成立，再进入 kernel 优化。
