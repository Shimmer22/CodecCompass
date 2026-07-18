# 从 full attention 出发的跨帧 K/V 与中间状态复用

## 1. 这条路线是否值得继续

值得，而且本轮结果比直接删除 token 乐观得多。

CodecSight 把静态 patch 完全移出 ViT，因此动态 token 在 attention 时也失去了静态背景。新的方案保留上一帧静态 token 的逐层状态和 K/V，只重新计算 MV 标记的动态 token。这样，动态 query 仍可读取完整空间上下文，但静态区域不再重复执行 query、attention 输出投影和 MLP。

在同一个 P 帧、只保留 13% 动态 patch 组时：

| 方法 | 最终动态组余弦相似度 | 平均相对 L2 |
|---|---:|---:|
| CodecSight 式直接删除 | 0.432 | 1.263 |
| 复制上一帧后完整计算 | 0.990 | 0.149 |
| 逐层静态状态/KV复用，只更新动态 token | **0.989** | **0.160** |

逐层复用几乎保留了“复制上一帧后完整计算”的质量，同时理论上只需更新 13% query。这说明上一轮质量上界不是只能靠完整 ViT 才能达到。

## 2. ViT 的 K/V 复用与 LLM KVC 有什么不同

LLM 自回归生成时，旧 token 不会因为新 token 到来而重新计算，所以 K/V cache 是模型定义的一部分。普通 ViT 是双向 attention：当前帧任何区域改变，都可能改变所有 token 的输出。因此跨帧复用属于近似计算，不是天然等价变换。

本轮采用的逐层规则是：

1. 动态位置使用当前帧 hidden state，重新生成 Q、K、V；
2. 静态位置使用上一帧同一层缓存的 K/V；
3. 动态 Q 仍对“动态当前 K/V + 静态缓存 K/V”的完整集合做 attention；
4. 静态位置本层输出直接复用上一帧缓存；
5. 下一层继续执行相同操作。

“Q 长度小于 KV 长度”是关键：例如画面有 216 个 patch、只有 28 个动态 patch时，attention 只产生 28 个 query 输出，但每个 query 仍能读取 216 个 K/V。

## 3. 围绕四个 full-attention 层的策略

Qwen2.5-VL-3B 的 32 层 ViT 中，第 7、15、23、31 层是 full attention，其余层是局部 window attention。

测试了三类策略：

- **仅 full-attention 层复用**：28 个 window 层完整计算，只在四个 full-attention 层更新动态 query；
- **前缀复用**：前若干层逐层复用，到第 7、15、23 或 31 个 full-attention 层后恢复全量计算；
- **全层复用**：32 层都只更新动态 token，静态状态逐层取自上一帧缓存。

### 最终表示质量与理想计算上限

| 动态比例 | 策略 | 余弦相似度 | 理想加速上限 |
|---:|---|---:|---:|
| 79.6% | 仅 full-attention 复用 | 0.996 | 1.03× |
|  | 全层复用 | 0.996 | 1.26× |
| 46.3% | 仅 full-attention 复用 | 0.985 | 1.07× |
|  | 前 23 层复用，之后全量 | 0.983 | 1.63× |
|  | 全层复用 | 0.981 | 2.16× |
| 13.0% | 仅 full-attention 复用 | 0.990 | 1.12× |
|  | 前 23 层复用，之后全量 | 0.988 | 2.67× |
|  | 全层复用 | **0.989** | **7.71×** |

“理想加速上限”只按需要更新的 token 和层数估计，尚未包含缓存读取、索引操作和 GPU kernel 利用率，因此不是实测速度。

一个有趣现象是误差没有在四个 full-attention 层中持续爆炸。在 13% 动态比例、全层复用时，动态 token 在四个 full-attention checkpoint 的余弦相似度分别约为 0.9994、0.9979、0.9943 和 0.9990。最后一层反而部分收敛。这说明 full attention 不只会传播误差，也可能用完整的静态 K/V 上下文重新校正动态表示。

## 4. 实际 GPU 原型

实现了一个可运行的 partial-query attention：静态 K/V 从上一帧缓存读取，动态位置重新计算 Q/K/V，并用 PyTorch SDPA 完成 `短 Q × 完整 KV` attention。

### 单时间步，216 patches

完整 ViT 约 42 ms。仅在四个 full-attention 层复用时约 44–45 ms；全层复用约 73–85 ms，均没有形成速度收益。原因是序列太短，clone、scatter 和 kernel 启动开销超过节省的矩阵计算。

### 八时间步，1728 patches

| 动态比例 | 方法 | 延迟 | 相对完整计算 |
|---:|---|---:|---:|
| 79.6% | 完整复制输入 | 201.43 ms | 1.00× |
|  | 仅 full-attention 复用 | 201.47 ms | 1.00× |
| 13.0% | 完整复制输入 | 199.71 ms | 1.00× |
|  | 仅 full-attention 复用 | 184.64 ms | **1.08×** |
|  | 全层复用，逐窗口 SDPA 原型 | 243.71 ms | **0.82×** |

全层复用变慢并不否定算法，因为当前实现对每个存在动态 query 的窗口单独发起一次 SDPA。28 个 window-attention 层由大量小 kernel 构成，Python 调度和低 occupancy 成为主开销。它证明的是：**只有状态复用策略还不够，必须同时设计 packed partial-query kernel。**

## 5. 下一步工程重点

最重要的算子需求是支持：

- Q 是压紧后的动态 token；
- K/V 包含当前动态 token 与上一帧静态缓存；
- Q 和 K/V 具有不同的 `cu_seqlens`；
- 多个 window 一次 packed launch，而不是 Python 循环；
- 输出直接 scatter 到动态位置，静态输出沿用缓存。

Qwen 当前的 FlashAttention 接口已经区分 `cu_seq_lens_q` 和 `cu_seq_lens_k`，因此模型接口层面可表达该操作；真正需要补的是动态 Q 到完整 KV window 的索引构造和 fused kernel 路径。后续可以优先用 FlashAttention varlen 验证，再考虑 TileLang/Triton 专用 kernel。

缓存成本也不能忽略。对单个 `12×18` 网格、FP16、32 层 Qwen ViT，完整上一帧的逐层 K/V 约 34 MiB，逐层 hidden state 约 17 MiB，合计约 51 MiB。若缓存多个参考帧或更高分辨率，需考虑只缓存静态位置、FP8/INT8 cache，或只在若干层设置复用锚点。

## 6. 当前判断

- **质量：乐观。** K/V 上下文复用把 13% 动态比例下的相似度从直接删除的 0.432 提高到约 0.989。
- **仅从 full attention 入手：容易实现但收益有限。** 因为只覆盖 4/32 层，本轮长序列最多实测 1.08×。
- **全层复用：最有潜力，但必须有专用 kernel。** 当前逐窗口 PyTorch 原型被调度开销反噬。
- **研究主线建议：** 不再把 padding 当主要候选，转向“MV 动态 query + 上一帧静态逐层 KV/hidden cache + packed varlen attention”。

原始数据见 `outputs/layer_reuse_probe.json`、`outputs/partial_reuse_benchmark.json` 和 `outputs/partial_reuse_benchmark_t8.json`。
