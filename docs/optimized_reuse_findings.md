# Block31 复用的瓶颈优化与理论上界

## 1. 为什么理论上应当加速

Block31 方案在前 31 个 ViT block 中只更新动态 patch，静态位置直接复用上一帧 hidden 和 K/V；最后一个 block 对全部 patch 做一次 full attention 和 MLP。

Qwen2.5-VL 的 ViT 主要计算来自 QKV 投影、attention 输出投影和 MLP。这些操作原本对全部 patch 执行，复用后只对动态 patch 执行。因此忽略缓存搬运和 kernel 固定开销时，前 31 层的主要计算近似随动态率缩小，只有最后一层保持完整。

四视频链的平均动态率为 47.0%。按照真实网络维度和每层 attention 范围计算：

- 完整 32 层 Transformer：约 0.107 TMAC/帧；
- Block31 复用：平均约为完整计算的 48.7%；
- 汇总算术上界：约 **2.05×**。

这个上界只计算矩阵乘加，不包含 K/V 与 hidden cache 的读写、索引、kernel 启动、patch merger 和 GPU 利用率损失，因此不可能直接等同于墙钟加速。

## 2. 原型的真正瓶颈

旧正确性原型在每个 window 内分别执行一次 SDPA。单帧共有 6 个不等长 window，所以一个 window-attention 层最多产生 6 次 attention 调用；31 个复用层还会反复执行 `nonzero`、RoPE 索引、K/V clone 和输出 scatter。

旧原型平均延迟为 81.27 ms，而完整 ViT trunk 为 41.26 ms。它慢的根源是算子组织方式，并不是复用后的矩阵乘加更多。

## 3. 本次优化

### 3.1 一层只调用一次 attention

把当前层的全部动态 Q 拼成一条序列，并构造块对角 attention mask：

- 每个动态 Q 仍只能读取自己所在 window 的 K/V；
- 不同 window 之间由 mask 隔离，语义与原实现一致；
- 每层由最多 6 次 SDPA 降为 1 次 SDPA；
- full-attention 层直接让全部动态 Q 读取完整 K/V，不需要 mask。

当前 mask 在物理上仍是 dense 的，会计算一部分随后被屏蔽的 QK。对 216 patch 输入而言，线性投影和 MLP 远大于 attention，这个交换仍然划算。更完善的 packed variable-length kernel 可以消除这些无效 QK。

### 3.2 每帧只生成一次动态索引

动态位置、对应的 RoPE 位置编码和 window mask 在一帧内不会随层改变，因此移出 31 层循环，只计算一次。更新 K/V 和 hidden 时使用 `index_copy`，避免每层重新扫描布尔 mask。

### 3.3 直接产出下一帧缓存

每个 partial block 直接返回“当前动态 K/V + 上一帧静态 K/V”的混合缓存，供下一 P 帧使用，不在下一帧开始时重新投影完整 K/V。

## 4. 四视频实测结果

设备为 RTX 3060 Laptop GPU。共测试四条 `I + P1 + P2 + P3 + P4` 链，即 16 个 P 帧。计时从 patch embedding 之后开始，包含 32 个 ViT block 和 patch merger，不包含视频解码与 LLM。

| 方法 | 平均延迟 | 相对完整 ViT |
|---|---:|---:|
| 完整 ViT | 40.68 ms | 1.00× |
| CodecSight compact | 37.90 ms | 1.07× |
| 旧 Block31 原型 | 81.27 ms | 0.51× |
| 优化 Block31 | **33.74 ms** | **1.206×** |

优化后的 Block31 比旧原型快约 2.41 倍，也比当前 CodecSight 路径快约 12%。峰值显存为 1.52 GiB。

优化输出与旧逐窗口正确性原型的平均余弦相似度为 0.99993。差异来自 FP16 下 SDPA kernel 和归约顺序变化，不是 attention 可见范围发生变化。

按动态率分组：

| 平均动态率 | 样本数 | 实测加速 | 算术上界 |
|---:|---:|---:|---:|
| 15.4% | 6 | 1.21× | 5.51× |
| 33.3% | 3 | 1.25× | 2.82× |
| 64.2% | 3 | 1.24× | 1.53× |
| 91.7% | 4 | 1.14× | 1.09× |

高动态率下实测偶尔高于单纯 MAC 上界，是因为新的单-launch window attention 本身也比原生多-window 调度更高效；它同时优化了 kernel 组织，而不只是减少计算量。动态率为 100% 的样本仍有约 1.03×，印证了这一点。

## 5. 序列长度与可兑现上界

为判断是否值得实现专用 kernel，将同一对帧扩展为不同 token 长度。该实验保持动态率为 13%，仅用于算子缩放，不代表四个有依赖关系的 P 帧可以并行计算。

| patch 数 | 完整 ViT | 优化 Block31 | 实测加速 | 算术上界 |
|---:|---:|---:|---:|---:|
| 216 | 40.48 ms | 31.21 ms | **1.30×** | 6.34× |
| 432 | 62.28 ms | 32.47 ms | **1.92×** | 6.31× |
| 864 | 111.28 ms | 34.22 ms | **3.25×** | 6.24× |
| 1728 | 202.27 ms | 47.69 ms | **4.24×** | 6.12× |

峰值显存为 2.38 GiB，未接近 6 GiB 上限。

完整 ViT 延迟随序列快速增长，而复用路径在 216→864 patch 之间只从 31.2 ms 增加到 34.2 ms。这说明低动态率时，大部分新增线性投影和 MLP 确实被跳过。到 1728 patch 后，dense block mask 和最后一次完整 full attention 开始明显增长。

## 6. 是否值得继续深挖

结论取决于目标输入规模。

### 只处理 224×224、216 patch 的单路在线视频

值得保留当前优化，但不建议立刻投入很重的自定义 kernel 工程。当前已经获得约 1.2–1.3×；单帧延迟中存在约 30 ms 级的固定底座，FlashAttention varlen 或 Triton 还能改善，但很难在这一规模直接兑现 2× 理论平均上界。

更适合先做的工作是：

1. 将 single-launch 实现接入正式链式质量实验；
2. 增加高动态率回退和周期性完整刷新；
3. 用 CUDA Profiler 确认 QKV/MLP、cache copy 和 SDPA 的精确占比；
4. 检查多次重复运行和不同 GPU 上的稳定性。

### 更高分辨率、更多视觉 token 或多路视频

值得深挖。864 patch 已达到 3.25×，1728 patch 达到 4.24×，距离约 6.1× 的算术上界仍有空间。此时实现 packed variable-length attention 的收益更明确：

- Q 只存放动态 patch；
- K/V 保持完整缓存；
- 每个 window 分别维护 Q 和 K/V 的累计长度；
- 所有 window 一次 kernel 完成；
- 不构造 dense 块对角 mask；
- 输出直接写回动态 hidden。

需要特别区分：连续 P 帧存在时间依赖，不能简单把 P1–P4 当成一个并行 batch。缩放收益可直接对应更高空间分辨率、多路独立视频，或者本来就联合处理多帧的视觉编码器；不能无条件解释为单路链式吞吐。

## 7. 阶段判断

**理论复用确实有加速，而且旧原型的负收益已经被证明主要是实现瓶颈。** 单帧 216 patch 的优化后实际收益约为 1.21×，属于有价值但不巨大的改进；长序列下已经达到 3.25–4.24×，说明如果目标系统包含高分辨率、多帧联合 ViT 或多路流，专用 packed kernel 很值得继续投入。

对应脚本与数据：

- `scripts/benchmark_optimized_reuse.py`：四视频链实测；
- `scripts/benchmark_optimized_scaling.py`：序列缩放；
- `outputs/optimized_reuse.json`：逐帧结果；
- `outputs/optimized_reuse_scaling.json`：216–1728 patch 结果。
