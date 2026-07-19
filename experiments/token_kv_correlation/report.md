# Full ViT token 差分能否指导语言 KV 压缩？

## 1. 为什么做这个实验

现有 CodecSight 原型已经有两条相对独立的路线：前端减少 ViT 计算，后端把语言模型的视觉 KV cache 做跨帧预测压缩。本实验尝试建立两者之间的桥梁。

当 ViT 加速模块选择 **full 输出**时，每帧仍会输出固定 `6×9` 网格上的 54 个视觉 token。这样可以直接计算每个位置相对上一帧的 token 变化。问题是：这个变化能否预测同一位置在语言模型 36 层中的 Key/Value（KV）变化？如果可以，它就能作为第二阶段 KV 残差编码的预算信号。

这里的 KV cache 是语言模型为 attention 保存的逐层 Key 和 Value。实验比较的不是 token 与 KV 原始数值，而是二者各自相对上一帧的变化幅度。

## 2. 实验设计

- 模型：Qwen2.5-VL-3B-Instruct；
- 视频：现有四条严格 `I+P1+P2+P3+P4` 视频链；
- 样本：16 个相邻帧转换，共 864 个 token 位置观测；
- ViT：使用完整当前帧输出，不裁剪 token；
- KV：提取语言塔 36 层中视觉 token 对应的 K/V；
- 坐标：所有帧使用相同的单帧规范 M-RoPE 位置，避免把时间位置旋转误当成内容变化；
- 变化指标：当前向量与上一帧同位置向量的 L2 差，除以当前向量自身的 L2 范数；
- Codec 对照：H.264 MV 映射到 `6×9` token 网格后的运动幅度；
- 动静划分：主结果使用 2.0 像素阈值，同时保留 0.25、1.0 像素敏感性结果。

主要报告逐帧 Spearman 相关系数的均值。它衡量排序是否一致，比把所有视频直接混在一起算一个相关系数更不容易被视频间整体变化幅度误导。另用 Top-K overlap 检查 ViT 差分能否选中 KV 变化最大的 token。

## 3. 结果

### 3.1 ViT token 差分与 KV 差分高度相关

ViT 差分对 KV 差分的逐帧 Spearman 均值在 36 层中为 **0.778–0.905**。最佳点位于语言塔第 7 层，为 **0.905**；第 0、18、35 层分别为 **0.889、0.826、0.780**。

相关性随深度总体下降，但最深层仍保持较强关系。Key 与 Value 分开计算也有同样趋势，没有出现只有其中一半相关的情况。以池化观测为例，第 0 层 Key/Value 相关分别为 0.946/0.940，第 35 层仍为 0.854/0.867。

这条结果并不神秘：浅层 K/V 本来就是由视觉 token 经投影得到，因此强相关具有结构基础。真正有价值的是，这个关系经过多层 prompt 和上下文混合后仍没有消失。

### 3.2 ViT 差分比原始 MV 强得多

Codec motion 对逐层 KV 差分的逐帧 Spearman 只有 **0.227–0.294**。MV 能指出哪里在动，却不能精细描述深层模型表示改变了多少。

在每帧选择 KV 变化最大的 25% token 时：

- ViT 差分与真实 KV Top-25% 的重合率为 **68.3%–78.1%**；
- Codec motion 的跨层平均重合率为 **37.3%**；
- 随机选择的期望值只有 25%。

因此，ViT 差分已经是一个很强的可部署 oracle 替代信号；MV 适合提供先验，但不应继续承担整数 token 搬移或单独分配 KV 预算的职责。

### 3.3 动态 token 平均变化更大，但二分类不够

在 2.0 像素阈值下，共有 406 个动态 token 和 458 个静态 token。各语言层中，动态 token 的平均 KV 变化是静态 token 的 **1.47–1.61 倍**。

这个结果说明 Codec 动静标签不是无效信号。不过分布图也显示两组大量重叠：一部分 MV 静态位置有明显的 ViT/KV 变化，一部分 MV 动态位置的变化并不突出。只使用一个动静 bit 会丢掉大量排序信息，连续的 ViT token 差分更适合做预算。

## 4. 对两阶段方案的判断

结论是 **谨慎乐观，而且比直接做 MV→KV 映射更成立**。

推荐的两阶段接口是：

1. ViT 阶段在 full 输出模式下保留稳定 token ID，并计算每个 token 的相邻帧差分分数；
2. Memory Reduce 阶段不再用 MV 搬移深层 KV，而是用该分数决定每个 token 或每层残差的 bit 数、是否保留残差，以及是否触发 micro-anchor；
3. Codec motion、码流 residual energy 和 GOP 信息作为低成本补充特征，而不是主预测器。

这条桥接只适用于 full 或能够恢复完整稳定网格的输出。若 ViT 前端输出可变长 selected token，Memory Reduce 必须同时接收显式 token ID，不能把数组下标当成跨帧对应关系。

## 5. 还没有证明什么

本实验只证明“变化排序可预测”，还没有证明按该排序删除 KV residual 后仍保持问答质量。高相关也不等于因果，更不代表可以不计算当前帧 ViT；它的使用场景正是第一阶段已经选择 full 输出的分支。

下一道必要门槛是三路真实编码 A/B：

- 4-bit 全残差：现有稳定基线；
- ViT 差分指导的稀疏或混合精度残差；
- Codec motion 指导的相同存储预算残差。

三者应在完全相同的实际字节数下比较 KV 重构误差、一步续写 KL 和 forced-choice QA。只有 ViT 差分方案在这些指标上稳定优于 codec motion，并接近 oracle KV residual，才能把它升级为新的 Memory Reduce 默认策略。

## 6. 产物

- `run_probe.py`：完整模型探针；
- `analysis_core.py`：不依赖模型的相关性和 Top-K 指标；
- `plot_results.py`：生成全部 PNG/PDF 图；
- `outputs/token_kv_correlation.json`：逐 token、逐层原始结果及汇总；
- `figures/layer_correlation.*`：逐层相关性；
- `figures/token_change_maps.*`：同一空间网格上的 motion、ViT 和 KV 差分；
- `figures/dynamic_static_distributions.*`：动态/静态分布；
- `figures/topk_overlap.*`：重要 KV token 的选择重合率。
