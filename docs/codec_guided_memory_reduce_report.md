# Codec 引导的 LLM 视觉 KV 记忆压缩：从统一残差到 ViT 差分分级存储

## 1. 研究问题已经从“能否压缩”转向“如何分配精度”

### 1.1 ViT 加速没有消除语言模型的长期记忆开销

视频视觉语言模型处理一帧图像时，视觉 Transformer（ViT）先把图像转成视觉 token，语言模型随后通过多层 self-attention 读取这些 token。为避免每生成一个词都重新计算历史上下文，Transformer 会保存各层的 Key 和 Value，也就是 KV cache。视频不断增长时，视觉 KV 会随帧数线性累积，最终成为显存、内存和磁盘容量的主要压力之一。

ViT 加速解决的是当前帧视觉特征的计算成本，Memory Reduce 处理的是这些视觉 token 进入语言塔后形成的历史 KV。即使前端能够更快地产生完整视觉 token，只要每帧仍永久保存一份 BF16 KV，长视频的记忆容量就不会下降。两个模块可以串联，但优化对象并不相同。

### 1.2 仅把 KV 卸载到 RAM 或磁盘仍不够

ReKV 一类路线将视频编码和问答过程分离。视频到达时逐帧生成 KV，窗口外缓存卸载到 RAM 或磁盘；问题到达后再召回相关片段。这种结构避免了重复 prefill，也限制了问答时的 GPU 活跃上下文，却没有压缩历史数据本身。

如果每帧仍保存完整 BF16 KV，卸载只改变了数据所在的位置。StreamKV、MuKV 等工作已经讨论分段摘要、多粒度缓存和检索压缩，因此“每段生成摘要再做 Top-K 召回”本身也不足以成为本项目的核心方法。本项目关注更底层的表示问题：能否像视频编码器处理 RGB 帧一样，以完整参考 KV 加跨帧预测残差的形式保存语言视觉 KV。

### 1.3 差分编码通过了容量门槛，新的瓶颈是精度预算

P-frame KV 与参考 KV 的形状相同。若只计算差值并继续用 BF16 保存，字节数不会下降。早期实验已经证明，采用真实 bit packing 的 4-bit 全 residual 可以在五帧 GOP 上稳定达到约 2.50×，四视频平均重构余弦约 0.997，说明时间差分确实可压缩。

这一结果把问题推进了一步。统一 INT4 给所有 token 相同精度，忽略了不同空间位置的变化差异；直接把一半 token residual 删除，又会造成明显结构误差。Memory Reduce 现在需要一个部署时可获得的排序信号，用来判断哪些 token 值得保存更精细的 residual，哪些位置可以低比特编码或直接复用。

### 1.4 MV 适合组织视频，不适合直接预测深层 KV

H.264 运动向量（Motion Vector，MV）描述像素块在编码参考帧中的位移。早期方法尝试把 MV 映射到 `6×9` LLM 视觉 token 网格，再搬移参考 KV 或按运动幅度选择 residual token。四视频结果均显示，这两条路径弱于同位置时间差分。

原因在于深层视觉 token 已融合较大感受野、全局上下文和 prompt 信息。一个像素块的编码参考关系，不等于深层特征在整数 token 网格上的移动。Codec 信息仍然有价值，但角色需要收缩：GOP、参考链、帧类型和 residual energy 用来组织存储与刷新；逐 token 的精度分配改由模型空间中的变化信号完成。

## 2. 更新后的 Memory Reduce 方法

### 2.1 模块接口：稳定 token 网格加跨帧 ViT 差分

更新后的 Memory Reduce 接收完整、稳定的视觉 token 网格。以当前 Qwen2.5-VL-3B 实验为例，每帧 216 个 ViT patch 经 `2×2 patch merge` 合并为 54 个语言视觉 token，空间布局为 `6×9`。Patch merge 是视觉编码器末端的空间压缩操作：相邻四个小 patch 被投影成一个更大的视觉 token，再送入语言模型。

当相邻帧都保留完整 54-token 输出时，每个空间位置都有稳定 token ID。模块计算当前 ViT token 相对上一帧同位置 token 的归一化 L2 变化，并按变化幅度排序。这个分数来自语言 KV 生成之前，不需要预先看到真实 KV residual，因此可以在部署时使用。

如果上游只输出可变长 selected token，数组下标不再表示稳定空间位置。此时必须同时传入显式 token ID；若无法恢复完整网格，当前分级策略不能直接使用。

### 2.2 GOP anchor 与递归预测 residual

每帧视觉 KV 统一表示为 `[层数, KV head 数, token 数, head 维度]`。I-frame 作为 GOP anchor 保存完整 Key 和 Value；P-frame 参考上一张已经重构的帧，用同位置 KV 预测当前值，再编码真实当前 KV 与预测值之间的 residual。

参考上一张重构帧通常比始终参考 GOP I-frame 更接近当前内容，但量化误差也会沿依赖链传播。实验因此没有使用“真实上一帧 KV”作为理想参考，而是让每个 P-frame 读取前一帧的量化重构结果。这样测得的误差包含真实递归效应。

### 2.3 两种工作档位：统一 INT4 与排序后的 INT4/复用

当前保留两个工作档位。

**安全档**继续使用统一 INT4 全 residual。所有 token 都留下近似修正，五帧 GOP 压缩比约 2.50×，重构误差最稳定，适合作为质量基线。

**容量档**按照 ViT token 差分排序。变化最大的 Top-75% token 保存 INT4 residual，变化最小的 Bottom-25% 不写 residual，直接复用参考 KV。实测压缩比为 2.84×，比统一 INT4 再减少约 12% 实际存储。这个档位是当前 Memory Reduce 的主探索配置。

INT8、INT4、INT2 和复用并不是越分层越好。首轮混合精度结果表明，把少量高变化 token 升到 INT8、同时把大面积低变化 token 降到 INT2，会丢失过多中等变化信息。当前更重要的是覆盖范围，而不是少数 token 的极高精度。

### 2.4 实际 bit packing 与可解码分组

Residual 采用每层、每个 KV head 独立的对称量化 scale，支持 2、4 和 8 bit。低比特值真实打包进 `uint8` payload：4-bit 每字节保存两个值，2-bit 每字节保存四个值。量化 scale 按 FP16 存储，重构时同样使用 FP16 scale，而不是只在字节统计中假设它是 FP16。

分级策略让 Key 和 Value 共用同一组高变化 token ID。存储统计包含 packed payload、FP16 scale、INT32 token index、参考帧编号和 BF16 anchor。Bottom-25% 是高变化集合的补集，无需再保存一份低变化索引。报告中的压缩比来自这些实际字节，不是简单用平均 bit 数估算。

### 2.5 Micro-anchor 限制依赖链长度

让 P-frame 参考上一帧可以减小 residual，却增加随机访问深度。编码器支持按固定间隔或变化能量插入 micro-anchor。Micro-anchor 是 GOP 内的小型完整刷新点，用于截断误差传播和重构链，不改变 GOP 仍是物理存储单元这一前提。

当前真实视频只有 `I+4P`，尚未触发默认第 8 帧刷新。结合端到端分布实验，后续更适合把默认刷新间隔收紧到 4 帧，并在 ViT 全局差分或 codec residual energy 突然升高时提前刷新。

### 2.6 M-RoPE 位置规范化

Key 通常已经施加 Rotary Position Embedding（RoPE）。Qwen2.5-VL 使用同时编码时间与空间位置的 M-RoPE；若直接对不同时间坐标下的 Key 做差，残差会混入位置旋转。

原型实现了标准 split-half RoPE 的逆旋转、规范坐标差分和目标位置重定位。当前真实探针采用更保守的口径：每帧单独 prefill，并放在相同的单帧规范 M-RoPE 位置，先隔离内容 KV 是否可预测。不同时间坐标下的真实缓存迁移仍需单独验证。

### 2.7 Gist、检索与活跃时间线保持不变

逐 GOP 检索 descriptor 和语言模型可读的 gist KV 仍是 Memory Reduce 的长期组织层。Descriptor 只用于与问题计算相似度；gist KV 则保留每层、每个 head 的少量 K/V，可直接参与 attention。

当前检索器组合语义 Top-K、相邻 GOP、最近 GOP 和高 residual-energy GOP。命中的 GOP 加载重构后的细粒度 KV，未命中的 GOP 只保留 gist，随后按原始时间顺序组成活跃上下文。这部分已经通过纯函数测试，但缺少带时间标注的长视频问答数据，因此不纳入本轮质量结论。

## 3. 实验如何验证方法变化

### 3.1 模型、视频和 KV 形状

实验使用本地缓存的 Qwen2.5-VL-3B-Instruct。视觉输入为 224×224，每帧形成 54 个 LLM 视觉 token；语言塔共 36 层、2 个 KV heads、head dimension 为 128。完整单帧视觉 KV 形状为 `36×2×54×128`，Key 和 Value 合计占 1,990,656 bytes，约 1.90 MiB。

数据来自 ApplyEyeMakeup、BalanceBeam、BaseballPitch 和 BenchPress 四条 UCF101 视频。每条视频重新编码为 closed-GOP `I+P1+P2+P3+P4`，禁用 B-frame 和 open-GOP，共处理 20 帧，其中 16 帧为 P-frame。

### 3.2 时间预测与统一量化基线

第一组实验比较上一帧同位置、上一帧 MV warp、固定 I-frame 和复合 MV warp，确认参考方式。随后测试 8-bit、4-bit、token 稀疏化和低秩结构，建立“统一 INT4 全 residual”安全基线。

这一阶段的主要指标是 KV 张量重构余弦、相对 L2、最大绝对误差和一步续写 KL。一步续写会把重构 KV 写回真实 prompt cache，再固定输入 baseline 选择的第一个续写 token，比较下一 token 的全词表分布。

### 3.3 ViT 差分与 KV 差分相关性

第二组实验使用完整 ViT 输出，计算每个 token 相对上一帧的变化，再与语言塔 36 层中同位置 K/V 的变化比较。四条视频共提供 16 个相邻帧转换和 864 个 token 位置观测。

主要指标使用逐帧 Spearman 相关系数的均值，避免把视频间整体运动强弱混成虚假的高相关。Top-K overlap 则检查 ViT 分数能否选中 KV 变化最大的 token。Codec motion 作为部署时低成本对照，真实 KV residual 排序作为不可部署的 oracle 上界。

### 3.4 混合精度与复用策略 A/B

第三组实验把 ViT 排序真正接入 KV residual 编码。所有 P-frame 都参考上一张重构帧，量化误差沿链传播。比较的策略包括统一 INT8、INT4、INT2，以及 ViT、MV、oracle 三种排序下的 INT8/INT2、INT4/INT2 和高变化量化/低变化复用。

不同策略使用实际存储字节计算压缩比。除了张量误差，还记录一步 cache read 的 KL 和 Top-1 一致率。一步 KL 数值较小，且对 BF16 舍入方向敏感，因此排序策略的主判断依据是重构 L2；KL 用于发现明显语言模型失真。

### 3.5 集成验证只测 Memory Reduce 增量

最后将容量档接到稳定 full-token 上游接口，处理四条 `I+4P` 链。为了只评价 Memory Reduce，集成结果比较“上游 exact KV”与“同一上游输出经过 Top-75% INT4、Bottom-25% 复用后的重构 KV”。这样可以把上游视觉近似误差与内存编码误差分开。

该实验还记录编码时间、持久化字节和一次真实 cache-read decode。模型权重和上游运行缓存不属于历史语言 KV，不计入压缩比。

## 4. 实验结果

### 4.1 相邻帧同位置参考优于固定 I-frame 和 MV warp

16 个 P-frame 相对上一帧 identity prediction 的平均余弦为 0.9607，平均相对 L2 为 0.2736。所有 P-frame 始终参考 GOP I-frame 时，平均余弦降到 0.9493，相对 L2 增到 0.3097。

朴素 MV warp 没有带来改善。BalanceBeam、BaseballPitch 和 BenchPress 的平均相对 L2 分别从 identity 的 0.268、0.289、0.338 增到 0.283、0.307、0.352。结果支持“上一重构帧同位置参考 + 周期 micro-anchor”，不支持整数 token 的深层 KV 搬移。

### 4.2 统一 INT4 是稳定的安全基线

早期压缩配置的四视频均值如下：

| Residual 编码 | Token 选择 | 压缩比 | 平均余弦 | 平均相对 L2 | 最差 L2 |
|---|---|---:|---:|---:|---:|
| 8-bit | 全部 | 1.67× | 1.0000 | 0.0041 | 0.0063 |
| **4-bit** | **全部** | **2.50×** | **0.9971** | **0.0693** | **0.1098** |
| 8-bit | Oracle 50% | 2.50× | 0.9926 | 0.0988 | 0.2243 |
| 8-bit | Codec motion 50% | 2.50× | 0.9824 | 0.1599 | 0.2809 |
| 4-bit | Oracle 50% | 3.33× | 0.9904 | 0.1171 | 0.2349 |
| 4-bit | Codec motion 50% | 3.33× | 0.9805 | 0.1694 | 0.2887 |

这组结果说明，给所有 token 留下近似修正通常比精确保存少量 token、完全丢弃其余 residual 更稳定。它也是更新方法仍保留统一 INT4 安全档的原因。

### 4.3 ViT 差分对逐层 KV 变化具有稳定预测力

ViT token 差分对 KV 差分的逐帧 Spearman 均值在 36 层中为 **0.778–0.905**。最佳点位于语言塔第 7 层，为 0.905；第 0、18、35 层分别为 0.889、0.826 和 0.780。相关性随深度下降，但最深层仍保持较强排序关系。

Codec motion 对 KV 差分的逐帧 Spearman 只有 **0.227–0.294**。在每帧选择 KV 变化最大的 Top-25% token 时，ViT 差分与真实 KV 的重合率为 **68.3%–78.1%**，codec motion 平均为 37.3%，随机选择的期望值为 25%。

在 2.0 像素阈值下，codec 动态 token 的平均 KV 变化是静态 token 的 1.47–1.61 倍，但两组分布大量重叠。二值动静标签可以提供粗先验，不能替代连续的 ViT 差分排序。

### 4.4 少量 INT8 加大量 INT2 不如更宽的 INT4 覆盖

更新后的策略 A/B 结果如下。所有配置都使用 FP16 scale，并让误差沿 `P1→P4` 递归传播。

| 策略 | 压缩比 | 平均相对 L2 | 最差 L2 | 平均一步 KL | 最大 KL |
|---|---:|---:|---:|---:|---:|
| 全部 INT8 | 1.67× | 0.005 | 0.006 | 0.000560 | 0.002090 |
| **全部 INT4** | **2.50×** | **0.085** | **0.109** | 0.000525 | 0.001809 |
| 全部 INT2 | 3.33× | 0.301 | 0.409 | 0.001754 | 0.011111 |
| ViT Top-33% INT8，其余 INT2 | 2.50× | 0.171 | 0.287 | 0.000836 | 0.004453 |
| Oracle Top-33% INT8，其余 INT2 | 2.50× | 0.154 | 0.247 | 0.000682 | 0.003191 |
| MV Top-33% INT8，其余 INT2 | 2.50× | 0.219 | 0.291 | 0.000396 | 0.001880 |
| ViT Top-50% INT4，其余 INT2 | 2.85× | 0.147 | 0.235 | 0.000507 | 0.001668 |
| **ViT Top-75% INT4，其余复用** | **2.84×** | **0.110** | **0.158** | **0.000373** | **0.001668** |
| ViT Top-50% INT8，其余复用 | 2.50× | 0.134 | 0.237 | 0.000355 | 0.001842 |

在相同 INT8/INT2、相同约 2.50× 预算下，ViT 排序的平均 L2 为 0.171，MV 排序为 0.219，误差降低约 22%；oracle 为 0.154。ViT 分数已经明显接近真实 KV residual 排序上界，说明相关性能够转化为实际编码收益。

两个约 3-bit 平均 payload 的策略形成了更关键的对照。Top-50% INT4、Bottom-50% INT2 的 L2 为 0.147；Top-75% INT4、Bottom-25% 复用为 0.110。后者完全不写最低变化位置，却因为 INT4 覆盖了更多中等变化 token，整体误差更小。

### 4.5 当前容量档达到 2.84×，Memory Reduce 增量较小

Top-75% INT4、Bottom-25% 复用把五帧 GOP 的压缩比从统一 INT4 的 2.50× 提高到 2.84×，相当于在统一 INT4 之上再减少约 12% 实际存储。四条五帧 GOP 的完整 BF16 视觉 KV 共 37.97 MiB，分级存储后为 13.37 MiB，持久化容量下降 64.8%。

在两模块集成探针中，只比较相同上游输出的 exact KV 与重构 KV，Memory Reduce 增量 KL 平均为 **0.000634**，最大为 **0.001702**，16 个 P-frame 的第二 token Top-1 均保持一致。该结果比“Full 到最终组合”的总 KL 更能反映内存模块本身，因为后者还混有上游视觉表示误差。

当前 Python/CPU 原型的 KV residual 编码与重构平均约 5.45 ms/P-frame。这个开销没有包含磁盘或 RAM 到 GPU 的传输收益；它说明编码路径足够轻量，但尚不能据此声称召回速度已经提升。

### 4.6 Residual 仍不是天然高度稀疏

以每层 residual RMS 的 10% 作为近零阈值，四视频平均只有约 18.3% 元素落入该范围。低秩分析中，前 4 个奇异方向平均覆盖 41.1% 能量，前 8 个覆盖 55.6%。Residual 存在一定低秩结构，却没有集中到极少方向。

这与混合精度结果相互印证：最低变化的少量 token 可以复用，大面积 residual 仍需要中等精度覆盖。当前方法不再把“KV residual 天然高度稀疏”作为前提。

## 5. 方法变化后的判断

### 5.1 Codec 负责时间结构，ViT 差分负责精度分配

更新后的“codec-guided”不再表示用 MV 直接移动深层 KV。Codec 提供 GOP 边界、I/P 帧类型、参考链和可用于触发 anchor 的码流变化信息；ViT token 差分决定空间 token 的 residual 精度。两类信号分别处理各自擅长的问题。

这种拆分保留了 codec 信号零额外视觉推理成本的优势，也避免把像素域位移强行解释成语义特征位移。若后续 residual energy 能稳定预测何时升级为 micro-anchor，它仍可成为 Codec 对 Memory Reduce 的独立贡献。

### 5.2 统一 INT4 与分级存储不是互斥方案

统一 INT4 的重构 L2 最稳定，适合高变化帧、场景切换和质量优先模式。Top-75% INT4、Bottom-25% 复用提供更高容量收益，适合长视频历史存储。部署时不应固定使用一种模式，而应根据全局 ViT 差分、codec residual energy 和最近重构误差选择档位。

一个合理的保护策略是：普通 P-frame 使用分级存储；全局变化过大时回退统一 INT4；变化继续上升或依赖链达到上限时写入 micro-anchor。这样可以把排序收益用于平稳片段，又不让固定 25% 复用比例跨越场景变化。

### 5.3 一步 KL 只能作为门槛，不能替代长生成质量

当前所有混合策略都保持了一步续写 Top-1，但 KL 与张量 L2 并不严格单调。低幅度量化误差经过 BF16 attention 后，方向可能相互抵消，也可能在个别 token 上放大。报告因此以重构 L2 判断编码结构，以 KL 发现明显失真，不把极小 KL 的偶然下降解释成模型质量提升。

现有测试仍缺少多 token 生成、forced-choice 概率链和标准 VideoQA。尤其是 16–32 帧 GOP、跨事件问答和不同 M-RoPE 时间坐标，仍是方法能否进入完整系统的必要门槛。

### 5.4 长视频容量收益与运行缓存应分开报告

Memory Reduce 压缩的是随历史帧数线性增长的语言视觉 KV。上游跨帧计算可能另外保留固定大小的 ViT hidden/KV 运行缓存，这属于活跃视频流状态，不属于历史语言记忆。

当前集成实验中，分级存储每帧平均减少约 1.23 MiB 历史 KV。若上游运行缓存约 51 MiB，保存约 42 帧后，持久化节省即可覆盖一个活跃流的固定缓存；视频流结束后运行缓存可以释放，压缩历史继续保留。报告后续应始终将这两类内存分别列出。

## 6. 后续实验优先级

下一阶段不再优先扩大简单的二级 bit 组合，而是围绕三个问题推进。

其一，验证同预算三级策略：Top-25% 使用 INT8、Middle-50% 使用 INT4、Bottom-25% 复用。它的平均 residual payload 约为 4 bit，和统一 INT4 接近，可以检验高变化 token 的额外精度是否真正有用。

其二，引入自适应回退与 micro-anchor。固定 Top-75% 只适合当前四条短 GOP；更长视频需要根据全局 ViT 差分、码流 residual energy 和依赖深度切换分级 INT4、统一 INT4 或完整 anchor。

其三，完成真实长视频质量与系统测量。质量侧需要多 token 生成、两正两负 forced-choice、标准 VideoQA 和不同 M-RoPE 时间位置；系统侧需要测量连续 packed 解码、RAM/磁盘到 GPU 传输、TTFT 和活跃上下文组装。只有这些结果成立，才能把当前原型从“ViT-delta-guided predictive visual-KV compression”升级为完整的 Codec-guided Memory Reduce 系统。

## 7. 当前交付文件

- `scripts/memory_reduce_core.py`：GOP 编码、bit packing、重构、micro-anchor、gist 与检索；
- `scripts/probe_llm_kv_compression.py`：真实 Qwen 视觉 KV 采集和统一压缩基线；
- `tests/test_memory_reduce_core.py`：量化、持久化、RoPE、gist、检索和依赖链测试；
- `outputs/llm_kv_compression_probe.json`：早期统一 residual 与 MV 实验；
- `experiments/token_kv_correlation/run_probe.py`：ViT 差分与逐层 KV 差分相关性；
- `experiments/token_kv_correlation/run_memory_policy.py`：混合精度与复用策略 A/B；
- `experiments/token_kv_correlation/run_combined_end_to_end.py`：Memory Reduce 集成增量验证；
- `experiments/token_kv_correlation/outputs/`：逐 token、逐帧与端到端原始结果；
- `experiments/token_kv_correlation/figures/`：相关性、策略权衡和集成结果图。

当前最准确的阶段结论是：**相邻视觉 KV 可以进行预测编码；Codec 负责组织 GOP 和刷新关系，完整 ViT token 的跨帧差分负责精度排序。统一 INT4 是安全档，ViT Top-75% INT4、Bottom-25% 复用是当前容量档。后者达到 2.84× 压缩，并在集成 cache read 中保持较小的 Memory Reduce 增量分布偏移。**
