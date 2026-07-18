# Codec 引导的 ViT 跨帧复用：阶段实验报告

## 1. 背景和现有的痛点

### 1.1 研究背景

视频视觉语言模型通常先把每一帧切成规则图像块，也就是 patch，再交给视觉 Transformer（ViT）提取特征。ViT 输出随后经过空间压缩，形成视觉 token，最后进入大语言模型完成问答或分类。

相邻视频帧往往高度相似。视频编码器已经用运动向量（Motion Vector，MV）记录了哪些区域发生位移、哪些区域基本静止。CodecSight 利用这一现成信号，在进入 ViT 前删除静态 patch，只计算动态区域，从而同时减少 ViT 计算和大语言模型接收的视觉 token 数。

以 Qwen2.5-VL-3B 为例，其 ViT 共 32 层：28 层执行局部 window attention，另外 4 层执行 full attention。Window attention 只在局部窗口内交换信息；full attention 允许所有图像 patch 互相读取，是建立全局上下文的关键层。

### 1.2 CodecSight 的主要痛点

CodecSight 的核心问题不是 GPU 无法处理空间上零散的 patch。其实现会先把被选 patch 收集成较短的连续序列，再执行普通 dense attention。真正的问题是：**删除静态 patch 也删除了它们作为 attention 上下文的作用。**

一个人物的动作可能只发生在手部，但回答问题还可能需要人物、器材、场景和背景。MV 只能判断“哪里发生了运动”，不能判断“哪些静态内容对当前任务重要”。当静态 patch 被删除后，保留下来的动态 token 无法再读取这些背景信息，因此其深层表示会偏离完整当前帧。

此外，现有方案还有三个工程痛点：

1. **理论 FLOPs 不等于实际延迟。** 单帧短序列中，kernel 启动、归一化、MLP 和 gather/scatter 等固定开销占比很高；即使删除大量 token，也不一定获得同比例延迟下降。
2. **Window mask 会膨胀。** 一个窗口中只要有一个 patch 动态，为保持局部 attention 一致性，往往需要重算整个窗口。Patch 稀疏率很高，并不代表可跳过的窗口同样多。
3. **ViT 与 LLM 的优化目标不同。** 保留全部最终视觉 token 可以维持 LLM 质量，但不能减少 LLM prefill；继续删除静态视觉 token 则会再次造成任务证据缺失。

## 2. 核心设计思路

### 2.1 从“删除静态 token”改为“缓存静态上下文”

本项目的核心设计是：静态区域不再作为需要重复更新的计算对象，但仍作为可读取的 K/V 上下文保留。

对每个 ViT 层：

- 动态位置使用当前帧 hidden state，重新生成 Q、K、V；
- 静态位置读取上一帧同一层缓存的 hidden state 和 K/V；
- 当前动态 Q 仍然可以读取“当前动态 K/V + 缓存静态 K/V”的完整上下文；
- 静态位置本层输出直接复用，不重复执行 attention 输出投影和 MLP。

这里的缓存应来自最近一张已经处理过的参考帧，而不是始终固定使用 GOP 开头的 I-frame。I-frame 用于初始化或强制刷新，后续 P-frame 应沿时间递推更新缓存。

### 2.2 Window 级复用

在 window-attention 层，较一致的处理粒度是完整窗口：

- 完全静态的窗口逐层复用上一帧状态；
- 只要窗口内存在动态 patch，就重算该窗口的全部 token；
- full-attention 层只为活动窗口生成 query，同时读取全局的当前/缓存 K/V。

这种方式遵守局部 attention 的依赖关系，但会把稀疏 patch mask 扩张成更稠密的活动窗口 mask。

### 2.3 Full-attention 全量同步点

另一条更激进的路线是在某个 full-attention 层设置全量同步点：

1. 同步点之前，只更新动态 patch，静态位置逐层读取上一帧缓存；
2. 到指定 full-attention 层时，所有 token 全量计算；
3. 当前动态变化在该层重新融合到完整空间；
4. 此后的层恢复普通完整 ViT 计算。

Qwen 的候选同步点为 block 7、15、23、31。同步越晚，可跳过计算的前缀越长，理论收益越高；相应风险是近似缓存传播得更深。

### 2.4 两种最终输出方式

完成 block 31 同步后，可以有两种下游策略：

- **Block31-refresh**：把全部视觉 token 送入 LLM。它主要加速 ViT，不减少 LLM prefill token；
- **Block31-selected**：只把与 CodecSight 相同的动态 token 送入 LLM。它同时压缩 LLM 输入，但静态任务证据仍可能丢失。

这两个方案必须分开评价，不能只根据 ViT embedding 相似度推断最终 VLM 质量。

## 3. 实验设计

### 3.1 模型、设备与数据

- 模型：本地缓存的 Qwen2.5-VL-3B-Instruct；
- ViT：32 层、隐藏维度 1280，full-attention blocks 为 7、15、23、31；
- GPU：RTX 3060 Laptop，6 GiB；
- 数据：本地 UCF101 H.264 视频；
- Codec 信号：通过 PyAV/FFmpeg `export_mvs` 读取真实码流 MV；
- 输入网格：`12×18=216` patches，每 `2×2` patches 合成一个视觉 token，共 54 个视觉 token。

### 3.2 ViT 表示实验

选择相邻参考帧和当前 P 帧，比较：

1. 完整当前帧 baseline；
2. CodecSight 式 compact pruning；
3. 静态 patch embedding 置零；
4. 复制上一帧静态 patch embedding 后完整运行；
5. 逐层静态 hidden/KV 复用；
6. 在 block 7、15、23、31 设置全量同步点。

主要指标为最终动态视觉 token 与完整当前帧对应 token 的余弦相似度和相对 L2 误差。

### 3.3 GPU 性能实验

分别测试 216、432、864 和 1728 patches，控制保留比例为约 74%、50%、26% 和 13%。

性能实验区分两类实现：

- CodecSight compact：被选 token 先压紧，后续使用成熟的 dense attention；
- K/V reuse prototype：动态 Q 与完整 K/V 长度不同，当前使用 Python 窗口循环和多个 SDPA launch。

因此 K/V 原型延迟主要用于发现 kernel 瓶颈，理论计算量与当前墙钟时间需分别报告。

### 3.4 端到端 VLM 实验

使用四个其他视频的当前帧，每次只向 VLM 输入一张图片；上一帧仅作为缓存参考。问题覆盖两个正样本和两个负样本：

- ApplyLipstick：是否在打篮球？
- BalanceBeam：是否在平衡木上？
- BaseballPitch：是否在投球？
- BenchPress：是否在化妆？

比较 Full、CodecSight、Block31-selected、Block31-refresh 和 Copy-full。语言模型执行完整 36 层 prefill，输出限制为 Yes/No。除答案外，还记录 baseline 答案概率和全词表 next-token KL 偏移。

为适配 6 GiB 显存，视觉塔先在 GPU 上完成全部图像特征计算并卸载，语言塔随后由安全策略放置到 CPU。视觉阶段峰值显存为 1.46 GiB。脚本强制最多处理四张当前帧。

## 4. 结果

### 4.1 直接删除与缓存复用的 ViT 表示差异

| 动态 patch 比例 | CodecSight 直接删除 | Block31 全量同步 | Copy-full 上界 |
|---:|---:|---:|---:|
| 79.6% | 0.818 | **0.996** | 0.998 |
| 46.3% | 0.561 | **0.981** | 0.991 |
| 13.0% | 0.432 | **0.989** | 0.990 |

表中为最终动态视觉 token 相对完整当前帧的平均余弦相似度。在最激进的 13% 动态比例下，CodecSight 相对 L2 误差为 1.263，Block31 同步为 0.160，Copy-full 为 0.149。

### 4.2 Full-attention 同步位置

13% 动态 patch 时，按 patch 粒度复用：

| 全量同步位置 | 余弦相似度 | 理想加速上限 |
|---:|---:|---:|
| Block 7 | 0.9881 | 1.24× |
| Block 15 | 0.9883 | 1.69× |
| Block 23 | 0.9884 | 2.67× |
| Block 31 | **0.9889** | **6.38×** |

单步 P 帧中，同步位置后移没有导致明显质量恶化，block 31 的结果最有吸引力。

### 4.3 Window mask 膨胀

| MV 阈值 | 动态 patch 比例 | 活动 window 比例 |
|---:|---:|---:|
| 0.25 px | 79.6% | 100% |
| 1.0 px | 46.3% | 100% |
| 2.0 px | 13.0% | 44.4% |

在 2.0 px 阈值下，按窗口逐层复用的余弦相似度约为 0.990，理想加速上限约 2.25×。默认或较低阈值下所有窗口均活动，没有窗口级复用空间。

### 4.4 Compact pruning 的 GPU 延迟

| 原始 patch 数 | 保留 74% | 保留 50% | 保留 26% | 保留 13% |
|---:|---:|---:|---:|---:|
| 216 | 1.00× | 1.21× | 1.29× | 1.32× |
| 432 | 1.17× | 1.46× | 1.44× | 1.78× |
| 864 | 1.25× | 1.58× | 2.14× | 2.66× |
| 1728 | 1.25× | 1.59× | 2.23× | 3.64× |

短序列中固定开销占主导，长序列才能更充分地把 attention FLOPs 降幅转化为实际速度。

### 4.5 当前 K/V 原型延迟

八时间步、1728 patches 下，普通完整 ViT 为 196.1 ms。当前逐窗口 partial-query 原型结果为：

| 策略 | 原型延迟 | 相对普通 ViT |
|---|---:|---:|
| 按窗口逐层复用 | 280.4 ms | 0.70× |
| Patch prefix → block 7 | 204.5 ms | 0.96× |
| Patch prefix → block 15 | 220.8 ms | 0.89× |
| Patch prefix → block 23 | 230.6 ms | 0.85× |
| Patch prefix → block 31 | 229.4 ms | 0.85× |

当前原型没有实现理论加速，原因是每个窗口分别发起 SDPA、并包含 K/V clone、索引和 scatter。它说明专用 packed varlen kernel 是必要条件。

### 4.6 四视频端到端结果

所有方法均未翻转最终 Yes/No。表中为完整 baseline 所选答案的概率。

| 问题与 baseline 答案 | 动态 token | Full | CodecSight | Block31-selected | Block31-refresh |
|---|---:|---:|---:|---:|---:|
| 是否打篮球？`No` | 24.1% | 99.87% | 93.01% | **99.49%** | 99.87% |
| 是否在平衡木上？`Yes` | 7.4% | 91.59% | **59.07%** | 56.63% | 90.70% |
| 是否在投球？`Yes` | 44.4% | 89.03% | 61.88% | **79.43%** | 89.90% |
| 是否在化妆？`No` | 96.3% | 96.07% | 97.79% | **96.55%** | 96.46% |

全词表分布偏移：

| 方法 | 平均 KL | 最大 KL | Baseline 选项平均 log-prob 变化 |
|---|---:|---:|---:|
| CodecSight | 0.13316 | 0.27154 | -0.21328 |
| Block31-selected | **0.08538** | 0.30532 | **-0.14761** |
| Block31-refresh | **0.000472** | 0.001124 | +0.00127 |
| Copy-full | 0.000342 | 0.000780 | +0.00484 |

Block31-refresh 几乎与完整帧一致。相同 LLM token 预算下，Block31-selected 的平均 KL 比 CodecSight 降低约 36%，但 BalanceBeam 极端压缩样本反而略差。

## 5. 分析

### 5.1 为什么 Block31-refresh 质量接近无损

CodecSight 在 ViT 前删除静态 patch，使动态 token 在所有层都失去背景上下文。Block31-refresh 则让动态 query 在前 31 层持续读取缓存静态 K/V，并在最后一个 full-attention 层对完整空间进行全量同步。因此，最终全部视觉 token 同时保留了当前动态信息和上一帧稳定背景。

四视频实验中，Block31-refresh 的平均 KL 比 CodecSight 低约 282 倍，说明 ViT 表示优势确实可以传到完整语言模型。

### 5.2 为什么 Block31-selected 不能保证无损

Block31-selected 虽然改善了被保留动态 token 的质量，但最后仍删除静态视觉 token。LLM 无法直接读取被删除区域，full attention 也不能保证把所有静态任务证据压缩进少量动态 token。

BalanceBeam 只保留 4/54 个视觉 token。此时 CodecSight 和 Block31-selected 都从 baseline 的 91.6% 置信度下降到约 59% 和 57%。这说明误差不再主要来自 ViT 上下文，而是来自 LLM 输入证据不足。

### 5.3 两条优化目标应分开

当前可以形成两个不同的系统目标：

1. **ViT 优先加速**：采用 Block31-refresh，保留全部最终视觉 token。质量最稳健，但 LLM prefill 不减小。
2. **端到端 token 压缩**：采用 Block31-selected，同时需要少量静态锚点、均匀背景 token 或静态摘要 token，弥补纯 MV mask 对静态语义的忽略。

不能用 Block31-refresh 的近乎无损结果，直接宣称同 token 预算的 Block31-selected 也近乎无损。

### 5.4 当前最重要的工程瓶颈

算法需要支持 `Q长度 < KV长度`：动态 Q 是短序列，K/V 则包含完整的动态当前状态和静态缓存。成熟的 ViT kernel 通常假设 Q、K、V 序列长度一致；当前 Python 原型将不同窗口拆开执行，导致理论收益被 kernel 调度吞掉。

下一步应实现一次 packed launch 的 varlen partial-query attention：

- Q 为压紧后的动态 patch 或活动窗口；
- K/V 为当前动态状态与静态缓存的组合；
- Q 和 K/V 分别维护 `cu_seqlens`；
- 多个窗口一次 kernel 完成；
- 输出只 scatter 到动态位置。

### 5.5 后续实验优先级

1. 构造无 B-frame 的 `I + P1 + … + P15` 链，验证 block 15、23、31 在递归缓存中的误差积累；
2. 同时记录 patch 动态率、活动 window 率和 LLM 最终 token 率；
3. 为 Block31-selected 加入少量静态锚点或背景摘要 token；
4. 实现 FlashAttention varlen、Triton 或 TileLang packed partial-query kernel；
5. 扩大端到端问题集，分别覆盖运动动作、静态物体、场景结构和细粒度识别。

当前最稳健的阶段结论是：**缓存静态 K/V 并在最后一个 full-attention 层全量同步，可以在单步 P 帧上显著改善 CodecSight 的 ViT 表示损失；若保留全部最终视觉 token，端到端质量近乎完整帧。若继续删除静态 LLM token，平均仍优于 CodecSight，但必须额外解决静态任务证据缺失。**
