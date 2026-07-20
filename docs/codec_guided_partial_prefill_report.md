# ViT 差分引导的语言塔 Partial Prefill：阶段实验报告

## 1. 背景和现有的痛点

### 1.1 大图片把主要延迟从 ViT 推向语言塔

CodecCompass 的第一阶段利用视频编码器提供的运动信息，在 Qwen2.5-VL 的视觉 Transformer（ViT）中复用静态区域 hidden 和 K/V，只更新发生变化的位置。该路径在 1728 patch 的真实空间网格上已经把 ViT 从约 191 ms 降到 42 ms，实测加速达到 4.53×。

Qwen2.5-VL 的 patch merge 会把相邻 `2×2` 个 ViT patch 合并成一个语言视觉 token。1728 patch 因而形成 432 个视觉 token；本项目当前的单图问答 prompt 总长为 469 token，其中视觉部分占 92.1%。Block31-refresh 为了保持静态任务证据，会把完整 432-token 网格交给语言塔。ViT 计算虽然下降，语言塔仍要对全部 token 执行 36 层 prefill，CPU 延迟约为 22.3 s，占完整流水线的绝大部分。

当前两阶段系统的结果印证了这一点。Full 流水线平均为 22.94 s，ViT reuse 与 Memory Reduce 组合后仍为 22.86 s，只获得 1.004× 加速。继续优化几十毫秒的 ViT kernel，已经无法明显改变秒级端到端延迟。

### 1.2 直接删除视觉 token 会重新引入证据缺失

缩短 prefill 最直接的方法是在进入语言塔前 prune 或 merge 视觉 token。CodecCompass 前期实验已经表明，纯运动 mask 不等于任务相关性。平衡木、器材和背景等内容可能保持静止，却直接决定问题答案。若把低运动 token 从 prompt 中删除，语言 query 无法再读取这些区域；这会抵消 Block31-refresh 保留完整场景的质量优势。

本阶段希望减少“需要重新计算的 token”，而不是减少“语言塔可读取的 token”。静态视觉位置仍保留完整 Key/Value（K/V）上下文，只跳过当前帧重复的 query、输出投影和 MLP。问题 token 最终看到的序列长度和位置坐标均保持不变。

### 1.3 普通 prefix cache 无法覆盖变化中的图像段

语言模型的标准 prefix cache 只能复用从序列开头连续相同的 token。当前 prompt 在图像前只有 15 个固定文本 token；随后 432 个视觉 embedding 会随视频帧变化，后面的 22 个问题与回答前缀因此不能直接接在旧 cache 后继续 decode。

要复用图像段内部的静态位置，需要允许 query 长度小于 K/V 长度：当前帧只为少量视觉位置和所有文本位置生成 query，同时在原始 469-token 坐标上读取新旧混合 K/V。这属于逐层 partial prefill，而不是普通前缀命中。

## 2. 核心设计思路

### 2.1 从“完整 prefill”改为“动态 query + 完整 K/V”

对语言塔的每一层，系统保存上一帧全部视觉位置的层输入 hidden、Key 和 Value。当前 P-frame 按照 refresh mask 选出需要更新的视觉 token，并始终把所有文本 token 设为活动位置。

每层执行过程为：

- 活动视觉位置使用当前帧 hidden，重新生成 Q、K、V；
- 未活动视觉位置读取上一帧同层 hidden 和 K/V；
- 图像前后文本位置全部重新计算；
- 每个活动 query 按原始因果顺序读取完整 469-token K/V；
- attention 输出投影和 MLP 只对活动位置执行；
- 更新后的视觉 hidden/K/V 与复用位置重新组成下一帧活跃缓存。

视觉 token 没有被移除。语言问题仍能访问静态背景，只是这些背景在低变化 P-frame 中不再重复执行整层计算。

### 2.2 ViT token delta 负责选择 refresh 位置

ViT 第一阶段已经输出完整的 432-token 网格。对相邻帧同一位置计算归一化 L2 差分，即可得到 token delta。当前策略选择 delta 最大的 Top-25% 视觉 token，也就是每帧更新 108 个视觉位置。

这个信号不需要额外模型。前期相关性实验显示，ViT delta 与语言塔逐层 KV change 的逐帧 Spearman 相关性为 0.778—0.905，明显高于 codec motion 的 0.227—0.294。本阶段进一步比较 ViT delta、codec motion、随机选择和真实 KV-delta oracle，检查这种相关性是否能转化为真实 prefill 输出收益。

固定 Top-25% 只是当前质量档，不应成为最终部署规则。更长视频需要根据 delta 能量、codec residual、GOP 边界和依赖深度自适应选择 0%、10%、25%、50% 或 full refresh。

### 2.3 原位置因果 mask 与 M-RoPE 不能改变

Qwen2.5-VL 使用多模态旋转位置编码（M-RoPE），同时表示时间、高度和宽度坐标。语言 Key 在写入 cache 前已经经过位置旋转。Partial query 被压紧为短矩阵后，attention mask 仍根据它在原 prompt 中的位置构造；第 `i` 个 query 只能读取原位置不晚于 `i` 的 Key。

当前实验让相邻单帧 prompt 使用相同的规范空间坐标，复用 Key 无需重新旋转。若以后把多个视频帧放进同一条带真实时间坐标的 prompt，旧 Key 不能直接复制到新时间位置，必须先逆旋转再按目标 M-RoPE 坐标重定位。

### 2.4 活跃计算缓存与 Memory Reduce 历史分开

Partial prefill 需要一份上一帧活跃缓存。1728 patch 下，它包含 36 层视觉 hidden 和整条 prompt K/V，约为 77.29 MiB，使用 BF16 保存。该缓存只服务下一帧计算，GOP 切换时由新 I-frame 重置。

Memory Reduce 仍负责更老帧的持久化历史：ViT delta 排名前 75% 的 KV residual 使用 INT4，最低变化 25% 直接复用前一重构帧。本阶段没有用递归 INT4 历史替代 BF16 活跃缓存。这样可以避免 partial 近似与量化误差在计算路径中持续耦合，也便于独立判断两个模块的误差。

### 2.5 三阶段流水线

融合后的 CodecCompass 顺序为：

1. **Codec-guided ViT reuse**：只更新动态视觉区域，Block31 输出完整 token 网格和跨帧 delta；
2. **Delta-guided partial prefill**：Top-25% 视觉 token 与全部文本 token 重算，其余视觉 hidden/K/V 复用；
3. **Memory Reduce**：对本帧形成的语言视觉 K/V 做分级 residual 编码，供历史存储和 cache read。

Full、当前两阶段和三阶段在同一个进程、同一批视频帧上运行。两阶段仍执行完整语言 prefill；三阶段使用 partial prefill。二者分别维护自己的 Memory Reduce 重构链，避免共享近似状态。

## 3. 实验设计

### 3.1 模型、设备与数据

- 模型：本地缓存的 Qwen2.5-VL-3B-Instruct；
- 视觉塔：32 层 ViT，输入网格为 `1×36×48=1728` patch；
- 语言塔：36 层，隐藏维度 2048，432 个视觉 token，prompt 总长 469；
- 设备：RTX 3060 Laptop GPU 运行 ViT，CPU 运行语言塔；
- 数据：ApplyEyeMakeup 与 BalanceBeam 两条 UCF101 严格 `I+P1+P2+P3+P4` 视频；
- 问题：一个答案为 No 的负例和一个答案为 Yes 的正例；
- 样本量：8 个递归 P-frame。

计时范围包含 patch embedding 之后的 ViT trunk、CPU 语言 prefill、KV 编码和一次真实 cache-read decode，不包含视频解码、图像预处理和 prompt embedding。三阶段 prefill 计时包含 selector、M-RoPE/mask 构造、36 层 partial forward 与逐层 cache mixing。

### 3.2 正确性验证

模型无关测试检查 Top-K 选择、非连续 query 的原位置因果 mask，以及 tiny Qwen 上的 full-refresh 等价性。对相同帧执行 0% visual refresh 时，也应复现原生输出，因为所有复用状态与当前帧相同。

真实 Qwen 的 216-patch smoke test 额外比较 0%、25% 和 100% refresh。100% refresh 的首 token KL 为 `1.16e-6`，第二 token KL 为 `1.46e-4`，Top-1 不变。这部分是原生整序列 SDPA 与 partial SDPA 归约顺序不同形成的实现噪声下限。

联合脚本随后用 216 patch 完整经过 ViT reuse、partial prefill、两套 Memory Reduce 历史和 cache-read decode。三阶段流水线为 3.04 s，Full 为 4.93 s，所有 Top-1 与答案保持，证明模块接口能够闭环运行。

### 3.3 Selector 隔离实验

Selector 实验让所有路径共享同一组 recursive Block31 ViT 输出，只改变语言塔 refresh mask。比较策略包括 0% 复用、ViT delta Top-25%、ViT delta Top-50%、codec motion Top-25%、随机 Top-25% 和真实 KV-delta Top-25%。

主要质量指标是 partial 相对完整语言 prefill 的首 token KL、第二 token KL、Top-1 一致率和 Yes/No forced-choice。速度只测语言塔 prefill，用来确定合适的 refresh 档位。

### 3.4 三阶段联合 A/B

联合实验比较：

- **Full**：完整 ViT、完整语言 prefill、BF16 视觉 KV；
- **两阶段**：recursive Block31 ViT、完整语言 prefill、Memory Reduce；
- **三阶段**：recursive Block31 ViT、Top-25% delta partial prefill、Memory Reduce。

除全链总 KL 外，实验还分别记录 ViT-only、partial incremental 和 Memory-on-partial incremental KL。该拆分用于判断总分布偏移由哪一阶段主导。

## 4. 实验结果

### 4.1 Selector 的速度—质量权衡

两条 1728-patch 视频上的隔离结果如下：

| 策略 | 视觉 refresh | Prefill 加速 | 首 token 平均 KL | 第二 token 平均 KL | Top-1 / 二选一 |
|---|---:|---:|---:|---:|---:|
| 全部视觉 K/V 复用 | 0% | 10.98× | 0.0000252 | 0.000342 | 100% |
| **ViT delta Top-25%** | **25%** | **3.18×** | **0.0000103** | **0.000164** | **100%** |
| ViT delta Top-50% | 50% | 1.87× | 0.00000823 | 0.000138 | 100% |
| Codec motion Top-25% | 25% | 3.22× | 0.0000285 | 0.000235 | 100% |
| Random Top-25% | 25% | 3.18× | 0.00000955 | 0.000445 | 100% |
| Oracle KV-delta Top-25% | 25% | 3.21× | 0.00000896 | 0.000340 | 100% |

相同 25% 预算下，ViT delta 的第二 token KL 比随机选择低约 63%，比 codec motion 低约 30%。Top-50% 只把平均第二 token KL 从 0.000164 降至 0.000138，prefill 加速却从 3.18× 降到 1.87×。Top-25% 因而成为当前三阶段默认档。

Oracle KV-delta 没有稳定优于 ViT delta。它按 36 层 K/V 平均变化能量选择 token，适合最小化张量重构误差，却不保证这些位置最影响问题答案。这个结果说明 selector 的目标不能只设为 KV-L2，还需要考虑问题相关性。

### 4.2 同次运行的三阶段端到端延迟

| 阶段 | Full | 当前两阶段 | 三阶段 Top-25% |
|---|---:|---:|---:|
| ViT trunk | 190.85 ms | 42.16 ms | 42.16 ms |
| 语言 prefill | 22,334.81 ms | 22,380.53 ms | **7,258.38 ms** |
| KV encode | — | 22.09 ms | 16.87 ms |
| Cache-read decode | 418.48 ms | 416.92 ms | 430.83 ms |
| **模型流水线合计** | **22,944.14 ms** | **22,861.70 ms** | **7,748.24 ms** |
| **相对 Full 加速** | 1.00× | 1.004× | **2.96×** |

三阶段相对当前两阶段加速 2.95×。两条视频分别得到 2.97× 和 2.95×，速度较稳定。Partial core 本身平均为 7,100.30 ms；加入 delta selector、M-RoPE 和非连续因果 mask 构造后为 7,258.38 ms，额外开销约 158 ms。

ViT 加速在联合运行中达到 4.53×，却只节省约 149 ms。Partial prefill 每帧节省约 15.1 s，是端到端收益的主要来源。Memory Reduce 编码和一次 decode 均未成为新瓶颈。

### 4.3 模块增量质量与全链质量必须分开

| 对比 | 第二 token 平均 KL | 最大 KL | Top-1 |
|---|---:|---:|---:|
| ViT-only vs Full | 0.001681 | 0.007616 | 100% |
| **Partial incremental vs 两阶段完整 prefill** | **0.000164** | **0.000563** | **100%** |
| Memory incremental on partial | 0.000565 | 0.002391 | 100% |
| 当前两阶段 vs Full | 0.001884 | 0.007877 | 100% |
| 三阶段 vs Full | 0.002690 | 0.013212 | 100% |

8 个 P-frame 的首 token、第二 token Top-1、Yes/No 选择和预期答案均保持一致。Partial 模块本身的第二 token 增量 KL 平均为 0.000164，最大为 0.000563；首 token 增量 KL 平均仅为 `1.03e-5`。这说明 Top-25% partial prefill 在当前短链上没有成为主要质量误差源。

全链三阶段平均 KL 高于两阶段，最大值也从 0.00788 升到 0.01321。最大尾部出现在 BalanceBeam P4：该帧仅 ViT-only KL 已为 0.00762，partial incremental 只有约 0.000030，Memory-on-partial incremental 为约 0.00108。误差经过后续 attention 后不是线性相加，最终被放大到 0.01321。这个样本表明，三阶段可用并不意味着上游 recursive ViT 与持久化 KV 的保护策略可以放松。

### 4.4 容量结果

| 容量项 | 两条五帧 GOP |
|---|---:|
| Dense BF16 视觉 KV | 151.88 MiB |
| Memory Reduce 后视觉 KV | 53.17 MiB |
| 压缩比 | 2.856× |
| 单流 ViT 活跃缓存 | 409.22 MiB |
| 单流 partial-prefill 活跃缓存 | 77.29 MiB |

两阶段与三阶段使用相同 token 分组和 bit 档，持久化字节完全相同。Partial prefill 新增约 77.29 MiB 活跃缓存，相当于现有 ViT 活跃缓存的 18.9%；两类活跃缓存合计约 486.5 MiB。视频流结束后它们均可释放，压缩后的历史 KV 继续保留。

## 5. 分析

### 5.1 为什么 Python/CPU 原型已经获得正收益

Qwen2.5-VL-3B 的语言层包含宽度较大的 Q/K/V 投影、输出投影和 gated MLP。469-token prompt 中有 432 个视觉 token。Top-25% refresh 后，视觉活动位置降至 108 个，加上全部 37 个文本位置，重型 token-wise 线性计算只覆盖约 31% 的原序列。

Partial attention 仍读取完整 K/V，因此没有按同样比例减少 Key 长度。当前序列只有 469 token，语言层主要成本来自投影与 MLP；减少 query/token-wise 计算已经足以让 Python 原型获得约 3× 加速。与早期 ViT 逐窗口原型不同，本实现每层只调用一次 SDPA，没有把不同视觉位置拆成大量小 kernel。

### 5.2 为什么保留完整 K/V 比输入 pruning 更适合当前系统

输入 pruning 同时缩短 query 和 K/V，理论上可能更快，却会让问题 token失去被删除位置的任务证据。Partial prefill 只缩短本帧需要更新的 query 集合，静态 Key/Value 仍留在原位置。它继承了 Block31-refresh 的完整场景语义，也真正减少了语言塔 prefill 计算。

这种设计的代价是必须维护逐层活跃缓存，并使用非连续因果 mask。它适合相邻帧高度相关、位置网格稳定的视频流，不适合任意两张无关图片之间直接复用。

### 5.3 ViT delta 已经从相关性信号变成可执行 selector

此前 ViT delta 与语言 KV change 的高相关性只能说明它具有排序能力。本阶段相同预算 A/B 进一步显示，ViT delta 的输出 KL 优于随机与 motion。它不仅预测张量变化，还能在当前问题上保留更有用的更新位置。

Oracle 结果提醒了 selector 的下一步方向：真实 KV change 不是最终语义目标。更合理的评分应由 ViT delta 提供低成本时间变化先验，再加入问题 embedding 或浅层语言 attention 保护静态但与任务相关的位置。

### 5.4 当前最重要的风险是跨阶段尾部，而不是均值

Partial incremental 均值较小，但三阶段总 KL 存在 0.0132 的尾部。该尾部由 recursive ViT、partial prefill 和 Memory Reduce 的非线性交互共同形成。固定 Top-25% 在短 GOP 中保持了答案，不代表可以无条件延长依赖链。

部署策略需要同时观察全局 ViT delta、codec residual energy、最近一次全量 anchor 距离和历史重构误差。当任一信号越界时，应依次升级为 Top-50%、完整语言 prefill 或新的 I/micro-anchor。质量保护应基于全链状态，而不是让三个模块各自固定比例运行。

### 5.5 当前实验的边界

当前只有两条视频、两个二选一问题和第二 token 分布。它没有覆盖多 token 生成、标准 VideoQA、OCR、静态物体问答、场景切换和长 GOP。语言塔在 CPU 上运行，GPU partial-query kernel 的实际收益仍未知。

Full 与两阶段 prefill 的单次计时仍存在数百毫秒波动，因两者 token 数相同，不应把这部分差值解释成算法收益。三阶段与完整 prefill 相差约 15 s，主结论不依赖该噪声；正式性能报告仍需要交错重复计时和中位数。

### 5.6 后续实验优先级

1. 扩展到现有四条 `I+4P` 视频，并加入多 token 生成和标准 VideoQA；
2. 增加 Top-10%、delta 能量自适应、问题相关性保护与 full-prefill 回退；
3. 构造 `I+P1+…+P15` 长链，联合验证 ViT、partial 和 Memory Reduce 的误差传播；
4. 把 BalanceBeam P4 这类高总 KL 帧作为回退策略的定向测试；
5. 在更大显存 GPU 上实现 packed partial-query 或 single-launch kernel，并报告 GPU TTFT；
6. 将 Full、两阶段和三阶段计时改为逐帧交错重复，记录峰值 CPU RAM、CUDA 显存和 cache 搬运时间。

当前最准确的阶段结论是：**ViT delta 引导的 Top-25% partial prefill 已在真实 Qwen2.5-VL-3B、真实 1728-patch 视频链上把语言 prefill 加速约 3.08×，并把三阶段模型流水线加速到 Full 的 2.96×。Partial 模块增量 KL 较小且未翻转任何 Top-1 或答案，但三阶段总分布仍存在由上游 ViT 与 Memory Reduce 交互放大的尾部；下一阶段应优先扩大质量测试和实现自适应回退，而不是直接把固定 25% 策略视为最终方案。**

## 6. 当前交付文件

- `experiments/delta_prefill_reuse/partial_prefill_core.py`：逐层 mixed-K/V partial prefill；
- `experiments/delta_prefill_reuse/run_probe.py`：selector 隔离实验；
- `experiments/delta_prefill_reuse/run_three_stage_end_to_end.py`：Full、两阶段、三阶段联合 A/B；
- `experiments/delta_prefill_reuse/test_partial_prefill_core.py`：mask、selector 和等价性测试；
- `experiments/delta_prefill_reuse/outputs/delta_prefill_probe_1728*.json`：两条 selector 实验原始结果；
- `experiments/delta_prefill_reuse/outputs/three_stage_end_to_end_1728_2clips.json`：三阶段联合原始结果；
- `experiments/delta_prefill_reuse/report.md`：早期两条视频的简要结果；
- `docs/codec_guided_partial_prefill_report.md`：本阶段完整报告。
