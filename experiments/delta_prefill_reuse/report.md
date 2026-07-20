# 视觉差分能否直接减少语言塔 prefill：两条 1728-patch 视频的初步验证

## 从容量相关性走到真实逐层重算

前一轮实验已经确认，大图片会把 CodecCompass 的端到端瓶颈推向语言塔。1728 个 ViT patch 经 patch merge 后形成 432 个语言视觉 token，而整个 prompt 只有 469 个 token。当前两阶段系统虽然把 ViT 从约 203 ms 降至 50 ms，LLM prefill 仍需要约 23 s，端到端收益因此接近于零。

本轮实现了一个真实 Qwen2.5-VL-3B partial-prefill 原型。系统为上一帧保存 36 层视觉 hidden、Key 和 Value。当前 P-frame 只对 selector 命中的视觉位置重新执行 Q/K/V projection、attention output projection 和 MLP，所有文本位置始终重算。每个文本 query 仍按原始因果顺序读取完整 K/V，其中一部分来自当前帧更新，另一部分来自上一帧复用。视觉 token 没有从 prompt 中删除，M-RoPE 坐标也没有压缩或改写。

实验使用 ApplyEyeMakeup 与 BalanceBeam 两条严格 `I+P1+P2+P3+P4` 视频，前者的问题答案为 No，后者为 Yes。每条视频包含 4 个递归 P-frame，共形成 8 个 partial-prefill 观测。ViT 继续使用 recursive Block31 reuse；partial-prefill 的 Full 参考和所有 selector 共享相同的 ViT 输出，因此本轮质量差异只来自新增语言塔阶段。语言塔在 CPU 上执行，测试设备仍为 RTX 3060 Laptop GPU 主机。

## 正确性门槛先隔离了实现噪声

模型无关测试覆盖了 Top-K 映射、非连续 query 的原位置因果 mask，以及 tiny Qwen 模型上的等价性。对同一输入执行 100% refresh 时，partial forward 的 prompt K/V 和输出能够复现原生 full forward；对完全相同的前后帧执行 0% visual refresh 时，也能复现原生输出。

真实 Qwen smoke test 使用 216 patch。100% refresh 的首 token KL 为 0.00000116，第二 token KL 为 0.000146，Top-1 保持一致。这部分差异来自原生整序列 SDPA 与自定义非连续-query SDPA 的归约顺序，而不是 cache reuse。后续 1728-patch 结果因而不能把接近这一量级的 KL 全部解释成选择性复用误差。

## Top-25% delta refresh 把 prefill 缩短到约三分之一

两条 1728-patch 视频的 Full prefill 平均为 22.87 s。ViT delta 选择变化最大的 25% 视觉 token 后，partial prefill 平均为 7.20 s，实测加速 3.18×。50% refresh 平均为 12.20 s，加速降至 1.87×。当前 Python/CPU 原型已经兑现了大部分按 token 数估计的 3.6× 上限，说明 gather、混合 cache 和小矩阵计算没有吞掉主要收益。

| 策略 | 视觉 refresh | Prefill 加速 | 首 token 平均 KL | 第二 token 平均 KL | Top-1 / 二选一 |
|---|---:|---:|---:|---:|---:|
| 全部视觉 K/V 复用 | 0% | 10.98× | 0.0000252 | 0.000342 | 100% |
| **ViT delta Top-25%** | **25%** | **3.18×** | **0.0000103** | **0.000164** | **100%** |
| ViT delta Top-50% | 50% | 1.87× | 0.00000823 | 0.000138 | 100% |
| Codec motion Top-25% | 25% | 3.22× | 0.0000285 | 0.000235 | 100% |
| Random Top-25% | 25% | 3.18× | 0.00000955 | 0.000445 | 100% |
| Oracle KV-delta Top-25% | 25% | 3.21× | 0.00000896 | 0.000340 | 100% |

Top-50% 把第二 token 平均 KL 从 0.000164 降至 0.000138，改善约 16%，prefill 时间却从 7.20 s 增至约 12.20 s。以当前样本看，25% 是更合理的起始档。0% refresh 的速度达到 10.98×，且两个问题仍保持正确；它在 ApplyEyeMakeup 上的第二 token KL 为 0.000616，在 BalanceBeam 上却只有 0.0000678，跨视频波动明显。完全复用可以保留为极低变化帧的自适应档，不能据此固定用于所有 P-frame。

若把本轮 7.20 s prefill 与上一轮实测的 Reuse ViT、Memory Reduce 编码和 cache-read decode 拼接，三阶段流水线约为 7.75 s；对应 Full 流水线约为 23.48 s，估算端到端加速约 3.03×。这只是来自两次同机实验的组合估算，并非一次完整联合计时，不能替代下一轮真正的三阶段端到端运行。

## ViT delta 在相同预算下优于随机与 motion

相同 25% refresh 预算下，ViT delta 的第二 token 平均 KL 比随机选择低约 63%，比 codec motion 低约 30%。两条视频中的所有首 token Top-1、第二 token Top-1 和 Yes/No 选择均与 Full 一致。这组结果与此前“ViT delta 比 motion 更能预测语言 KV change”的相关性实验方向一致，而且这一次相关性已经转化为真实 partial-prefill 输出收益。

Oracle KV-delta 没有稳定成为最优 selector。ApplyEyeMakeup 上 oracle 的平均第二 token KL 为 0.000132，略好于 ViT delta 的 0.000145；BalanceBeam 上 oracle 升至 0.000547，反而明显差于 ViT delta 的 0.000183。原因并不矛盾：oracle 按 36 层 K/V 张量的平均变化能量排序，它是“重构变化最大的 token”的上界，却不是“最影响当前答案分布的 token”的上界。一个 token 的 K/V 变化很大，问题后缀未必会关注它。后续 selector 不宜直接训练成 KV-L2 回归器，更适合把 ViT delta、问题相关性和少量语言层 attention 组合起来。

## 77 MiB 活跃缓存换来了秒级 prefill 节省

432 个视觉 token 的逐层 hidden 与整条 prompt K/V 活跃缓存约为 77.24 MiB。它只保留上一帧，并使用 BF16；旧帧仍交给 Memory Reduce 做 INT4 residual 与低变化 token reuse。这个新增缓存约为现有 409.22 MiB ViT 活跃缓存的 18.9%，换取的 prefill 节省约为每帧 15.67 s。在当前 CPU 配置下，这个空间—时间交换明显划算。

活跃缓存和持久化历史必须继续分开。若下一帧 partial prefill 直接读取递归 INT4 重构 K/V，语言层选择性复用误差会与历史量化误差耦合；一旦质量下降，将无法判断应该增加 refresh token、提高量化精度还是缩短依赖链。

## 当前结果支持进入集成实验，但还不支持最终质量结论

第三阶段的核心机制已经成立：真实 Qwen 逐层 partial prefill 可以运行，Top-25% ViT delta 在两条 1728-patch 视频上获得约 3.18× prefill 加速，并在相同预算下优于随机与 codec motion。它不再只是 FLOPs 估算或 KV 相关性分析。

证据规模仍然很小。当前只有两条视频、两个二选一问题和两步 token 分布，没有多 token 生成、标准 VideoQA、场景切换或更长 GOP。Full 与 Partial 也没有交错重复计时；虽然两条视频的 delta25 分别得到 3.21× 和 3.14×，数值较稳定，正式性能结论仍应报告重复运行中位数。Partial 计时包含 36 层 decoder 与逐层 cache mixing，但没有包含一次性的 selector、M-RoPE 和非连续因果 mask 构造；这些操作在当前规模很小，正式联合 benchmark 仍应把它们纳入 TTFT。

下一轮最有价值的工作不是立即写专用 kernel，而是把 partial-prefill cache 接入现有 `run_combined_end_to_end.py`，形成一次运行内的 Full、两阶段和三阶段 A/B。质量侧增加 10% refresh、delta 能量自适应、问题相关性保护、多 token 生成和四条现有视频；系统侧交错计时，并测量三阶段峰值内存。若四条视频和长生成仍支持 Top-25% 档，再考虑 GPU packed query 或 single-launch 实现。
