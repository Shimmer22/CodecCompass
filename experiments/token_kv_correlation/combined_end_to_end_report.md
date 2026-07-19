# Block31-refresh + ViT 排序 KV 压缩：端到端组合实验

## 1. 组合方式

本实验把当前两个原型真正串联起来：

1. **ViT 加速**：I-frame 完整计算；P-frame 使用优化后的递归 Block31 复用。前 31 个视觉 block 只更新 codec 动态 patch，最后一个 full-attention block 刷新完整空间，并输出固定的 54 个视觉 token。
2. **Memory Reduce**：根据相邻 Block31 full 输出的 ViT token 差分排序。Top-75% token 保存 INT4 KV residual，Bottom-25% 直接复用上一张已经重构的 KV。

对照组为每个 P-frame 完整运行 ViT，并保存完整 BF16 语言视觉 KV。两条路径使用相同的 54-token LLM prompt，不通过减少 LLM token 数获得额外收益。

四条视频均为严格 `I+P1+P2+P3+P4`，共 16 个 P-frame。问题包含两个正样本与两个负样本：平衡木、棒球投掷应回答 Yes；化妆视频问“是否打篮球”、卧推视频问“是否化妆”应回答 No。

## 2. 测量口径

### 速度

模型流水线时间包含：

- patch embedding 之后的 ViT trunk 和 patch merger；
- CPU 上的 36 层语言模型 prefill；
- 组合路径的 KV residual 编码与重构；
- 固定一个续写 token 后的一次真实 cache-read decode。

视频解码、图像预处理和 patch embedding 未计入，因为两条路径完全相同。语言塔放在 CPU 是当前 6 GiB GPU 原型的安全配置，因此该数字不代表全 GPU 部署的最终吞吐。

### 准确度与输出分布

首个答案 token 在 prefill 末端产生，此时 KV 尚未被压缩，因此它只测 ViT 加速模块的影响。随后固定输入完整 baseline 选择的第一个 token，再比较第二个 token 的全词表分布；第二步才同时包含 ViT 与 Memory Reduce 误差。

为分离误差来源，还单独比较：

- Full → Block31 exact KV；
- Full → Block31 + 压缩重构 KV；
- Block31 exact KV → Block31 重构 KV，即 Memory Reduce 的增量误差。

### 内存

持久化内存按实际 packed residual、FP16 scale、token index 和 BF16 anchor 统计。另单独报告 Block31 为跨帧计算保留的运行时 hidden/KV cache；这部分不是历史语言 KV，不能混成一个数字。

## 3. 速度结果

| 项目 | 完整基线 | 两模块组合 |
|---|---:|---:|
| ViT trunk | 36.80 ms | **30.79 ms** |
| ViT 局部加速 | 1.00× | **1.196×** |
| LLM prefill | 4571.42 ms | 4564.40 ms |
| KV residual 编码 | 0 ms | 5.45 ms |
| 一步 cache read | 267.89 ms | 315.53 ms |
| 模型流水线总计 | **4876.12 ms** | **4916.16 ms** |
| 端到端相对速度 | **1.00×** | **0.992×** |

ViT 每帧节省约 6.0 ms，但 CPU LLM prefill 占 4.57 秒，局部收益被完全淹没。再加上 residual 编码、cache 替换和 decode 波动，组合路径最终慢约 40 ms，即 **0.8%**。

因此当前实现不能声称端到端加速。若只看视频摄取、暂不执行 cache-read decode，两条路径基本持平；组合路径的核心收益不是当前墙钟时间，而是历史 KV 容量。

## 4. 准确度与分布结果

### 4.1 强制选择准确率

16 个 P-frame 上：

- 完整基线标签准确率：100%；
- 组合路径标签准确率：100%；
- 组合路径与 baseline 选择一致率：100%。

按视频聚合的正确答案置信度：

| 视频 | 标签 | Full | Combined |
|---|---:|---:|---:|
| ApplyEyeMakeup，问是否打篮球 | No | 99.79% | 99.79% |
| BalanceBeam | Yes | 91.31% | 89.58% |
| BaseballPitch | Yes | 87.53% | 86.99% |
| BenchPress，问是否化妆 | No | 95.29% | 96.83% |

没有答案翻转，但 BalanceBeam 和 BaseballPitch 的平均置信度略降。

### 4.2 输出分布

| 分布比较 | 平均 KL | 最大 KL |
|---|---:|---:|
| 首 token：Full → Block31 | 0.00249 | 0.01479 |
| 第二 token：Full → 完整组合 | 0.01016 | 0.07921 |
| 第二 token：Full → Block31 exact KV | 0.01317 | 0.10432 |
| **Memory Reduce 增量** | **0.000634** | **0.001702** |

最大的组合偏移出现在 BalanceBeam P3，第二 token KL 为 0.079。该样本的 Block31-only KL 本身已经达到 0.104，而 Memory Reduce 增量只有 0.0017。因此风险主要来自递归 ViT cache，不是 Top-75% INT4/Bottom-25% 复用策略。

完整组合的平均 KL 偶尔小于 Block31-only，不表示量化改善了模型；只是两个近似误差方向部分抵消。Memory Reduce 是否安全应看它相对 Block31 exact KV 的增量 KL。

总体判断是：**单 token 强制选择稳定，多 token 分布已经出现需要重视的 ViT 链式漂移。** 在更长生成、长 GOP 或复杂问答上不能直接推断无损。

## 5. 内存结果

四条五帧 GOP 合计：

| 项目 | Full | Combined |
|---|---:|---:|
| 持久化语言视觉 KV | 37.97 MiB | **13.37 MiB** |
| 压缩比 | 1.00× | **2.84×** |
| 持久化节省 | — | **64.8%** |

Block31 另外需要约 **51.15 MiB/活跃视频流** 的运行时 ViT hidden/KV cache。当前视觉运行峰值为 1.49 GiB，模型权重仍占主要部分。

对只有五帧的短片，51 MiB 运行缓存大于节省下来的历史语言 KV；但运行缓存大小近似固定，而历史 KV 随帧数线性增长。按本实验每帧平均节省量估算，约存储 **42 帧** 后，持久化 KV 节省即可抵消一个活跃流的 ViT 运行缓存。流结束后该运行缓存还可以释放，压缩历史继续保留。

## 6. 结论与下一步

当前组合方案的三维结论是：

- **速度：不成立。** ViT 局部 1.20×，模型流水线整体 0.992×；CPU LLM prefill 是绝对瓶颈。
- **准确度：短答案成立，长生成有风险。** 16/16 强制选择不翻转，但第二 token 最大 KL 达 0.079，风险主要来自递归 Block31。
- **内存：明确成立。** 历史视觉 KV 达到 2.84×、64.8% 节省；超过约 42 帧后可覆盖活跃 ViT cache 开销。

因此更准确的定位是：**这是一个有效的长视频内存模式，还不是端到端加速模式。**

下一轮优先级：

1. 给 Block31 增加每 4 帧 full refresh，重点复测 BalanceBeam P3/P4 的 KL；
2. 在全 GPU 或服务化语言 prefill 下重新测速度，单独测量压缩后 RAM/磁盘到 GPU 的传输收益；
3. 扩展到多 token 生成和 forced-choice QA 概率，而不只是一轮 cache read；
4. 对场景变化或 ViT 全局差分过大的帧回退到完整 ViT + 统一 INT4。

## 7. 产物

- `run_combined_end_to_end.py`：两模块组合探针；
- `plot_combined_end_to_end.py`：速度、KL、内存图；
- `outputs/combined_end_to_end.json`：16 个 P-frame 的逐项结果；
- `figures/combined_end_to_end_summary.*`：三维汇总图。
