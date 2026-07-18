# Window 复用与 full-attention 刷新点实验

## 1. 本轮测试的两条路线

### 路线 A：按窗口逐层复用

这是目前结构上最一致的方案：

- 只要一个 window 内存在动态 patch，就重算该窗口内全部 token；
- 完全静态的 window 逐层复用上一帧 hidden 和 K/V；
- full-attention 层只为活动窗口生成 query，但活动 query 仍读取“活动窗口当前 K/V + 静态窗口缓存 K/V”的全局上下文；
- 静态窗口的输出继续复用上一帧。

这里的缓存来自上一张已经处理过的参考帧，不应永远固定为 GOP 开头的 I-frame。I-frame 负责初始化或强制刷新，之后应沿 P-frame 递推更新。

### 路线 B：在某个 full-attention 层全量同步

这是用户提出的刷新点方案：

1. 在刷新点之前，动态位置使用当前帧状态，静态位置逐层读取上一帧缓存；
2. 到指定 full-attention 层时，所有 token 全量执行 attention 和 MLP；
3. full attention 将动态变化重新融合到完整空间；
4. 此后的 ViT 层恢复普通全量计算，不再复用缓存。

Qwen 的四个 full-attention block 是 7、15、23、31。本轮全部测试。

同时比较两种刷新前粒度：

- **Patch prefix**：只重算 MV 选中的 `2×2` patch 组；
- **Window prefix**：只要 window 内有一个动态 patch，就重算整个 window。

## 2. Window mask 会发生空间膨胀

当前 P 帧共有 54 个 patch 组。不同 MV 阈值下：

| MV 阈值 | 动态 patch 组比例 | 活动 window 比例 |
|---:|---:|---:|
| 0.25 px | 79.6% | 100% |
| 1.0 px | 46.3% | 100% |
| 2.0 px | 13.0% | 44.4% |

这说明“按窗口复用”虽然符合局部 attention 的真实依赖，但保守扩张可能迅速覆盖整个画面。0.25 和 1.0 阈值下，没有任何完全静态 window 可以跳过；只有较激进的 2.0 阈值产生了 55.6% 静态窗口。

因此未来 mask 不应只看动态 patch 数，还必须报告活动 window 数。对于 window attention 模型，后者才更接近真实可跳过计算量。

## 3. 路线 A：按窗口逐层复用

在 2.0 px 阈值下，13.0% patch 动态、44.4% window 活动：

- 最终动态组余弦相似度：0.990 左右；
- 平均相对 L2：0.151；
- 理想计算上限：约 2.25×。

作为对照：

- 完整复制上一帧静态输入后跑普通 ViT：余弦相似度 0.9905；
- CodecSight 直接删除静态 patch：余弦相似度 0.432。

因此按窗口逐层复用几乎保持了完整复制输入的质量，明显优于直接删除。这条路线的主要问题不是表示误差，而是活动窗口膨胀以及 partial-query kernel 的实现效率。

## 4. 路线 B：full-attention 全量刷新

### 按 patch 复用到刷新点

2.0 px 阈值、13.0% 动态比例：

| 全量刷新层 | 最终余弦相似度 | 平均相对 L2 | 理想加速上限 |
|---:|---:|---:|---:|
| Block 7 | 0.9881 | 0.1605 | 1.24× |
| Block 15 | 0.9883 | 0.1692 | 1.69× |
| Block 23 | 0.9884 | 0.1725 | 2.67× |
| Block 31 | **0.9889** | **0.1603** | **6.38×** |

结果支持“刷新越晚，理论收益越高”的判断，而且单步质量没有随刷新点后移而明显恶化。最后一个 full attention 才全量刷新，在本样本中甚至略优于 block 15/23。

这并不意味着 block 31 永远最优。当前只测相邻单步 P 帧，尚未测试多个 P-frame 递归传播。长链中，前 31 层一直使用递推缓存，误差可能逐帧积累。

### 按窗口复用到刷新点

| 全量刷新层 | 最终余弦相似度 | 理想加速上限 |
|---:|---:|---:|
| Block 7 | 0.9904 | 1.14× |
| Block 15 | **0.9907** | 1.35× |
| Block 23 | 0.9897 | 1.66× |
| Block 31 | 0.9896 | 2.17× |

按窗口版本质量略好，但因为动态 mask 从 13.0% 膨胀到 44.4%，理论收益显著低于按 patch 版本。

## 5. RTX 3060 原型延迟

使用八时间步、1728 patches 测试。完整复制输入并执行普通 ViT 的中位延迟为 196.1 ms。

| 策略 | 原型延迟 | 相对普通 ViT |
|---|---:|---:|
| 按窗口逐层复用 | 280.4 ms | 0.70× |
| Patch prefix → block 7 刷新 | 204.5 ms | 0.96× |
| Patch prefix → block 15 刷新 | 220.8 ms | 0.89× |
| Patch prefix → block 23 刷新 | 230.6 ms | 0.85× |
| Patch prefix → block 31 刷新 | 229.4 ms | 0.85× |
| Window prefix → block 7 刷新 | 213.5 ms | 0.92× |
| Window prefix → block 31 刷新 | 279.1 ms | 0.70× |

当前实际速度与理论趋势相反：复用层数越多，Python 逐窗口 SDPA 的小 kernel 越多，因此越慢。这不是算法 FLOPs 增加，而是实现没有使用 packed varlen kernel。

普通 ViT 和 CodecSight compact 路径都能把 token 整理成连续张量，用一个成熟 kernel 执行；当前 cache-reuse 原型则需要 `短 Q × 完整 KV`，并对不同窗口分别索引、scatter。若没有 fused 实现，理论节省无法变成墙钟收益。

所以表中的原型延迟只用于暴露 kernel 瓶颈；判断架构潜力应看质量与理想计算量，不能把当前 Python 延迟当作最终速度。

## 6. 两条路线如何选择

### 更稳健：Window prefix + 中间 full 刷新

例如 block 15 或 23 刷新：

- 动态窗口在浅层得到完整局部建模；
- 静态窗口可跳过一部分前缀；
- 中间 full attention 全量同步，阻止缓存误差继续传播；
- 质量最容易控制。

代价是 window mask 膨胀，理想收益约 1.35–1.66×。

### 更激进：Patch prefix + 最后 full 刷新

- 前 31 层只更新少量动态 patch；
- block 31 全量融合后再做 merger；
- 单步质量仍约 0.989；
- 理论上限最高，达到约 6.38×。

风险是动态 patch 所在窗口的其他 token 在前 31 层没有随局部上下文更新，而且多帧递推误差未知。

### 当前推荐的研究顺序

1. 先做多 P-frame 闭环链，比较 block 15、23、31 三个刷新点的误差积累；
2. 同时记录 patch 动态率和 window 活动率；
3. 质量稳定后实现一次 packed launch 的 `Q_dynamic × KV_full` kernel；
4. 最终让刷新点由 GOP 位置、动态比例或 cache drift 自适应选择，而不是固定在某一层。

## 7. 当前判断

- 用户提出的 full 刷新思路成立，且刷新越晚的理论收益确实越高。
- 单步实验中，block 31 刷新的质量没有比中间刷新差，结果很乐观。
- 按窗口复用更符合局部 attention 结构，但 mask 膨胀可能使其退化为完整计算。
- 按 patch 复用更有性能潜力，但必须通过多帧闭环验证累计误差。
- 下一阶段最关键的问题已经从“单帧表示能否接近”转为“递归缓存能否跨多个 P-frame 保持稳定”。

原始结果见 `outputs/window_refresh_architectures.json` 和 `outputs/window_refresh_architectures_t8.json`。
