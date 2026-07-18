# 四视频端到端 VLM A/B

## 1. 实验目的

前面的实验只比较 ViT embedding。为确认差异能否传到语言模型，本轮使用完整 Qwen2.5-VL-3B 语言塔，对四个其他 UCF101 视频帧执行 Yes/No 强制选择推理。

每次 VLM 输入只有一张当前帧，合计四张图。上一帧只用于构造 ViT 缓存，不作为额外图片送入语言模型。

比较五种输入：

- **Full**：完整当前帧 baseline；
- **CodecSight**：ViT 前删除静态 patch，LLM 也只接收动态视觉 token；
- **Block31-selected**：前 31 层复用静态状态，第 31 个 full-attention block 全量融合，随后只把与 CodecSight 相同的动态 token 送入 LLM；
- **Block31-refresh**：相同的 block 31 融合，但将全部 54 个视觉 token 送入 LLM；
- **Copy-full**：复制上一帧静态区域后完整运行 ViT 和 LLM，作为质量上界。

Block31-selected 与 CodecSight 使用完全相同的 MV mask、视觉 token 数和保留 M-RoPE 坐标，因此是公平的 LLM token 预算比较。

## 2. 设备与执行方式

- RTX 3060 Laptop，6 GiB；
- 视觉塔使用 GPU，峰值分配 1.46 GiB；
- 视觉塔完成四张图后立即卸载；
- 完整 36 层语言塔约 4.8–5 GiB 权重，考虑 Windows 显存占用和工作区后自动选择 CPU，避免 OOM；
- 每个变体执行一次完整 LLM prefill，比较 Yes/No 概率及全词表 next-token 分布；
- 最多四张图的限制由脚本参数和运行时检查共同保证。

## 3. 回答结果

所有变体在四张图上都没有翻转最终 Yes/No，但置信度存在明显变化。表中概率是 baseline 所选答案的概率。

| 视频问题 | 动态 token 比例 | Full | CodecSight | Block31-selected | Block31-refresh |
|---|---:|---:|---:|---:|---:|
| ApplyLipstick：是否在打篮球？`No` | 24.1% | 99.87% | 93.01% | **99.49%** | 99.87% |
| BalanceBeam：是否在平衡木上？`Yes` | 7.4% | 91.59% | **59.07%** | 56.63% | 90.70% |
| BaseballPitch：是否在投球？`Yes` | 44.4% | 89.03% | 61.88% | **79.43%** | 89.90% |
| BenchPress：是否在化妆？`No` | 96.3% | 96.07% | 97.79% | **96.55%** | 96.46% |

Block31-refresh 在四张图上都接近完整 baseline。CodecSight 在两个正样本上置信度明显下降；Block31-selected 对 BaseballPitch 有明显改善，但在只剩 4 个视觉 token 的 BalanceBeam 上没有改善。

## 4. 全词表分布偏移

KL 越小，表示整个 next-token 分布越接近完整帧，而不只是 Yes/No 两个 token。

| 方法 | 平均 KL | 最大 KL | baseline 选项平均 log-prob 变化 |
|---|---:|---:|---:|
| CodecSight | 0.13316 | 0.27154 | -0.21328 |
| Block31-selected | **0.08538** | 0.30532 | **-0.14761** |
| Block31-refresh | **0.000472** | 0.001124 | +0.00127 |
| Copy-full | 0.000342 | 0.000780 | +0.00484 |

同 token 预算下，Block31-selected 的平均 KL 相对 CodecSight 降低约 36%，但最大 KL 更高，因为 BalanceBeam 极端压缩样本退化。它说明 full attention 融合通常能改善保留 token，却不能保证把所有被删除静态区域的信息压缩进极少数动态 token。

Block31-refresh 的平均 KL 比 CodecSight 低约 282 倍，几乎达到 Copy-full 上界。但它仍向 LLM 发送全部视觉 token，因此只节省 ViT 前 31 层计算，不节省 LLM prefill token。

## 5. 如何解释先前的巨大差距

先前“0.432 对 0.989”比较的是保留动态位置的 ViT embedding，并没有删除 Block31 的最终静态输出。在端到端推理中存在两个独立误差源：

1. **ViT 表示误差**：CodecSight 让动态 token 在 ViT 内失去静态上下文；Block31 通过缓存 K/V 和最后 full attention 修复了这一点。
2. **LLM 证据缺失**：若最终仍删除静态视觉 token，LLM 无法直接看到那些区域。即使保留 token 本身很准确，也不一定携带被删除区域的所有任务信息。

Block31-refresh 同时避免这两个误差，因此近乎无损；Block31-selected 只解决第一个，所以平均优于 CodecSight，但在极低 token 预算下仍会失败。

## 6. 当前结论

- 若研究目标主要是 **ViT 加速**，Block31-refresh 很有吸引力：四张图的端到端输出分布几乎与完整帧一致。
- 若还要像 CodecSight 一样减少 **LLM prefill token**，Block31-selected 平均更好，但目前不能称近乎无损。
- 7.4% token 的 BalanceBeam 说明 MV 动态性不等于任务相关性。静态目标和场景结构可能直接决定答案。
- 下一步需要在 block 31 后增加任务无关的静态摘要 token，或保留少量均匀背景/锚点 token，而不是只传 MV 动态 token。
- 四张图样本仍然很小；本轮证明的是机制差异能传到完整 LLM，而不是统计意义上的准确率结论。

## 7. 运行方式

```powershell
E:\anaconda\envs\cnn_vit\python.exe scripts\run_end_to_end_ab.py --max-samples 4
```

脚本：`scripts/run_end_to_end_ab.py`  
原始结果：`outputs/end_to_end_ab.json`
