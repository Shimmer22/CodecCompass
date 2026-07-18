# CodecSight（现名 CoStream）ViT 前端探索结论

## 1. 结论先行

截至 2026-07-17，没有找到作者公开的实现。论文、第一作者主页和常见代码索引都只提供论文链接；论文虽然说明原型基于 vLLM 0.11.0、ViT 适配约 3000 行 Python，但没有给出仓库或 commit。因而本目录是依据论文细节完成的独立行为复现，不是官方复现。

对本次两个问题，结论是：

1. **零散的空间区块本身不会迫使 GPU 执行低效的稀疏 attention。** 论文先把被选 patch 收集（gather）成较短的连续张量，再执行普通 dense attention，最后恢复空间位置。GPU 看到的是短而稠密的序列。不过，短序列会让 kernel 启动、MLP、归一化和 gather/scatter 等固定开销占比变大，所以 FLOPs 降幅明显大于实际延迟降幅。
2. **与完整解码帧的 ViT 特征相比，直接删 token 的分布偏移很大；复制上一帧静态区域明显更接近 baseline。** 在本次 P 帧上，论文默认的 0.25 像素阈值保留 79.6% patch 组。最终 ViT 特征的平均余弦相似度为：compact 0.818、zero padding 0.798、复制上一帧 0.998。也就是说，复制在质量上非常乐观，但若仍让全部 token 跑完整 ViT，就没有计算收益。

总体判断是**性能可行、表示质量需谨慎**。CodecSight 的工程方向成立，但“MV 静态”并不等于“可以无损拿掉 attention 上下文”。论文报告的最终任务 F1 下降较小，不能推导出中间 ViT 表示也接近完整帧。

## 2. 论文究竟怎样处理稀疏 patch

论文早期标题是 *CodecSight: Leveraging Video Codec Signals for Efficient Streaming VLM Inference*，arXiv 当前标题已经改为 *CoStream: Codec-Guided Resource-Efficient System for Video Streaming Analytics*，二者都是 arXiv:2604.06036。

它并非把完整二维网格送进 ViT，再用 attention mask 屏蔽静态位置。实际流程是：

1. 从 H.264 码流取得运动向量（MV）；默认阈值是 0.25 像素；
2. 把 MV block 映射到 ViT patch 网格；
3. 若模型后续会把 `2×2` patches 合成一个视觉 token，则四个 patch 中任意一个动态，就保留整组；
4. ViT 只处理被选 patch，随后把输出恢复到原空间布局，再执行模型原有的空间投影；
5. 只有动态组对应的投影 token 进入 LLM。

这里的“patch merge”是视觉编码器末端的空间压缩：例如四个相邻 patch 原本各有一个特征，模型把它们拼接或投影成一个给 LLM 使用的视觉 token。保留完整的 `2×2` 组，是为了不破坏这个原生操作。

论文理论上把 MV 与运动补偿残差合并成 mask，但 NVDEC 无法直接输出 residual，默认实现令 residual 权重为 0，实际只使用 MV。完整帧仍被 NVDEC 解码并在 GPU 上预处理。

## 3. 实验设计

### 模型与输入

- 本地缓存的 Qwen2.5-VL-3B-Instruct 视觉编码器；
- RTX 3060 Laptop GPU，FP16；
- Qwen ViT 共 32 层，其中 7、15、23、31 层为 full attention，其余为 window attention；
- 本地 UCF101 H.264 视频，通过 PyAV/FFmpeg 的 `export_mvs` 读取真实码流 MV；
- 视觉网格为 `12×18=216` patches，Qwen 每 `2×2` patches 合成一组，共 54 组。

### 四种输入

- **Full baseline**：当前 P 帧所有 patch 正常进入 ViT；
- **Compact**：只保留 MV 选中的组，形成短的 dense 序列；
- **Zero**：保留完整序列长度，但未选 patch 的 patch embedding 置零；
- **Copy**：保留完整序列长度，未选 patch 使用上一帧同位置的 patch embedding。

比较只在被 MV 选中的动态组上进行。这样测到的不是“被删除位置自然没有输出”，而是保留下来的动态区块因为 attention 上下文改变，最终特征偏离 baseline 多少。

另做长序列合成实验：重复同一视觉内容，只改变总 patch 数与保留率，用来隔离 full attention 序列长度对延迟的影响。

## 4. GPU 结果

### 单帧真实 MV

ApplyEyeMakeup 第 11 帧是 P 帧，共 478 个 MV。完整 ViT 主干中位延迟为 41.83 ms。

| MV 阈值 | 保留比例 | Compact 延迟 | 加速 |
|---:|---:|---:|---:|
| 0.25 px | 79.6% | 36.76 ms | 1.14× |
| 1.0 px | 46.3% | 35.80 ms | 1.17× |
| 2.0 px | 13.0% | 31.12 ms | 1.34× |
| 4.0 px | 1.9% | 33.82 ms | 1.24× |

最后一行反而比保留 13% 更慢，说明极短序列已进入固定开销主导区间。不能用理论 attention FLOPs 直接预测延迟。

另一个负样本也应保留：BabyCrawling 第 1 个预测帧在 0.25、1、2、4 像素四个阈值下全部保留 54/54 组，完全没有裁剪空间。这表明固定 MV 阈值强烈依赖视频内容、编码器搜索策略和 GOP 结构。

### 序列变长后

| 原始 patch 数 | 保留 74% | 保留 50% | 保留 26% | 保留 13% |
|---:|---:|---:|---:|---:|
| 216 | 1.00× | 1.21× | 1.29× | 1.32× |
| 432 | 1.17× | 1.46× | 1.44× | 1.78× |
| 864 | 1.25× | 1.58× | 2.14× | 2.66× |
| 1728 | 1.25× | 1.59× | 2.23× | 3.64× |

因此，对问题 1 的准确回答是：**不会因为空间 mask 零散就天然变慢，因为实现会先压紧；但 token 较少时 GPU 利用率下降，收益会饱和。长序列的 full attention 反而最能从压短序列中受益。**

## 5. 与完整帧 baseline 的特征差距

| 阈值 | 保留比例 | 方法 | 平均余弦相似度 | 平均相对 L2 |
|---:|---:|---|---:|---:|
| 0.25 px | 79.6% | Compact | 0.818 | 0.598 |
|  |  | Zero | 0.798 | 0.618 |
|  |  | Copy | **0.998** | **0.073** |
| 1.0 px | 46.3% | Compact | 0.561 | 0.993 |
|  |  | Zero | 0.542 | 1.081 |
|  |  | Copy | **0.991** | **0.132** |
| 2.0 px | 13.0% | Compact | 0.432 | 1.263 |
|  |  | Zero | 0.518 | 1.402 |
|  |  | Copy | **0.990** | **0.149** |

Compact 的偏差来自保留 token 不再看到静态背景；Zero 虽保留位置，却引入训练时罕见的大量零 embedding，并且零 token 仍参与 softmax 归一化。Copy 保留了自然图像的上下文，且相邻帧静态区域本来就高度相似，因此明显更接近完整当前帧。

需要强调：Copy 本轮仍计算了全部 ViT token，所以它只是质量上界，不是加速方案。下一步有价值的方向是“静态特征复用 + 少量全局刷新”，而不是简单 padding。可以考虑在每个 full-attention 层前后设置刷新点：window-attention 层只更新动态窗口，full-attention 层周期性运行完整上下文，测量质量与延迟的折中。

## 6. 复现可信度与边界

- 自定义 full 路径与 Transformers 原生 Qwen ViT 做过逐元素校验：最大绝对误差 0，平均余弦相似度 1.0；因此 compact 结果不是权重或层顺序加载错误。
- 当前比较的是最终 ViT embedding，不是最终 VLM 回答。embedding 差距大不必然等于任务 F1 同幅下降。
- Qwen2.5-VL-3B 与论文使用的 InternVL3-14B、Qwen3-VL-32B 不同；本实验用于验证机制，不声称复现论文绝对数字。
- 当前只对一个有裁剪空间的 P 帧做精细质量 A/B，并用另一个高运动样本记录负结果。跨视频统计、GOP 内 mask 累积与最终问答应在下一阶段补齐。
- 延迟只含 ViT blocks 与原生 patch merger，不含解码、预处理、patch embedding 和 LLM。论文的 2.61× 是系统级消融结果，不能与本表单帧 ViT 数字直接等同。

## 7. 来源

- [arXiv 论文页](https://arxiv.org/abs/2604.06036)
- [论文 HTML：方法与实现细节](https://arxiv.org/html/2604.06036)
- [第一作者主页：仅列 Paper / arXiv，未列代码](https://yulinzou.github.io/)
- [CatalyzeX 条目：显示 Request Code](https://www.catalyzex.com/paper/costream-codec-guided-resource-efficient)

本地原始结果见 `outputs/vit_probe.json`、`outputs/vit_probe_applyeyemakeup_f11.json` 和 `outputs/sequence_scaling.json`。
