# Anima TeaCache 迁移审计

[English](README.md) | **简体中文**

> 免责声明：本项目在 AI 辅助下完成；由于本人知识尚浅，结论可能存在不充分之处。

## 摘要

我们在 Anima 上成功复现了 TeaCache 的特征采集、系数拟合和 residual caching 流程。在当前测试中，推荐使用 `rel_l1_thresh=0.045`，可获得约 1.42× 加速。然而实验发现，TeaCache 的一维多项式 proxy 在 Anima 上存在显著的 timestep-dependent branching：去噪前期，相近的 proxy 值可能对应差异很大的 residual 变化。阈值升高后，这会导致前期去噪步骤被错误跳过，并引起明显的图像质量退化。因此，TeaCache 的基本机制可以在 Anima 上复现，但其原始性能结论不能直接迁移。

参考资料：

- TeaCache 论文：[https://arxiv.org/abs/2411.19108](https://arxiv.org/abs/2411.19108)
- TeaCache 仓库：[https://github.com/ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache)

## 一、环境准备

本次测试环境如下：

| 项目 | 值 |
|---|---|
| OS | Ubuntu 22.04 |
| Python | 3.12.3 |
| GPU | NVIDIA GeForce RTX 4090 D |
| NVIDIA 驱动 | 580.76.05 |
| CUDA | 13.0 |
| PyTorch | 2.12.1+cu130 |
| diffusers | 0.39.0 |
| transformers | 5.13.0 |
| NumPy | 2.4.4 |
| Matplotlib | 3.11.0 |
| dtype | `torch.bfloat16` |

下载 [circlestone-labs/Anima-Base-v1.0-Diffusers](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers)，并将模型放到仓库根目录：

```text
Anima-Base-v1.0-Diffusers/
```

## 二、系数拟合

本节使用 [`get_coefficient_and_analyze.py`](get_coefficient_and_analyze.py) 完成信号采集、系数拟合和 timestep 分析。按照 TeaCache 论文的做法，脚本在 `CosmosTransformer3DModel.transformer_blocks[0].norm1` 上注册 forward hook，将 `norm1` 前向输出中的第一个张量精确定义为 **timestep-embedding modulated noisy input**，并把它作为输入侧 proxy。拟合目标是 **transformer block-stack residual**，即最后一个 transformer block 的输出减去第一个 transformer block 的输入。脚本分别计算这两个张量在相邻去噪调用之间的 relative L1：

```text
relative_L1(current, previous)
= mean(abs(current - previous)) / (mean(abs(previous)) + 1e-8)
```

随后，以 modulated-input relative L1 为 `x`、block-stack residual relative L1 为目标，拟合四次多项式：

```text
f(x) = 5.384132316664225 x^4
     - 11.928685653412527 x^3
     + 10.35436059683138 x^2
     - 1.3839768671010075 x
     + 0.07568899807366443
```

从整体结果看，拟合分数较高：全部 transition rows 的 `R²=0.934`，逐 timestep 均值的 `R²=0.966`。

![TeaCache residual 系数拟合](assets/get_coefficient_and_analyze/20260716T073730669807Z/residual_polynomial_fitting_log.png)

但是，将同一批样本按 target timestep 着色后可以看到，这个关系并不是稳定的一维映射。去噪前期的样本形成了不同分支：相近的 modulated-input change 可以对应差异明显的 residual change。

![按 target timestep 着色的 TeaCache proxy](assets/get_coefficient_and_analyze/20260716T073730669807Z/scatter_colored_by_timestep.png)

因此，该多项式更擅长拟合中后期去噪轨迹，却不能准确描述逐步缓存决策所依赖的前期映射关系。第四部分将进一步分析这一问题。

其他输入—输出相关性研究图片保留在 [`assets/get_coefficient_and_analyze/20260716T073730669807Z/`](assets/get_coefficient_and_analyze/20260716T073730669807Z/) 中，不在 README 内展示；如有需要，请直接前往该路径查看。

## 三、质量与延迟验证

本节使用 [`run_with_teacache.py`](run_with_teacache.py) 执行 TeaCache threshold sweep 并生成固定 prompt/seed 的逐阈值对比图；表中的 25-case 聚合延迟与质量指标由 [`benchmark_teacache_quality.py`](benchmark_teacache_quality.py) 计算。每个阈值都与关闭 TeaCache 的 baseline 对比，并严格复用相同的 prompt、negative prompt、seed、scheduler、30 个推理步、CFG 4.0、`864×1536` 分辨率和 bfloat16 dtype。

下文汇总的归档视觉 sweep 与 25-case benchmark 均使用第二部分拟合得到的系数。脚本配置区允许修改参数，因此对于这些归档结果，应以各次运行实际记录的配置为准，而不是以当前源码中的默认配置为准。

| rel_l1_thresh | latency (s) | speedup | PSNR (dB) | SSIM | LPIPS |
|---:|---:|---:|---:|---:|---:|
| 0.00 (baseline) | 14.73 | 1.00× | ∞ | 1.000 | 0.0000 |
| 0.020 | 14.70 | 1.00× | ∞ | 1.000 | 0.0000 |
| 0.025 | 14.70 | 1.00× | ∞ | 1.000 | 0.0000 |
| 0.030 | 13.76 | 1.07× | 36.88 | 0.987 | 0.0068 |
| 0.035 | 13.17 | 1.12× | 35.37 | 0.983 | 0.0096 |
| 0.040 | 12.35 | 1.19× | 33.10 | 0.976 | 0.0160 |
| 0.045 | 10.40 | 1.42× | 22.72 | 0.875 | 0.1261 |
| 0.050 | 8.63 | 1.71× | 15.87 | 0.705 | 0.3271 |
| 0.055 | 8.51 | 1.73× | 15.79 | 0.704 | 0.3289 |
| 0.060 | 8.41 | 1.75× | 15.79 | 0.704 | 0.3288 |
| 0.065 | 8.17 | 1.80× | 15.81 | 0.704 | 0.3289 |
| 0.070 | 8.03 | 1.83× | 15.81 | 0.704 | 0.3292 |
| 0.075 | 7.95 | 1.85× | 15.82 | 0.705 | 0.3296 |
| 0.080 | 7.61 | 1.93× | 15.82 | 0.705 | 0.3301 |
| 0.085 | 7.55 | 1.95× | 15.82 | 0.705 | 0.3304 |
| 0.090 | 7.07 | 2.08× | 15.71 | 0.707 | 0.3376 |
| 0.095 | 6.48 | 2.27× | 15.23 | 0.692 | 0.3641 |
| 0.100 | 6.12 | 2.41× | 13.31 | 0.628 | 0.4558 |
| 0.150 | 4.71 | 3.13× | 12.25 | 0.592 | 0.5119 |
| 0.200 | 4.22 | 3.49× | 11.62 | 0.570 | 0.5523 |

### 低阈值区间：baseline–0.045

![baseline 至 threshold 0.045 对比](assets/run_with_teacache/sweeps/20260716T090252624901Z/sweep_contact_sheet-1.png)

`0.020` 和 `0.025` 与 baseline 一致，说明此时尚未形成有效跳步；从 `0.030` 到 `0.040`，图像主体、构图和细节基本保持稳定，同时加速逐步增加。`0.045` 开始出现可见偏移，但仍保留主体结构，是速度与质量之间最后一个可用的折中点。

### 中阈值区间：0.050–0.095

![threshold 0.050 至 0.095 对比](assets/run_with_teacache/sweeps/20260716T090252624901Z/sweep_contact_sheet-2.png)

从 `0.050` 开始，人物姿态、头部角度和局部细节发生明显变化；随后到 `0.095`，图像在同一退化状态附近波动，继续提高阈值主要增加速度，并未恢复与 baseline 的一致性。这对应表中 `0.045` 到 `0.050` 的质量断崖。

### 高阈值区间：0.100–0.200

![threshold 0.100 至 0.200 对比](assets/run_with_teacache/sweeps/20260716T090252624901Z/sweep_contact_sheet-3.png)

在 `0.100` 以上，随着阈值继续升高，人物姿态、构图、服饰和花束细节都发生大幅漂移；`0.150` 和 `0.200` 已不能视为对 baseline 的近似复现。此区间虽然达到 2.41×–3.49× 加速，但代价是严重的图像一致性损失。

综合推荐如下：

- **综合推荐：`0.045`** — 加速约 1.42×；适合可以接受一定可见质量损失、同时希望获得明确加速的场景。
- **保守推荐：`0.040`** — 加速约 1.19×，但保真度明显更高：PSNR `33.10` dB、SSIM `0.976`、LPIPS `0.0160`。
- **激进推荐：`0.085`** — 加速约 1.95×，但质量已经下降到 PSNR `15.82` dB、SSIM `0.705`、LPIPS `0.3304`；仅适用于吞吐优先级显著高于保真度的场景。

`0.045` 到 `0.050` 之间呈现的是质量断崖，而不是平滑的速度—质量权衡，这与前期 skip 决策不稳定的现象一致。

## 四、问题分析

为了确认问题是否只来自 norm1 输出，[capture_timestep_l1_signals.py](capture_timestep_l1_signals.py) 在多个位置注册 hook，共采集 9 类信号：最终 model output、block-stack residual、原始 noisy latent、patch-embedded noisy token、原始 timestep、temb、embedded_timestep、text embedding，以及第一个 block 的 timestep-embedding modulated noisy input。

![逐 timestep 信号对比](assets/capture_timestep_l1_signals/20260716T135656416411Z/timestep_l1_signals.png)

图例中的 `model_output_residual` 是脚本对本文所述 **block-stack residual** 使用的信号键名，具体定义为最后一个 transformer block 的输出减去第一个 transformer block 的输入。

这里需要关注的目标是 **block-stack residual**，而不是单纯的最终 model output，因为 TeaCache 在跳步时实际复用并加回的是 transformer block stack 的 residual。结果显示，所有输入侧信号都不能很好地反映 residual 在去噪前期的变化趋势。modulated noisy input 和其他多个候选信号主要跟随了后期上升趋势，却遗漏了前期重要的 residual change。这正是迁移问题的核心：全局四次多项式可以拟合整体轨迹，但仅凭 proxy 值无法判断样本属于哪个 timestep 分支；较大的前期样本方差又使同一个 proxy 值可能对应多个 residual-change magnitude。

当阈值升高时，累计拟合分数可能低估前期 residual change，从而错误地复用 cache。这解释了为何延迟持续降低的同时，质量会在某个阈值附近突然恶化。因此，TeaCache 原始的一维 proxy 不能可靠地直接迁移到 Anima；要形成更实用的 Anima 专用方法，至少需要引入 timestep-aware 或分阶段拟合，并对前期缓存采用更保守的规则。

## 五、结论

TeaCache 在 Anima 上仍能呈现 timestep progression、`norm1` proxy change 与 block-stack residual change 之间的整体相关趋势，但这种关系并不是稳定的一维映射。显著的 timestep-dependent branching 和较大的前期样本方差会使全局多项式低估重要的早期 residual change；阈值较高时，模型会错误跳过本应完整计算的去噪步骤，最终导致明显的图像质量退化。

本项目成功复现了 TeaCache 的基本机制，包括特征采集、系数拟合、residual caching、阈值扫描和质量评估。在当前配置下，`0.045` 是实测的综合折中点，可获得约 1.42× 加速；若更重视图像质量，则建议使用 `0.040`。TeaCache 的原始性能结论不能未经说明地直接迁移到 Anima，后续更合理的方向是 timestep-aware fitting、early/mid/late 分段拟合，或仅在保守阶段启用缓存。

## 六、脚本说明

仓库最终保留 5 个独立 Python 入口。各脚本的生成参数都集中暴露在配置区，并在适用的 report 中记录实际值；原始实验默认使用 30 个推理步、`864×1536`、CUDA bfloat16 和同一条 negative prompt。

### [`run.py`](run.py)

最小化的单图基础生成入口。它写入 `outputs/output_<seed>_<num>.png`，有意不引入 run ID 或 JSON report。

### [`run_with_teacache.py`](run_with_teacache.py)

实验性的 `CosmosTransformer3DModel.forward` TeaCache monkey patch。普通运行保持现有 `outputs/teacache_<on|off>_<seed>_<threshold>_<num>.png` 命名，report 直接写入 `outputs/run_with_teacache/runs/<run_id>/`；关闭 TeaCache 时使用 `0p000`。

Sweep 模式先生成一张 TeaCache-off baseline，再用相同 prompt 和 seed 按升序生成去重后的 threshold。Sweep PNG 与 `threshold_sweep_summary.json` 继续直接位于 `outputs/run_with_teacache/sweeps/<run_id>/`，逐 threshold TeaCache 与 diffusion-signal report 继续位于其中的 `report/`。`save_contact_sheet` 可额外生成 baseline 在最左侧、带文字表头的横向拼图。该入口仍是实验工具，不代表已经验证的加速方案。

### [`capture_timestep_l1_signals.py`](capture_timestep_l1_signals.py)

捕捉同一组 9 类信号，并绘制按 generation 等权聚合的逐 step relative-L1 均值。将 `CONFIG["mode"]` 设为 `"fixed"` 时，只使用配置中的单个 prompt 和 seed，完全不读取 `prompts.txt`；设为 `"random"` 时，从提示词文件有放回抽样并生成随机 seed，count 可为任意正整数，默认 50。Fixed 模式保存 `generated_image.png`，random 模式默认不保存每次生图结果。

### [`get_coefficient_and_analyze.py`](get_coefficient_and_analyze.py)

对选中的 prompts 只执行一次 GPU 采样，并从同一批对齐的 scalar transition rows 派生三组结果：可配置阶数的 TeaCache 多项式系数拟合、7 个 proxy × 2 个 target 的 Pearson/Spearman/poly/log-poly 审计，以及 timestep 着色和 within-step 分析。它替代原先分开的 coefficient、correlation 和 timestep-coloring 脚本。

### [`benchmark_teacache_quality.py`](benchmark_teacache_quality.py)

以每个 case 只生成一次的 TeaCache-off baseline 为基准，评估 TeaCache candidates。它支持 fixed/random prompt+seed 和 single/sweep threshold。每个 candidate 都复用完全相同的 prompt、negative prompt、seed、scheduler、steps、CFG、尺寸和 dtype，并记录 PSNR、Gaussian SSIM、AlexNet LPIPS、FULL/SKIP 决策、耗时、聚合图和可选的 baseline-first 横向拼图。

质量评估依赖 `torchmetrics[image]==1.8.2`。LPIPS 第一次运行可能下载 AlexNet 权重，后续使用本地缓存；缺少依赖或下载失败时，脚本会先写入 failed `report/report.json` 再终止，绝不会静默漏掉 LPIPS。

后 3 个入口统一使用以下目录；PNG 直接放在 run ID 根目录，JSON 单独放入 `report/`：

```text
outputs/<script_stem>/<run_id>/
├── *.png
└── report/
    └── report.json
```

## 运行示例

```bash
python run.py
python run_with_teacache.py
python capture_timestep_l1_signals.py
python get_coefficient_and_analyze.py
python benchmark_teacache_quality.py
```

## 七、仓库说明

- JSON report 会记录模型与 scheduler、CFG、正负提示词、seed、推理步数、尺寸、相对 artifact 路径、进度与失败信息。
- `Anima-Base-v1.0-Diffusers/` 包含模型权重，应保持本地-only。
- 本项目是一个经验性负结果报告，不是生产可用的推理加速库。

[CocyNoric/ComfyUI-Anima-TeaCache](https://github.com/CocyNoric/ComfyUI-Anima-TeaCache) 使用的是本研究早期拟合得到的系数。由于本仓库后续进行了重构并统一了研究流程，早期的拟合过程目前难以直接通过现有代码复现，但以下拟合系数依旧可用：

```python
[
    16.440769544691957,
    -21.14123745515793,
    13.006701290921894,
    -1.6731977662609427,
    0.08632681059623949,
]
```

## 八、致谢

感谢 [TeaCache](https://github.com/ali-vilab/TeaCache) 作者公开论文与开源实现，为本项目的复现和迁移审计提供了基础。
