# Anima TeaCache 迁移审计

> 免责声明：本项目在 AI 辅助下完成；由于本人知识尚浅，结论可能存在不充分之处。

本项目测试 TeaCache 的 input-change proxy 是否能迁移到本地 `Anima-Base-v1.0-Diffusers` 图片模型。

参考资料：

- TeaCache 论文：[https://arxiv.org/abs/2411.19108](https://arxiv.org/abs/2411.19108)
- TeaCache 仓库：[https://github.com/ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache)

当前结论是：TeaCache 的直接迁移在本实验中没有得到支持。在 Anima 上，timestep-embedding modulated noisy input 不能很好地跟随最终 model output 的变化趋势；其他被捕捉的输入信号也没有稳定反映 output 趋势。由于 TeaCache 依赖一个廉价的 input-side signal 来估计 output/residual change，并据此判断是否可以复用 cache，因此这个前提在当前实验中不成立。

## 测试环境

本地测试环境如下：

| 项目 | 值 |
|---|---|
| OS | Windows 11 |
| Python | 3.13.14 |
| GPU | NVIDIA GeForce RTX 4060 Ti |
| CUDA | 13.0 |
| PyTorch | 2.12.1+cu130 |
| diffusers | 0.39.0 |
| transformers | 5.13.0 |
| NumPy | 2.4.4 |
| Matplotlib | 3.11.0 |
| dtype | `torch.bfloat16` |

脚本默认需要本地 Diffusers 模型目录：

```text
Anima-Base-v1.0-Diffusers/
```

## 实验设置

主要相关性实验配置：

- prompts：读取 [`prompts.txt`](prompts.txt) 前 100 行
- inference steps：30
- guidance scale：1
- 图像尺寸：864 x 1536
- seed：`10000 + prompt_index`
- 每个信号样本数：2900 个相邻 timestep relative-L1 pair
- 模型：本地 Anima Diffusers pipeline，transformer 为 `CosmosTransformer3DModel`

测试的 proxy 信号：

- 原始 noisy latent
- patch-embedded noisy token
- 原始 timestep
- temb
- embedded_timestep
- text embedding
- timestep-embedding modulated noisy input，即 `block0.norm1` 输出

测试的 target 信号：

- 最终 transformer model output
- transformer block-stack residual

## 核心结果

### 逐 timestep 信号对比

下图比较了最终 model output、transformer block-stack residual、TeaCache 风格的 timestep-embedding modulated noisy input，以及其他候选输入信号。

![逐 timestep 输入信号对比](assets/timestep_l1_signals_7.png)

与 TeaCache 论文中 Open-Sora 示例不同，在这个 Anima 图片模型上，绿色的 timestep-embedding modulated noisy input 曲线不能稳定跟随蓝色的 model output 曲线。实验同时捕捉了原始 noisy latent、patch-embedded noisy token、timestep、`temb`、`embedded_timestep` 和 text embedding；这些输入信号也没有一个能稳定反映最终 output 的变化趋势。block-stack residual 的趋势也与最终 output 存在差异，因此也无法挽救原始一维 proxy 假设。

### 批量相关性结果

最新 CFG=1 相关性结果如下。

### Target：最终 model output

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.4957 | -0.0049 | 0.7964 | 0.8554 |
| raw noisy latent | 0.5337 | -0.0051 | 0.7211 | 0.8495 |
| timestep | 0.7720 | 0.0135 | 0.8190 | 0.8337 |
| embedded timestep | 0.4696 | 0.0411 | 0.8420 | 0.7845 |
| temb | 0.7260 | 0.0704 | 0.8293 | 0.7440 |
| timestep-embedding modulated noisy input | 0.7453 | 0.0552 | 0.7657 | 0.7251 |

### Target：block-stack residual

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.6469 | 0.0506 | 0.8949 | 0.9015 |
| raw noisy latent | 0.6761 | 0.0491 | 0.8233 | 0.8793 |
| timestep | 0.9062 | 0.0757 | 0.9720 | 0.8759 |
| embedded timestep | 0.6283 | 0.1131 | 0.9606 | 0.8710 |
| temb | 0.8677 | 0.1443 | 0.9718 | 0.8612 |
| timestep-embedding modulated noisy input | 0.8767 | 0.1325 | 0.9589 | 0.8515 |

`text_embedding` 对固定 prompt 来说在 denoising 过程中基本不变，因此不适合作为 timestep-to-timestep change proxy。

## 结果解读

TeaCache 需要的不只是事后可以被曲线拟合的数据。它的 cache 决策依赖一个廉价的 input-side signal，用它近似估计昂贵的 model output 或 residual 的变化，从而判断哪些阶段可以安全复用 cache。

当前逐 timestep 曲线不支持这个前提。在这个 Anima 图片模型上，TeaCache 风格的 timestep-embedding modulated noisy input 并没有像论文视频示例中那样清晰追踪最终 output 趋势；其他捕捉到的输入信号也没有提供更好的趋势匹配。批量散点图虽然可以得到较高 polynomial R²，但这更多说明整体 denoising 轨迹可以被拟合，并不能说明某个 input-side proxy 足够可靠，可以用于跳步决策。

此外，timestep 本身对 residual magnitude 有很强预测能力，这进一步说明拟合结果主要由 scheduler/timestep 阶段驱动，而不是由内容相关的 input proxy 驱动。

## 结论

在本实验中，直接应用 TeaCache 的前提没有得到支持：包括 timestep-embedding modulated noisy input 在内，没有一个被捕捉的输入信号能可靠反映 Anima 图片模型上的 output/residual change 趋势。

缓存方法仍然可能存在，但不应将当前结果描述为成功复现 TeaCache。更合理的后续方向包括：

- timestep-aware fitting：`output_diff = f(input_diff, timestep)`
- 按 early / mid / late denoising 阶段分段拟合
- 只在中段进行保守 skip
- 使用学习式 skip classifier，而不是一维阈值

## 脚本说明

仓库最终保留 5 个独立 Python 入口。各脚本的生成参数都集中暴露在配置区，并在适用的 report 中记录实际值；原始实验默认使用 30 个推理步、`864×1536`、CUDA bfloat16 和同一条 negative prompt。修改 CFG、steps、尺寸、dtype 或 device 后属于不同实验，不应与历史 CFG 1/4 图表直接混为同一结果。各入口不会导入其他项目根目录 Python 文件。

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
.venv/Scripts/python.exe run.py
.venv/Scripts/python.exe run_with_teacache.py
.venv/Scripts/python.exe capture_timestep_l1_signals.py
.venv/Scripts/python.exe get_coefficient_and_analyze.py
.venv/Scripts/python.exe benchmark_teacache_quality.py
```

## 仓库说明

- JSON report 会记录模型与 scheduler、CFG、正负提示词、seed、推理步数、尺寸、相对 artifact 路径、进度与失败信息。
- 上文图片是历史实验结果；本次脚本整合没有在 CFG 4 下重新运行 GPU 实验。
- 现有本地生成物保持不动。`outputs/` 被 Git 忽略，README 的代表图继续跟踪在 `assets/` 下。
- `Anima-Base-v1.0-Diffusers/` 包含模型权重，应保持本地-only。
- 本项目是一个经验性负结果报告，不是生产可用的推理加速库。
