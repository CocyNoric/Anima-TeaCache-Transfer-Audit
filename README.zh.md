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

### [`run.py`](run.py)

执行一次基础图像生成，并按 `outputs/output_<seed>_<num>.png` 保存，例如 `outputs/output_12123_1.png`。

### [`capture_timestep_l1_signals.py`](capture_timestep_l1_signals.py)

对单个 prompt 采集逐 timestep relative-L1 曲线，包括 input、timestep、modulated input、最终 output 和 block-stack residual。每次运行将生成图片、曲线图和 JSON 报告写入 `outputs/capture_timestep_l1_signals/<run_id>/`。

### [`analyze_teacache_proxy_correlation.py`](analyze_teacache_proxy_correlation.py)

读取 `prompts.txt` 批量分析 proxy 与 target 的相关性，计算 Pearson、Spearman、多项式拟合 R²，并将 JSON 汇总、排名图和散点图保存到新建的 `outputs/analyze_teacache_proxy_correlation/<run_id>/` 目录。

### [`coefficient.py`](coefficient.py)

早期 TeaCache 风格多项式系数拟合脚本。每次运行将 `fit_report.json` 和 residual 图写入 `outputs/coefficient/<run_id>/`。它可作为对照，但后续相关性审计结果表明，这些系数不应被解读为该模型上存在可靠 TeaCache proxy 的证据。

### [`run_with_teacache.py`](run_with_teacache.py)

实验性的 `CosmosTransformer3DModel.forward` monkey patch。main/plain 图片使用 `outputs/teacache_<on|off>_<seed>_<threshold>_<num>.png`；关闭 TeaCache 时 threshold 固定为 `0p000`。普通运行的报告直接写入 `outputs/run_with_teacache/runs/<run_id>/`，sweep 的 TeaCache 与 diffusion-signal 报告写入 `outputs/run_with_teacache/sweeps/<run_id>/report/`；sweep 图片与 `threshold_sweep_summary.json` 继续直接放在 sweep run-ID 目录。该脚本保留数值 JSON 数据，但不再生成 Matplotlib 图。它应保留为实验脚本，而不是已经验证的加速方案。

## 运行示例

```bash
.venv/Scripts/python.exe run.py
```

```bash
.venv/Scripts/python.exe capture_timestep_l1_signals.py
```

```bash
.venv/Scripts/python.exe analyze_teacache_proxy_correlation.py
```

## 仓库说明

- 新 JSON 报告会记录模型与 scheduler、CFG、正负提示词、seed、推理步数、尺寸以及相对 artifact 路径。
- 历史生成物保留在 `outputs/legacy/`；新运行使用上文说明的命名与 run-ID 目录。
- `outputs/` 是被 Git 忽略的本地生成数据；README 的代表图继续跟踪在 `assets/` 下。
- `Anima-Base-v1.0-Diffusers/` 包含模型权重，应保持本地-only。
- 本项目是一个经验性负结果报告，不是生产可用的推理加速库。
