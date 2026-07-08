# Anima TeaCache 迁移审计

> 免责声明：本项目在 AI 辅助下完成；由于本人知识尚浅，结论可能存在不充分之处。

本项目测试 TeaCache 的 input-change proxy 是否能迁移到本地 `Anima-Base-v1.0-Diffusers` 图片模型。

参考资料：

- TeaCache 论文：[https://arxiv.org/abs/2411.19108](https://arxiv.org/abs/2411.19108)
- TeaCache 仓库：[https://github.com/ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache)

当前结论是负面的：四阶多项式可以在汇总散点上得到较高 R²，但散点图呈现 U 形、弯月形、双分叉或 banana-shape，且 Spearman 相关性接近 0。也就是说，拟合主要捕捉的是 denoising timestep 的阶段性轨迹，而不是一个适合 TeaCache 跳步决策的稳定单调 proxy。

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

- prompts：读取 [`prompt.txt`](prompt.txt) 前 100 行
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
- `temb`
- `embedded_timestep`
- text embedding
- timestep-embedding modulated noisy input，即 `block0.norm1` 输出

测试的 target 信号：

- 最终 transformer model output
- transformer block-stack residual

## 核心结果

最新 CFG=1 相关性结果如下。

### Target：最终 model output

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.4957 | -0.0049 | 0.7964 | 0.8554 |
| raw noisy latent | 0.5337 | -0.0051 | 0.7211 | 0.8495 |
| timestep | 0.7720 | 0.0135 | 0.8190 | 0.8337 |
| embedded timestep | 0.4696 | 0.0411 | 0.8420 | 0.7845 |
| `temb` | 0.7260 | 0.0704 | 0.8293 | 0.7440 |
| timestep-embedding modulated noisy input | 0.7453 | 0.0552 | 0.7657 | 0.7251 |

### Target：block-stack residual

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.6469 | 0.0506 | 0.8949 | 0.9015 |
| raw noisy latent | 0.6761 | 0.0491 | 0.8233 | 0.8793 |
| timestep | 0.9062 | 0.0757 | 0.9720 | 0.8759 |
| embedded timestep | 0.6283 | 0.1131 | 0.9606 | 0.8710 |
| `temb` | 0.8677 | 0.1443 | 0.9718 | 0.8612 |
| timestep-embedding modulated noisy input | 0.8767 | 0.1325 | 0.9589 | 0.8515 |

`text_embedding` 对固定 prompt 来说在 denoising 过程中基本不变，因此不适合作为 timestep-to-timestep change proxy。

## 结果解读

高 polynomial R² 本身不足以说明 TeaCache proxy 成立。TeaCache 跳步决策需要的是近似单调关系：

```text
input change 小 -> output/residual change 小
input change 大 -> output/residual change 大
```

但当前观察到的散点图并不满足这个条件。散点呈现 U 形、弯月形、双分叉或 banana-shape，同时 Spearman 相关性接近 0。这说明多项式可以拟合整体 denoising 轨迹，却不能可靠地区分哪些 timestep 适合跳过、哪些不适合跳过。

此外，timestep 本身对 residual magnitude 有很强预测能力，这进一步说明拟合结果主要由 scheduler/timestep 阶段驱动，而不是由内容相关的 input proxy 驱动。

## 结论

TeaCache 原始的一维 proxy，尤其是 timestep-embedding modulated noisy input，并不能直接迁移到这个 Anima 图片模型上。

缓存方法仍然可能存在，但不应将当前结果描述为成功复现 TeaCache。更合理的后续方向包括：

- timestep-aware fitting：`output_diff = f(input_diff, timestep)`
- 按 early / mid / late denoising 阶段分段拟合
- 只在中段进行保守 skip
- 使用学习式 skip classifier，而不是一维阈值

## 脚本说明

### [`run.py`](run.py)

执行一次基础图像生成，并将图片保存到 `output/`。

### [`capture_timestep_l1_signals.py`](capture_timestep_l1_signals.py)

对单个 prompt 采集逐 timestep relative-L1 曲线，包括 input、timestep、modulated input、最终 output 和 block-stack residual。

### [`analyze_teacache_proxy_correlation.py`](analyze_teacache_proxy_correlation.py)

读取 `prompt.txt` 批量分析 proxy 与 target 的相关性，计算 Pearson、Spearman、多项式拟合 R²，并保存散点图和排名图。

输出目录：

```text
output/teacache_proxy_correlation/
```

重要输出：

```text
proxy_correlation_summary.json
proxy_correlation_ranking.png
scatter_model_output_residual_vs_time_embedding_modulated_noisy_input.png
scatter_model_output_residual_vs_patch_noisy_token.png
```

### [`coefficient.py`](coefficient.py)

早期 TeaCache 风格多项式系数拟合脚本，可作为对照。但后续相关性审计结果表明，这些系数不应被解读为该模型上存在可靠 TeaCache proxy 的证据。

### [`run_with_teacache.py`](run_with_teacache.py)

实验性的 `CosmosTransformer3DModel.forward` monkey patch。保留为实验脚本，而不是已经验证的加速方案。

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

- `output/` 中包含实验图表和报告，可以保留用于结果展示。
- `Anima-Base-v1.0-Diffusers/` 包含模型权重，应保持本地-only。
- 本项目是一个经验性负结果报告，不是生产可用的推理加速库。
