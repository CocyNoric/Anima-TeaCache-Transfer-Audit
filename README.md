# Anima TeaCache Transfer Audit

> Disclaimer: This project was completed with AI assistance. Due to the author's limited knowledge, the conclusions may be insufficient or incomplete.

This repository tests whether TeaCache's input-change proxy transfers to the local `Anima-Base-v1.0-Diffusers` image model.

References:

- TeaCache paper: [https://arxiv.org/abs/2411.19108](https://arxiv.org/abs/2411.19108)
- TeaCache repository: [https://github.com/ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache)

The current result is negative: a fourth-order polynomial can fit pooled scatter plots with high R², but the scatter plots are U-shaped / banana-shaped / bifurcated and Spearman correlation is near zero. In other words, the fitted relationship is dominated by denoising timestep structure, not by a stable monotonic proxy suitable for TeaCache skip decisions.

## Test environment

Observed local environment:

| Item | Value |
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

The scripts expect a local Diffusers model directory:

```text
Anima-Base-v1.0-Diffusers/
```

## Experiment setup

Main correlation run:

- prompts: first 100 lines from [`prompt.txt`](prompt.txt)
- inference steps: 30
- guidance scale: 1
- image size: 864 x 1536
- seeds: `10000 + prompt_index`
- samples per signal: 2900 relative-L1 pairs
- model: local Anima Diffusers pipeline using `CosmosTransformer3DModel`

Proxy signals tested:

- raw noisy latent
- patch-embedded noisy token
- raw timestep
- `temb`
- `embedded_timestep`
- text embedding
- timestep-embedding modulated noisy input (`block0.norm1` output)

Targets tested:

- final transformer model output
- transformer block-stack residual

## Key result

Latest CFG=1 correlation summary:

### Target: final model output

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.4957 | -0.0049 | 0.7964 | 0.8554 |
| raw noisy latent | 0.5337 | -0.0051 | 0.7211 | 0.8495 |
| timestep | 0.7720 | 0.0135 | 0.8190 | 0.8337 |
| embedded timestep | 0.4696 | 0.0411 | 0.8420 | 0.7845 |
| `temb` | 0.7260 | 0.0704 | 0.8293 | 0.7440 |
| timestep-embedding modulated noisy input | 0.7453 | 0.0552 | 0.7657 | 0.7251 |

### Target: block-stack residual

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.6469 | 0.0506 | 0.8949 | 0.9015 |
| raw noisy latent | 0.6761 | 0.0491 | 0.8233 | 0.8793 |
| timestep | 0.9062 | 0.0757 | 0.9720 | 0.8759 |
| embedded timestep | 0.6283 | 0.1131 | 0.9606 | 0.8710 |
| `temb` | 0.8677 | 0.1443 | 0.9718 | 0.8612 |
| timestep-embedding modulated noisy input | 0.8767 | 0.1325 | 0.9589 | 0.8515 |

`text_embedding` is not useful as a timestep-to-timestep proxy because it is constant across denoising steps for a fixed prompt.

## Interpretation

High polynomial R² alone is not enough for TeaCache. TeaCache skip decisions need a roughly monotonic proxy:

```text
small input change -> small output/residual change
large input change -> large output/residual change
```

The observed scatter plots do not satisfy this. They form U-shaped / banana-shaped / bifurcated manifolds, while Spearman correlations remain close to zero. This means a polynomial can trace the global denoising trajectory, but the proxy does not reliably rank safe vs unsafe timesteps.

The timestep itself is highly predictive of residual magnitude, which further suggests that the fit is mostly scheduler/timestep-driven rather than content-proxy-driven.

## Conclusion

TeaCache's original one-dimensional proxy, especially the timestep-embedding modulated noisy input, does not directly transfer to this Anima image model.

A cache method may still be possible, but it should not be presented as a successful TeaCache reproduction. More plausible directions are:

- timestep-aware fitting: `output_diff = f(input_diff, timestep)`
- segment-specific fitting for early/mid/late denoising
- conservative mid-stage-only skipping
- learned skip classification instead of one-dimensional thresholding

## Scripts

### [`run.py`](run.py)

Runs one baseline image generation and saves the image to `output/`.

### [`capture_timestep_l1_signals.py`](capture_timestep_l1_signals.py)

Runs one prompt and plots per-timestep relative-L1 curves for input, timestep, modulated input, final output, and block-stack residual signals.

### [`analyze_teacache_proxy_correlation.py`](analyze_teacache_proxy_correlation.py)

Runs the batch proxy audit over `prompt.txt`, computes Pearson/Spearman/polyfit metrics, and saves scatter plots plus a ranking chart.

Output directory:

```text
output/teacache_proxy_correlation/
```

Important outputs:

```text
proxy_correlation_summary.json
proxy_correlation_ranking.png
scatter_model_output_residual_vs_time_embedding_modulated_noisy_input.png
scatter_model_output_residual_vs_patch_noisy_token.png
```

### [`coefficient.py`](coefficient.py)

Earlier coefficient-fitting script modeled after TeaCache-style polynomial fitting. It is useful for comparison, but the later correlation audit shows why the fitted coefficients should not be interpreted as evidence of a reliable TeaCache proxy on this model.

### [`run_with_teacache.py`](run_with_teacache.py)

Experimental TeaCache-style monkey patch for `CosmosTransformer3DModel.forward`. Keep it as an experiment, not as a validated acceleration path.

## Run examples

```bash
.venv/Scripts/python.exe run.py
```

```bash
.venv/Scripts/python.exe capture_timestep_l1_signals.py
```

```bash
.venv/Scripts/python.exe analyze_teacache_proxy_correlation.py
```

## Repository notes

- `output/` contains experiment artifacts and may be kept for reporting.
- `Anima-Base-v1.0-Diffusers/` should remain local-only because it contains model weights.
- The project is an empirical negative-result report, not a production acceleration library.
