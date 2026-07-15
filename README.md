# Anima TeaCache Transfer Audit

> Disclaimer: This project was completed with AI assistance. Due to the author's limited knowledge, the conclusions may be insufficient or incomplete.

This repository tests whether TeaCache's input-change proxy transfers to the local `Anima-Base-v1.0-Diffusers` image model.

References:

- TeaCache paper: [https://arxiv.org/abs/2411.19108](https://arxiv.org/abs/2411.19108)
- TeaCache repository: [https://github.com/ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache)

The current result is negative for direct transfer: on Anima, the timestep-embedding modulated noisy input does not track the final model output trend well. Other captured inputs also fail to consistently reflect the output trend. Since TeaCache relies on a cheap input-side signal to estimate output/residual changes before deciding whether cached outputs can be reused, this prerequisite is not supported in this experiment.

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
| dtype | torch.bfloat16 |

The scripts expect a local Diffusers model directory:

```text
Anima-Base-v1.0-Diffusers/
```

## Experiment setup

Main correlation run:

- prompts: first 100 lines from [`prompts.txt`](prompts.txt)
- inference steps: 30
- guidance scale: 1
- image size: 864 x 1536
- seeds: 10000 + prompt_index
- samples per signal: 2900 relative-L1 pairs
- model: local Anima Diffusers pipeline using `CosmosTransformer3DModel`

Proxy signals tested:

- raw noisy latent
- patch-embedded noisy token
- raw timestep
- temb
- embedded_timestep
- text embedding
- timestep-embedding modulated noisy input (`block0.norm1` output)

Targets tested:

- final transformer model output
- transformer block-stack residual

## Key result

### Per-timestep signal comparison

The single-prompt signal plot below compares the final model output, block-stack residual, the TeaCache-style timestep-embedding modulated noisy input, and several other candidate inputs.

![Per-timestep input signal comparison](assets/timestep_l1_signals_7.png)

Unlike the TeaCache paper's Open-Sora example, the green timestep-embedding modulated noisy input curve does not reliably follow the blue model-output curve on this Anima image model. The experiment also captures raw noisy latent, patch-embedded noisy token, timestep, `temb`, `embedded_timestep`, and text embedding; none of these inputs provides a consistently aligned trend with the final output. The block-stack residual behaves differently again, so it does not rescue the original one-dimensional proxy assumption.

### Batch correlation summary

Latest CFG=1 correlation summary:

### Target: final model output

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.4957 | -0.0049 | 0.7964 | 0.8554 |
| raw noisy latent | 0.5337 | -0.0051 | 0.7211 | 0.8495 |
| timestep | 0.7720 | 0.0135 | 0.8190 | 0.8337 |
| embedded timestep | 0.4696 | 0.0411 | 0.8420 | 0.7845 |
| temb | 0.7260 | 0.0704 | 0.8293 | 0.7440 |
| timestep-embedding modulated noisy input | 0.7453 | 0.0552 | 0.7657 | 0.7251 |

### Target: block-stack residual

| Proxy | Pearson | Spearman | poly R² | log-poly R² |
|---|---:|---:|---:|---:|
| patch noisy token | 0.6469 | 0.0506 | 0.8949 | 0.9015 |
| raw noisy latent | 0.6761 | 0.0491 | 0.8233 | 0.8793 |
| timestep | 0.9062 | 0.0757 | 0.9720 | 0.8759 |
| embedded timestep | 0.6283 | 0.1131 | 0.9606 | 0.8710 |
| temb | 0.8677 | 0.1443 | 0.9718 | 0.8612 |
| timestep-embedding modulated noisy input | 0.8767 | 0.1325 | 0.9589 | 0.8515 |

`text_embedding` is not useful as a timestep-to-timestep proxy because it is constant across denoising steps for a fixed prompt.

## Interpretation

TeaCache does not merely need a curve that can be fitted after the fact. Its cache decision assumes that a cheap input-side signal can estimate the change of the expensive model output or residual closely enough to identify cache-safe regions.

The per-timestep plots do not support that assumption for this Anima image model. The TeaCache-style timestep-embedding modulated noisy input does not track the final output trend as clearly as reported in the TeaCache paper's video examples, and the other captured inputs do not provide a better trend match. The batch scatter plots can still achieve high polynomial R², but that mainly shows that a global denoising trajectory can be fitted; it does not demonstrate that an input-side proxy is reliable enough for skip decisions here.

The timestep itself is highly predictive of residual magnitude, which further suggests that the fit is mostly scheduler/timestep-driven rather than content-proxy-driven.

## Conclusion

In this experiment, the prerequisite for directly applying TeaCache is not supported: no captured input signal, including the timestep-embedding modulated noisy input, reliably reflects the output/residual change trend on this Anima image model.

A cache method may still be possible, but it should not be presented as a successful TeaCache reproduction. More plausible directions are:

- timestep-aware fitting: `output_diff = f(input_diff, timestep)`
- segment-specific fitting for early/mid/late denoising
- conservative mid-stage-only skipping
- learned skip classification instead of one-dimensional thresholding

## Scripts

### [`run.py`](run.py)

Runs one baseline image generation and saves it as `outputs/output_<seed>_<num>.png`, for example `outputs/output_12123_1.png`.

### [`capture_timestep_l1_signals.py`](capture_timestep_l1_signals.py)

Runs one prompt and plots per-timestep relative-L1 curves for input, timestep, modulated input, final output, and block-stack residual signals. Each invocation writes the generated image, plot, and JSON report to `outputs/capture_timestep_l1_signals/<run_id>/`.

### [`analyze_teacache_proxy_correlation.py`](analyze_teacache_proxy_correlation.py)

Runs the batch proxy audit over `prompts.txt`, computes Pearson/Spearman/polyfit metrics, and saves the JSON summary, ranking chart, and scatter plots under a new `outputs/analyze_teacache_proxy_correlation/<run_id>/` directory.

### [`coefficient.py`](coefficient.py)

Earlier coefficient-fitting script modeled after TeaCache-style polynomial fitting. Each invocation writes `fit_report.json` and its residual plot to `outputs/coefficient/<run_id>/`. It is useful for comparison, but the later correlation audit shows why the fitted coefficients should not be interpreted as evidence of a reliable TeaCache proxy on this model.

### [`run_with_teacache.py`](run_with_teacache.py)

Experimental TeaCache-style monkey patch for `CosmosTransformer3DModel.forward`. Main/plain images use `outputs/teacache_<on|off>_<seed>_<threshold>_<num>.png`; an off run always uses `0p000`. Normal-run reports are written directly to `outputs/run_with_teacache/runs/<run_id>/`, while sweep TeaCache and diffusion-signal reports are written to `outputs/run_with_teacache/sweeps/<run_id>/report/`. Sweep images and `threshold_sweep_summary.json` remain directly under the sweep run-ID directory. The script saves numeric JSON data but no longer generates Matplotlib plots. Keep it as an experiment, not as a validated acceleration path.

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

- New JSON reports record model and scheduler details, CFG, prompts, negative prompt, seeds, inference steps, dimensions, and relative artifact paths.
- Historical generated artifacts are preserved under `outputs/legacy/`; new runs use the naming and run-ID layouts documented above.
- `outputs/` is local generated data and is ignored by Git; the representative README image remains tracked under `assets/`.
- `Anima-Base-v1.0-Diffusers/` should remain local-only because it contains model weights.
- The project is an empirical negative-result report, not a production acceleration library.
