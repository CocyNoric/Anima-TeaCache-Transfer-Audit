# Anima TeaCache Transfer Audit

**English** | [简体中文](README.zh.md)

> Disclaimer: This project was completed with AI assistance. Due to the author's limited knowledge, the conclusions may be insufficient or incomplete.

## Abstract

We reproduced TeaCache's feature collection, coefficient fitting, and residual caching workflow on Anima. With the recommended `rel_l1_thresh=0.045`, the method reaches a 1.42× speedup in the current benchmark. However, the experiment also reveals pronounced timestep-dependent branching in TeaCache's one-dimensional polynomial proxy: during early denoising, similar proxy values can correspond to substantially different residual changes. At higher thresholds, this causes early denoising steps to be skipped incorrectly and image quality to degrade sharply. The core TeaCache mechanism can therefore be reproduced on Anima, but its original performance conclusions do not transfer directly.

References:

- TeaCache paper: [https://arxiv.org/abs/2411.19108](https://arxiv.org/abs/2411.19108)
- TeaCache repository: [https://github.com/ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache)

## 1. Environment setup

Observed test environment:

| Item | Value |
|---|---|
| OS | Ubuntu 22.04 |
| Python | 3.12.3 |
| GPU | NVIDIA GeForce RTX 4090 D |
| NVIDIA driver | 580.76.05 |
| CUDA | 13.0 |
| PyTorch | 2.12.1+cu130 |
| diffusers | 0.39.0 |
| transformers | 5.13.0 |
| NumPy | 2.4.4 |
| Matplotlib | 3.11.0 |
| dtype | `torch.bfloat16` |

Download [circlestone-labs/Anima-Base-v1.0-Diffusers](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers) and place it in the repository root as:

```text
Anima-Base-v1.0-Diffusers/
```

## 2. Coefficient fitting

This section uses [`get_coefficient_and_analyze.py`](get_coefficient_and_analyze.py) for signal collection, coefficient fitting, and timestep analysis. Following the TeaCache paper, the script registers a forward hook on `CosmosTransformer3DModel.transformer_blocks[0].norm1`. The first tensor returned by `norm1` is treated as the **timestep-embedding modulated noisy input** and used as the input-side proxy. The fitting target is the **transformer block-stack residual**, defined as the output of the last transformer block minus the input to the first transformer block. For both tensors, the script computes relative L1 changes between adjacent denoising calls:

```text
relative_L1(current, previous)
= mean(abs(current - previous)) / (mean(abs(previous)) + 1e-8)
```

It then fits a degree-4 polynomial from the modulated-input relative L1 value `x` to the block-stack residual relative L1 value:

```text
f(x) = 5.384132316664225 x^4
     - 11.928685653412527 x^3
     + 10.35436059683138 x^2
     - 1.3839768671010075 x
     + 0.07568899807366443
```

The aggregate fit appears strong (`R²=0.934` for all transition rows and `R²=0.966` for per-timestep means):

![TeaCache residual coefficient fit](assets/get_coefficient_and_analyze/20260716T073730669807Z/residual_polynomial_fitting_log.png)

However, coloring the same samples by target timestep reveals that the relationship is not a stable one-dimensional mapping. Early denoising samples form separate branches: similar modulated-input changes can correspond to very different residual changes.

![TeaCache proxy colored by target timestep](assets/get_coefficient_and_analyze/20260716T073730669807Z/scatter_colored_by_timestep.png)

The polynomial therefore captures the middle and late denoising trajectory better than it captures the early-stage relationship needed for reliable per-step cache decisions. Section 4 examines this failure mode in more detail.

Additional input-output correlation figures are retained under [`assets/get_coefficient_and_analyze/20260716T073730669807Z/`](assets/get_coefficient_and_analyze/20260716T073730669807Z/). They are not displayed in this README; access that path directly if they are needed.

## 3. Quality and latency validation

This section uses [`run_with_teacache.py`](run_with_teacache.py) to run the TeaCache threshold sweep and produce fixed-prompt/fixed-seed comparisons. The 25-case aggregate latency and quality metrics in the table are computed by [`benchmark_teacache_quality.py`](benchmark_teacache_quality.py). Every threshold is compared with a TeaCache-disabled baseline using the same prompt, negative prompt, seed, scheduler, 30 inference steps, CFG 4.0, `864×1536` resolution, and bfloat16 dtype.

The archived visual sweep and 25-case benchmark summarized below both used the fitted coefficients from Section 2. The scripts expose editable configuration blocks, so the configuration recorded for each archived run—not current source defaults—is the source of truth for those results.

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

### Low thresholds: baseline–0.045

![Baseline through threshold 0.045](assets/run_with_teacache/sweeps/20260716T090252624901Z/sweep_contact_sheet-1.png)

Thresholds `0.020` and `0.025` match the baseline, indicating that they do not yet produce effective skipping. From `0.030` through `0.040`, the subject, composition, and details remain largely stable while speedup grows gradually. Visible drift begins at `0.045`, but the main structure is still retained, making it the last usable speed–quality compromise.

### Mid thresholds: 0.050–0.095

![Threshold 0.050 through 0.095](assets/run_with_teacache/sweeps/20260716T090252624901Z/sweep_contact_sheet-2.png)

At `0.050`, the pose, head angle, and local details change abruptly. Through `0.095`, the image fluctuates around the same degraded state: increasing the threshold mainly adds speed and does not recover agreement with the baseline. This is the visual counterpart of the quality cliff between `0.045` and `0.050` in the table.

### High thresholds: 0.100–0.200

![Threshold 0.100 through 0.200](assets/run_with_teacache/sweeps/20260716T090252624901Z/sweep_contact_sheet-3.png)

Above `0.100`, the pose, composition, clothing, and bouquet details drift substantially as the threshold rises; `0.150` and `0.200` can no longer be considered close reconstructions of the baseline. Although this range reaches 2.41×–3.49× speedup, it does so at the cost of severe image-consistency loss.

Recommended operating points:

- **Balanced: `0.045`** — 1.42× speedup. This is the overall recommendation when some visible quality loss is acceptable.
- **Conservative: `0.040`** — 1.19× speedup with much stronger fidelity (`33.10` dB PSNR, `0.976` SSIM, `0.0160` LPIPS).
- **Aggressive: `0.085`** — 1.95× speedup, but quality has already collapsed to `15.82` dB PSNR, `0.705` SSIM, and `0.3304` LPIPS; use only when throughput matters substantially more than fidelity.

The transition between `0.045` and `0.050` is a quality cliff rather than a smooth trade-off, which is consistent with unstable early-stage skip decisions.

## 4. Failure analysis

To test whether the issue was specific to the norm1 output, [capture_timestep_l1_signals.py](capture_timestep_l1_signals.py) hooks multiple locations and records nine signals: final model output, block-stack residual, raw noisy latent, patch-embedded noisy token, raw timestep, temb, embedded_timestep, text embedding, and the first block's timestep-embedding modulated noisy input.

![Per-timestep signal comparison](assets/capture_timestep_l1_signals/20260716T135656416411Z/timestep_l1_signals.png)

In the figure legend, `model_output_residual` is the script's signal key for the **block-stack residual** discussed here: the output of the last transformer block minus the input to the first transformer block.

The relevant target here is the **block-stack residual**, not merely the final model output, because TeaCache reuses and adds back the transformer block-stack residual when it skips a step. None of the captured input-side signals follows the residual trend well during early denoising. The modulated noisy input and several other candidates mainly track the later rise while missing important early residual changes. This is the central transfer problem: a global degree-4 polynomial can fit the overall trajectory, but the proxy value alone does not identify which timestep branch a sample belongs to. Large early-stage sample variance further makes one proxy value compatible with multiple residual-change magnitudes.

When the threshold is raised, the accumulated fitted score can therefore underestimate early residual change and trigger incorrect cache reuse. This explains why latency continues to improve while quality drops abruptly. A direct one-dimensional TeaCache transfer is consequently unreliable; a practical Anima-specific method would need at least timestep-aware or stage-specific fitting and more conservative early-stage cache rules.

## 5. Conclusion

TeaCache still exhibits a broad correlation between timestep progression, the `norm1` proxy change, and block-stack residual change on Anima, but that correlation is not a stable one-dimensional mapping. Strong timestep-dependent branching and large early-stage variance cause the global polynomial to underestimate important early residual changes. High thresholds then skip denoising work that should be computed, producing severe quality degradation.

The mechanism itself was successfully reproduced: feature capture, coefficient fitting, residual caching, threshold sweeps, and quality benchmarking all work. Under the current setup, `0.045` offers the best measured compromise at 1.42×, while `0.040` is the safer quality-oriented choice. The original TeaCache performance claims should not be transferred to Anima without qualification; further work should use timestep-aware fitting, early/mid/late segmented models, or conservative stage-restricted caching.

## 6. Scripts

The repository has five standalone Python entry points. Their generation settings are exposed in each script's configuration block and are recorded in reports where applicable; the original experiment defaults were 30 inference steps, `864×1536`, CUDA bfloat16, and the shared negative prompt.

### [`run.py`](run.py)

Minimal one-image baseline generation. It writes `outputs/output_<seed>_<num>.png` and intentionally has no run ID or JSON report.

### [`run_with_teacache.py`](run_with_teacache.py)

Experimental TeaCache-style monkey patch for `CosmosTransformer3DModel.forward`. A normal run keeps the existing `outputs/teacache_<on|off>_<seed>_<threshold>_<num>.png` naming and writes reports directly under `outputs/run_with_teacache/runs/<run_id>/`; an off run uses `0p000`.

In sweep mode the script first generates one TeaCache-disabled baseline, then generates deduplicated thresholds in ascending order with the same prompt and seed. Sweep PNGs and `threshold_sweep_summary.json` stay directly under `outputs/run_with_teacache/sweeps/<run_id>/`, while per-threshold TeaCache and diffusion-signal reports stay in its `report/` directory. `save_contact_sheet` optionally adds a baseline-first labeled horizontal comparison. Keep this as an experiment, not a validated acceleration path.

### [`capture_timestep_l1_signals.py`](capture_timestep_l1_signals.py)

Captures the same nine signals and plots equal-weight, per-generation/per-step relative-L1 means. Set `CONFIG["mode"]` to `"fixed"` for one configured prompt and seed without reading `prompts.txt`, or `"random"` for sampling prompts with replacement and random seeds; random count is any positive integer and defaults to 50. Fixed mode saves `generated_image.png`; random mode does not save generated images by default.

### [`get_coefficient_and_analyze.py`](get_coefficient_and_analyze.py)

Performs one GPU sampling pass over the selected prompts and derives all three analyses from aligned scalar transition rows: the configurable-degree TeaCache coefficient fit, seven-proxy/two-target Pearson/Spearman/poly/log-poly audit, and timestep-colored/within-step analysis. This replaces the former separate coefficient, correlation, and timestep-coloring scripts.

### [`benchmark_teacache_quality.py`](benchmark_teacache_quality.py)

Benchmarks TeaCache candidates against a once-per-case TeaCache-disabled baseline. It supports fixed or random prompt/seed sampling and one threshold or an ascending deduplicated sweep. Every candidate reuses the same prompt, negative prompt, seed, scheduler, steps, CFG, dimensions, and dtype, then records PSNR, Gaussian SSIM, AlexNet LPIPS, FULL/SKIP decisions, elapsed time, aggregate plots, and optional baseline-first comparison montages.

The benchmark requires `torchmetrics[image]==1.8.2`. Its first run may download AlexNet weights for LPIPS; later runs use the local cache. Dependency or weight-download failures are written to `report/report.json` before the script terminates, and LPIPS is never silently omitted.

The last three entry points use this layout; PNGs are directly under the run ID and JSON is isolated in `report/`:

```text
outputs/<script_stem>/<run_id>/
├── *.png
└── report/
    └── report.json
```

## Run examples

```bash
python run.py
python run_with_teacache.py
python capture_timestep_l1_signals.py
python get_coefficient_and_analyze.py
python benchmark_teacache_quality.py
```

## 7. Repository notes

- JSON reports record model and scheduler details, CFG, prompts, negative prompt, seeds, inference steps, dimensions, relative artifact paths, progress, and failures.
- `Anima-Base-v1.0-Diffusers/` should remain local-only because it contains model weights.
- The project is an empirical negative-result report, not a production acceleration library.

The [CocyNoric/ComfyUI-Anima-TeaCache](https://github.com/CocyNoric/ComfyUI-Anima-TeaCache) integration uses coefficients fitted during an earlier stage of this research. Subsequent repository restructuring and consolidation of the research workflow make that earlier fitting process difficult to reproduce directly from the current codebase, but the fitted coefficients remain usable:

```python
[
    16.440769544691957,
    -21.14123745515793,
    13.006701290921894,
    -1.6731977662609427,
    0.08632681059623949,
]
```

## 8. Acknowledgements

Thanks to the authors of [TeaCache](https://github.com/ali-vilab/TeaCache) for publishing the paper and open-source implementation that made this reproduction and transfer audit possible.
