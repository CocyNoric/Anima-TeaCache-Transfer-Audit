import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import torch
from diffusers import ModularPipeline
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 验证目标：观察相同 modulated-input relative L1 区域内，
# residual-output relative L1 的离散是否主要由不同 timestep 造成。
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "Anima-Base-v1.0-Diffusers"
PROMPT_PATH = ROOT / "prompts.txt"
OUTPUT_ROOT = ROOT / "outputs"
RUNS_DIR = OUTPUT_ROOT / "validate_teacache_timestep_coloring"

NUM_PROMPTS = 100
NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE = 4.0  # CFG 分支会先拆开，再共同绘图
WIDTH = 864
HEIGHT = 1536
NEGATIVE_PROMPT = "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration"


def create_run_directory():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = RUNS_DIR / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = RUNS_DIR / f"{run_id}-{suffix:02d}"
        suffix += 1
    run_dir.mkdir()
    return run_dir.name, run_dir


def json_compatible(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if hasattr(value, "to_dict"):
        return json_compatible(value.to_dict())
    return str(value)


def write_json_atomic(path, payload):
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def artifact_path(path):
    return path.relative_to(OUTPUT_ROOT).as_posix()


def build_generation_metadata(pipe, prompts):
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        components = getattr(pipe, "components", {})
        scheduler = components.get("scheduler") if hasattr(components, "get") else None
    scheduler_config = getattr(scheduler, "config", {}) if scheduler is not None else {}
    return {
        "model": {
            "path": MODEL_PATH.relative_to(ROOT).as_posix(),
            "pipeline_class": type(pipe).__name__,
            "transformer_class": type(pipe.transformer).__name__,
            "device": "cuda",
            "torch_dtype": str(torch.bfloat16),
        },
        "scheduler": {
            "class_name": type(scheduler).__name__ if scheduler is not None else None,
            "config": json_compatible(dict(scheduler_config)),
        },
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "width": WIDTH,
        "height": HEIGHT,
        "negative_prompt": NEGATIVE_PROMPT,
        "prompts": prompts,
        "seeds": [10000 + index for index in range(len(prompts))],
        "seed_policy": "10000 + prompt_index",
    }


def relative_l1(current, previous):
    return (
        (current - previous).abs().mean()
        / (previous.abs().mean() + 1e-8)
    ).item()


class SignalCollector:
    def __init__(self, transformer):
        self.modulated_inputs = []
        self.residual_outputs = []
        self.body_input = None

        block0 = transformer.transformer_blocks[0]
        last_block = transformer.transformer_blocks[-1]
        self.handles = [
            block0.norm1.register_forward_hook(self._modulated_hook),
            block0.register_forward_pre_hook(self._body_input_hook),
            last_block.register_forward_hook(self._body_output_hook),
        ]

    def reset(self):
        self.modulated_inputs.clear()
        self.residual_outputs.clear()
        self.body_input = None

    def remove(self):
        for handle in self.handles:
            handle.remove()

    def _modulated_hook(self, module, args, output):
        del module, args
        modulated = output[0] if isinstance(output, tuple) else output
        self.modulated_inputs.append(modulated.detach().float().cpu())

    def _body_input_hook(self, module, args):
        del module
        self.body_input = args[0].detach().float().cpu()

    def _body_output_hook(self, module, args, output):
        del module, args
        hidden_after = output[0] if isinstance(output, tuple) else output
        if self.body_input is None:
            raise RuntimeError("没有捕获到 Transformer block stack 输入")
        residual = hidden_after.detach().float().cpu() - self.body_input
        self.residual_outputs.append(residual)
        self.body_input = None


def build_points(modulated_inputs, residual_outputs, num_conditions, prompt_index):
    expected = NUM_INFERENCE_STEPS * num_conditions
    if len(modulated_inputs) != expected or len(residual_outputs) != expected:
        raise RuntimeError(
            f"Transformer 调用数异常：modulated={len(modulated_inputs)}, "
            f"residual={len(residual_outputs)}, expected={expected}"
        )

    points = []
    for condition_index in range(num_conditions):
        mod_traj = modulated_inputs[condition_index::num_conditions]
        res_traj = residual_outputs[condition_index::num_conditions]

        for current_index in range(1, NUM_INFERENCE_STEPS):
            # current_index=1 表示 step 1 -> step 2 的变化，图中标记为目标 step 2。
            points.append(
                {
                    "prompt_index": prompt_index,
                    "condition_index": condition_index,
                    "from_step": current_index,
                    "to_step": current_index + 1,
                    "input_diff": relative_l1(mod_traj[current_index], mod_traj[current_index - 1]),
                    "residual_diff": relative_l1(res_traj[current_index], res_traj[current_index - 1]),
                }
            )
    return points


def timestep_statistics(points):
    stats = []
    for step in range(2, NUM_INFERENCE_STEPS + 1):
        selected = [p for p in points if p["to_step"] == step]
        x = np.asarray([p["input_diff"] for p in selected], dtype=np.float64)
        y = np.asarray([p["residual_diff"] for p in selected], dtype=np.float64)
        stats.append(
            {
                "to_step": step,
                "count": int(len(selected)),
                "input_mean": float(x.mean()),
                "input_std": float(x.std()),
                "residual_mean": float(y.mean()),
                "residual_std": float(y.std()),
                "within_step_pearson": (
                    float(np.corrcoef(x, y)[0, 1])
                    if len(x) >= 2 and x.std() > 0 and y.std() > 0
                    else None
                ),
            }
        )
    return stats


def save_plots(points, stats, run_dir):
    x = np.asarray([p["input_diff"] for p in points])
    y = np.asarray([p["residual_diff"] for p in points])
    steps = np.asarray([p["to_step"] for p in points])

    # 主图：每个点按其目标 timestep 着色。
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        np.log(np.maximum(x, 1e-12)),
        np.log(np.maximum(y, 1e-12)),
        c=steps,
        cmap="turbo",
        s=14,
        alpha=0.55,
        linewidths=0,
    )
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("target timestep (2..N)")
    ax.set_xlabel("log modulated-input relative L1")
    ax.set_ylabel("log residual-output relative L1")
    ax.set_title(f"Anima TeaCache proxy by timestep (CFG={GUIDANCE_SCALE})")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    scatter_path = run_dir / "scatter_colored_by_timestep.png"
    fig.savefig(scatter_path, dpi=200)
    plt.close(fig)

    # 辅图：逐 timestep 均值及标准差，判断竖直分支是否对应特定阶段。
    step_values = np.asarray([s["to_step"] for s in stats])
    input_mean = np.asarray([s["input_mean"] for s in stats])
    input_std = np.asarray([s["input_std"] for s in stats])
    residual_mean = np.asarray([s["residual_mean"] for s in stats])
    residual_std = np.asarray([s["residual_std"] for s in stats])

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.errorbar(step_values, input_mean, yerr=input_std, marker="o", capsize=2, label="modulated input")
    ax.errorbar(step_values, residual_mean, yerr=residual_std, marker="o", capsize=2, label="residual output")
    ax.set_yscale("log")
    ax.set_xlabel("target timestep")
    ax.set_ylabel("relative L1 (mean ± std, log scale)")
    ax.set_title("Per-timestep proxy/target statistics")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    stats_path = run_dir / "per_timestep_mean_std.png"
    fig.savefig(stats_path, dpi=200)
    plt.close(fig)

    return scatter_path, stats_path


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("该脚本需要 CUDA")
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(f"找不到提示词文件：{PROMPT_PATH}")

    run_id, run_dir = create_run_directory()
    prompts = [line.strip() for line in PROMPT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = prompts[:NUM_PROMPTS]
    if not prompts:
        raise RuntimeError("prompts.txt 中没有有效提示词")

    pipe = ModularPipeline.from_pretrained(MODEL_PATH)
    pipe.load_components(torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.guider.guidance_scale = GUIDANCE_SCALE
    pipe = pipe.to("cuda")

    num_conditions = int(getattr(pipe.guider, "num_conditions", 1))
    collector = SignalCollector(pipe.transformer)
    points = []

    try:
        with torch.inference_mode():
            for prompt_index, prompt in enumerate(tqdm(prompts, desc="采集轨迹")):
                collector.reset()
                pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    generator=torch.Generator("cuda").manual_seed(10000 + prompt_index),
                    width=WIDTH,
                    height=HEIGHT,
                )
                points.extend(
                    build_points(
                        collector.modulated_inputs,
                        collector.residual_outputs,
                        num_conditions,
                        prompt_index,
                    )
                )
    finally:
        collector.remove()

    stats = timestep_statistics(points)
    scatter_path, stats_plot_path = save_plots(points, stats, run_dir)

    report = {
        "run_id": run_id,
        "path_base": "outputs",
        "generation": build_generation_metadata(pipe, prompts),
        "artifacts": {
            "images": [],
            "plots": [artifact_path(scatter_path), artifact_path(stats_plot_path)],
            "reports": [artifact_path(run_dir / "timestep_colored_points.json")],
        },
        "config": {
            "num_prompts": len(prompts),
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "num_conditions": num_conditions,
            "width": WIDTH,
            "height": HEIGHT,
        },
        "interpretation": (
            "若不可拟合的竖直区域呈现清晰的 timestep 颜色分层，说明 input_diff 缺少阶段信息；"
            "若同一种颜色内部仍高度竖直离散，说明同一 timestep 内还受 prompt/latent 等条件影响。"
        ),
        "per_timestep_statistics": stats,
        "points": points,
    }
    report_path = run_dir / "timestep_colored_points.json"
    write_json_atomic(report_path, report)

    print(f"按 timestep 着色散点图：{scatter_path}")
    print(f"逐 timestep 均值/标准差图：{stats_plot_path}")
    print(f"原始点与统计数据：{report_path}")


if __name__ == "__main__":
    main()
