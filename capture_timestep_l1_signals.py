import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import torch
from diffusers import ModularPipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ====================================================================
# [配置区] 模型路径、生成参数、信号键与绘图样式配置
# 这个脚本用于逐 timestep 采集多种输入/输出信号的相对 L1 变化。
# ====================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "Anima-Base-v1.0-Diffusers"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RUNS_DIR = OUTPUT_DIR / "capture_timestep_l1_signals"

MODEL_CONFIG = {
    "device": "cuda",
    "torch_dtype": torch.bfloat16,
}

GENERATION_CONFIG = {
    "prompt": (
        r"masterpiece, best quality, score_7, safe,very aesthetic, masterpiece, best quality, ultra-detailed,pale_skin,fair_skin, high contrast,huge filesize,hatsune miku,hiramado miku,kowareta sekai to utaenai miku,project sekai,vocaloid,1girl,absurdly long hair,baby's-breath,backlighting,bare shoulders,basil leaf,blue eyes,blue hair,blue theme,blurry,blurry background,bokeh,bouquet,closed mouth,daisy \(flower\),depth of field,detached sleeves,dot nose,double horizontal stripe,elbow gloves,eyelashes,falling petals,floating,floating hair,floating object,floating window,flower,gloves,gold trim,hair between eyes,hair ornament,hair ribbon,half-closed eyes,happy,head tilt,high collar,holding,holding bouquet,leaf,light particles,lily \(flower\),limited palette,long hair,neck ribbon,official alternate costume,official alternate hairstyle,olive,pale color,pastel colors,petals,ribbon,sidelocks,smile,solo,straight-on,straight hair,striped ribbon,twintails,upper body,very long hair,white flower,white gloves,white petals,white ribbon,white theme,wide sleeves,window,x hair ornament,yellow ribbon,yellow theme,dark,, (masterpiece, best quality, amazing quality, very aesthetic, extremely detailed, very detailed, absurdres, newest, highres, score_9, score_8,score_7,year2025),(anime screenshot:2),official art,Blurry up close,dynamic pose,dynamic angle, masterpiece, best, newest, absurdres, highres, highly detailed, quality, @Nyte Tyde, Motion Trail, Ghosting Effect, No lineart"
    ),
    "negative_prompt": "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration",
    "num_inference_steps": 30,
    "guidance_scale": 4.0,
    "seed": 42,
    "width": 864,
    "height": 1536,
}

# 需要逐步追踪的信号集合。
SIGNAL_KEYS = [
    "model_output",
    "model_output_residual",
    "raw_noisy_latent",
    "patch_noisy_token",
    "raw_timestep",
    "temb",
    "embedded_timestep",
    "text_embedding",
    "time_embedding_modulated_noisy_input",
]

# 图例中使用的显示名称。
PLOT_LABELS = {
    "model_output": "model output",
    "model_output_residual": "model output residual",
    "raw_noisy_latent": "raw noisy latent",
    "patch_noisy_token": "patch-embedded noisy token",
    "raw_timestep": "timestep",
    "temb": "temb",
    "embedded_timestep": "embedded timestep",
    "text_embedding": "text embedding",
    "time_embedding_modulated_noisy_input": "timestep-embedding\nmodulated noisy input",
}

# 每条曲线对应的颜色配置。
PLOT_COLORS = {
    "model_output": "#1f77b4",
    "model_output_residual": "#17becf",
    "raw_noisy_latent": "#d62728",
    "patch_noisy_token": "#9467bd",
    "raw_timestep": "#8c564b",
    "temb": "#ff7f0e",
    "embedded_timestep": "#bcbd22",
    "text_embedding": "#7f7f7f",
    "time_embedding_modulated_noisy_input": "#2ca02c",
}


def create_run_directory():
    """创建不会覆盖旧结果的 UTC run 目录。"""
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
    return path.relative_to(OUTPUT_DIR).as_posix()


def build_generation_metadata(pipe):
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        components = getattr(pipe, "components", {})
        scheduler = components.get("scheduler") if hasattr(components, "get") else None
    scheduler_config = getattr(scheduler, "config", {}) if scheduler is not None else {}
    return {
        "model": {
            "path": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "pipeline_class": type(pipe).__name__,
            "transformer_class": type(pipe.transformer).__name__,
            "device": MODEL_CONFIG["device"],
            "torch_dtype": str(MODEL_CONFIG["torch_dtype"]),
        },
        "scheduler": {
            "class_name": type(scheduler).__name__ if scheduler is not None else None,
            "config": json_compatible(dict(scheduler_config)),
        },
        "num_inference_steps": GENERATION_CONFIG["num_inference_steps"],
        "guidance_scale": GENERATION_CONFIG["guidance_scale"],
        "width": GENERATION_CONFIG["width"],
        "height": GENERATION_CONFIG["height"],
        "negative_prompt": GENERATION_CONFIG["negative_prompt"],
        "prompts": [GENERATION_CONFIG["prompt"]],
        "seeds": [GENERATION_CONFIG["seed"]],
        "seed_policy": "configured seed",
    }


def tensor_snapshot(value):
    """把候选张量转换为脱离计算图的 CPU float 快照。"""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if value is None:
        return None
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach().float().cpu()


# ====================================================================
# [工具函数] 统一处理张量快照、相对 L1 计算与空值平均
# 这些函数不依赖具体 hook 位置，供采集器与汇总逻辑复用。
# ====================================================================
def relative_l1(current, previous):
    """计算当前值相对上一时刻的相对 L1 差异。"""
    if current is None or previous is None:
        return None
    return float(((current - previous).abs().mean() / (previous.abs().mean() + 1e-8)).item())


def mean_or_none(values):
    """对可选数列求平均；若全为空则返回 None。"""
    values = [value for value in values if value is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


# ====================================================================
# [信号采集] 通过多组 hook 记录每个 timestep 的输入与输出信号变化
# 采集结果会按 step 和 condition 组织，供后续绘图与报告使用。
# ====================================================================
class TimestepL1SignalCollector:
    """采集逐 timestep 多种信号的相对 L1 变化。"""
    def __init__(self, num_steps, num_conditions):
        self.num_steps = int(num_steps)
        self.num_conditions = max(1, int(num_conditions))
        self.call_index = 0
        self.records = []
        self.current_record = None
        self.current_block_stack_input = None
        self.previous = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}
        self.handles = []

    def install(self, transformer):
        self.handles = [
            transformer.register_forward_pre_hook(self.transformer_pre_hook, with_kwargs=True),
            transformer.register_forward_hook(self.transformer_forward_hook, with_kwargs=True),
            transformer.patch_embed.register_forward_hook(self.patch_embed_forward_hook),
            transformer.transformer_blocks[0].register_forward_pre_hook(self.first_block_pre_hook, with_kwargs=True),
            transformer.transformer_blocks[-1].register_forward_hook(self.last_block_forward_hook, with_kwargs=True),
            transformer.transformer_blocks[0].norm1.register_forward_pre_hook(self.block0_norm1_pre_hook, with_kwargs=True),
            transformer.transformer_blocks[0].norm1.register_forward_hook(self.block0_norm1_forward_hook, with_kwargs=True),
        ]

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def begin_call(self):
        self.current_block_stack_input = None
        condition_index = self.call_index % self.num_conditions
        step_index = self.call_index // self.num_conditions
        self.current_record = {
            "call_index": int(self.call_index),
            "step_index": int(step_index),
            "step_number": int(step_index + 1),
            "num_steps": int(self.num_steps),
            "condition_index": int(condition_index),
            "condition_number": int(condition_index + 1),
            "num_conditions": int(self.num_conditions),
        }
        for key in SIGNAL_KEYS:
            self.current_record[f"{key}_rel_l1"] = None
            self.current_record[f"{key}_shape"] = None

    def capture(self, key, value):
        if self.current_record is None or key not in SIGNAL_KEYS:
            return
        current = tensor_snapshot(value)
        if current is None:
            return
        condition_index = self.current_record["condition_index"]
        self.current_record[f"{key}_rel_l1"] = relative_l1(current, self.previous[key][condition_index])
        self.current_record[f"{key}_shape"] = list(current.shape)
        self.previous[key][condition_index] = current

    def finish_call(self):
        if self.current_record is None:
            return
        self.records.append(dict(self.current_record))
        self.current_record = None
        self.call_index += 1

    def transformer_pre_hook(self, module, args, kwargs):
        del module
        self.begin_call()
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        encoder_hidden_states = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
        text_context = encoder_hidden_states[0] if isinstance(encoder_hidden_states, tuple) else encoder_hidden_states
        self.capture("raw_noisy_latent", hidden_states)
        self.capture("raw_timestep", timestep)
        self.capture("text_embedding", text_context)

    def patch_embed_forward_hook(self, module, args, output):
        del module, args
        patch_tokens = output.flatten(1, 3) if torch.is_tensor(output) and output.ndim == 5 else output
        self.capture("patch_noisy_token", patch_tokens)

    def first_block_pre_hook(self, module, args, kwargs):
        del module, kwargs
        hidden_states = args[0] if len(args) > 0 else None
        self.current_block_stack_input = tensor_snapshot(hidden_states)

    def last_block_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        if self.current_block_stack_input is None:
            return
        block_stack_output = output[0] if isinstance(output, tuple) else output
        block_stack_output = tensor_snapshot(block_stack_output)
        if block_stack_output is None:
            return
        self.capture("model_output_residual", block_stack_output - self.current_block_stack_input)

    def block0_norm1_pre_hook(self, module, args, kwargs):
        del module
        embedded_timestep = kwargs.get("embedded_timestep", args[1] if len(args) > 1 else None)
        temb = kwargs.get("temb", args[2] if len(args) > 2 else None)
        self.capture("embedded_timestep", embedded_timestep)
        self.capture("temb", temb)

    def block0_norm1_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        modulated_noisy_input = output[0] if isinstance(output, tuple) else output
        self.capture("time_embedding_modulated_noisy_input", modulated_noisy_input)

    def transformer_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        model_output = output.sample if hasattr(output, "sample") else output[0] if isinstance(output, tuple) else output
        self.capture("model_output", model_output)
        self.finish_call()


# ====================================================================
# [汇总与输出] 聚合逐步记录，并生成图像与 JSON 报告
# 这里只整理注释，不改绘图内容、标签、标题和文件命名。
# ====================================================================
def summarize_records(records, num_steps):
    """把逐调用记录按 step 聚合为可绘图的逐步统计结果。"""
    per_step = []
    for step_number in range(1, num_steps + 1):
        step_records = [record for record in records if record["step_number"] == step_number]
        item = {
            "step_number": int(step_number),
            "step_fraction": float(step_number / num_steps),
        }
        for key in SIGNAL_KEYS:
            item[f"{key}_rel_l1"] = mean_or_none([record[f"{key}_rel_l1"] for record in step_records])
        per_step.append(item)
    return per_step


def build_plot_payload(per_step):
    """把逐步聚合结果整理为绘图函数使用的数据结构。"""
    payload = {
        "steps": [item["step_number"] for item in per_step],
        "diffusion_percent": [item["step_fraction"] * 100.0 for item in per_step],
    }
    for key in SIGNAL_KEYS:
        payload[key] = [item[f"{key}_rel_l1"] for item in per_step]
    return payload


def save_signal_plot(plot_payload, plot_path):
    """保存逐 timestep 信号对比图。"""
    diffusion_percent = plot_payload["diffusion_percent"]

    plt.clf()
    plt.figure(figsize=(11, 8))
    for key in SIGNAL_KEYS:
        plt.plot(
            diffusion_percent,
            plot_payload[key],
            linewidth=2.1,
            color=PLOT_COLORS[key],
            label=PLOT_LABELS[key],
        )

    plt.xlabel("diffusion process (%)")
    plt.ylabel("difference (L1 rel)")
    plt.title("Per-timestep input signal comparison")
    plt.xlim(diffusion_percent[0], diffusion_percent[-1])
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180)
    plt.close()
    return plot_path


def save_report(pipe, run_id, records, per_step, plot_payload, image_path, plot_path, report_path):
    """保存采集结果的结构化 JSON 报告。"""
    payload = {
        "run_id": run_id,
        "path_base": "outputs",
        "generation": build_generation_metadata(pipe),
        "artifacts": {
            "images": [artifact_path(image_path)],
            "plots": [artifact_path(plot_path)],
            "reports": [artifact_path(report_path)],
        },
        "signal_keys": SIGNAL_KEYS,
        "records": records,
        "per_step": per_step,
        "plot_payload": plot_payload,
    }
    write_json_atomic(report_path, payload)
    return report_path


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("当前脚本需要可用的 CUDA 设备。")

    run_id, run_dir = create_run_directory()

    print("正在初始化 ModularPipeline...")
    pipe = ModularPipeline.from_pretrained(str(MODEL_PATH))

    print("正在载入底层组件权重...")
    pipe.load_components(torch_dtype=MODEL_CONFIG["torch_dtype"], local_files_only=True)
    pipe.guider.guidance_scale = GENERATION_CONFIG["guidance_scale"]

    num_conditions = getattr(pipe.guider, "num_conditions", 1)
    collector = TimestepL1SignalCollector(
        num_steps=GENERATION_CONFIG["num_inference_steps"],
        num_conditions=num_conditions,
    )
    collector.install(pipe.transformer)

    pipe = pipe.to(MODEL_CONFIG["device"])
    print("模型已成功加载至 GPU")
    print(
        "当前配置: "
        f"steps={GENERATION_CONFIG['num_inference_steps']}, "
        f"guidance_scale={GENERATION_CONFIG['guidance_scale']}, "
        f"conditions={num_conditions}"
    )

    print("正在生成图像并采集 timestep 信号...")
    with torch.inference_mode():
        output = pipe(
            prompt=GENERATION_CONFIG["prompt"],
            negative_prompt=GENERATION_CONFIG["negative_prompt"],
            num_inference_steps=GENERATION_CONFIG["num_inference_steps"],
            generator=torch.Generator(MODEL_CONFIG["device"]).manual_seed(GENERATION_CONFIG["seed"]),
            width=GENERATION_CONFIG["width"],
            height=GENERATION_CONFIG["height"],
        )

    collector.remove()

    image_path = run_dir / "image.png"
    output.images[0].save(image_path)

    expected_calls = GENERATION_CONFIG["num_inference_steps"] * num_conditions
    if len(collector.records) != expected_calls:
        print(f"警告: 采集到 {len(collector.records)} 次 transformer 调用，预期为 {expected_calls} 次。")

    per_step = summarize_records(collector.records, GENERATION_CONFIG["num_inference_steps"])
    plot_payload = build_plot_payload(per_step)
    plot_path = save_signal_plot(plot_payload, run_dir / "timestep_l1_signals.png")
    report_path = save_report(
        pipe,
        run_id,
        collector.records,
        per_step,
        plot_payload,
        image_path,
        plot_path,
        run_dir / "timestep_l1_signals.json",
    )

    print(f"图像已保存: {image_path}")
    print(f"L1 relative 曲线已保存: {plot_path}")
    print(f"逐 timestep 数据已保存: {report_path}")


if __name__ == "__main__":
    main()
