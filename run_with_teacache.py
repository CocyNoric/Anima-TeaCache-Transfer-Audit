import json
import math
import os
import time
import types
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import numpy as np
import torch
from diffusers import ModularPipeline  # type: ignore
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize


script_dir = Path(__file__).resolve().parent

# ====================================================================
# [配置区] 集中管理模型、生成、TeaCache 与输出相关配置
# 修改实验参数时，优先在这里调整，避免散落在主流程中。
# ====================================================================
MODEL_CONFIG = {
    "local_model_path": script_dir / "Anima-Base-v1.0-Diffusers",
    "device": "cuda",
    "torch_dtype": torch.bfloat16,
}

# 推理提示词配置，区分正向提示词与负向提示词。
PROMPT_CONFIG = {
    "prompt": (
        r"masterpiece, best quality, score_7, safe,very aesthetic, masterpiece, best quality, ultra-detailed,pale_skin,fair_skin, high contrast,huge filesize,hatsune miku,hiramado miku,kowareta sekai to utaenai miku,project sekai,vocaloid,1girl,absurdly long hair,baby's-breath,backlighting,bare shoulders,basil leaf,blue eyes,blue hair,blue theme,blurry,blurry background,bokeh,bouquet,closed mouth,daisy \(flower\),depth of field,detached sleeves,dot nose,double horizontal stripe,elbow gloves,eyelashes,falling petals,floating,floating hair,floating object,floating window,flower,gloves,gold trim,hair between eyes,hair ornament,hair ribbon,half-closed eyes,happy,head tilt,high collar,holding,holding bouquet,leaf,light particles,lily \(flower\),limited palette,long hair,neck ribbon,official alternate costume,official alternate hairstyle,olive,pale color,pastel colors,petals,ribbon,sidelocks,smile,solo,straight-on,straight hair,striped ribbon,twintails,upper body,very long hair,white flower,white gloves,white petals,white ribbon,white theme,wide sleeves,window,x hair ornament,yellow ribbon,yellow theme,dark,, (masterpiece, best quality, amazing quality, very aesthetic, extremely detailed, very detailed, absurdres, newest, highres, score_9, score_8,score_7,year2025),(anime screenshot:2),official art,Blurry up close,dynamic pose,dynamic angle, masterpiece, best, newest, absurdres, highres, highly detailed, quality, @Nyte Tyde, Motion Trail, Ghosting Effect, No lineart"
    ),
    "negative_prompt": "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration",
}

GENERATION_CONFIG = {
    "num_inference_steps": 30,
    "guidance_scale": 4.0,
    "seed": 42,
    "width": 864,
    "height": 1536,
}

# TeaCache 阈值越大，通常越容易跳步，但也更可能影响细节质量。
# 如果你感觉某个阈值下跳步效果不明显，常见原因通常包括：
# 1）当前这组 coefficients 对该模型偏保守；
# 2）CFG 多条件场景下，不同条件分支的缓存命中节奏并不完全一致；
# 3）首步和末步会被强制完整推理，天然压缩了可跳步空间。
#
# 当前脚本已支持：
# - 打印每次 transformer 调用的 FULL / SKIP 决策；
# - 输出单次运行后的详细统计；
# - 按多组阈值做扫描对比；
# - 导出 JSON 报告，便于重新拟合 coefficients。
TEACACHE_CONFIG = {
    "enabled": True,
    "rel_l1_thresh": 0.05,
    "coefficients": [5.384132316664225, -11.928685653412527, 10.35436059683138, -1.3839768671010075, 0.07568899807366443],
    # 是否逐步打印每次 transformer 调用的 TeaCache 决策。
    # 在 CFG / guider 带来多条件分支时，会额外打印 step 与 condition 编号。
    "print_step_logs": True,
}

# 阈值扫描会按配置中的每个 threshold 重新完整生成一遍，
# 因此能够反映真实的跳步行为，但总耗时会随阈值数量线性增长。
# 默认关闭，需要时手动打开。
THRESHOLD_SWEEP_CONFIG = {
    "enabled": False,
    "thresholds": [
    0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050,
    0.055, 0.060, 0.065, 0.070, 0.075, 0.080, 0.085, 0.090,
    0.095, 0.100, 0.150, 0.200
    ],
    "print_step_logs": False,
    "print_detailed_summary": False,
    "save_images": True,
    "save_contact_sheet": True,
}

REPORT_CONFIG = {
    "print_reason_summary": True,
    "print_condition_summary": True,
    "print_step_summary": True,
    "save_json_report": True,
    "save_sweep_summary_json": True,
}

# 输出目录与文件名前缀配置。
OUTPUT_CONFIG = {
    "dir": script_dir / "outputs",
    "runs_dir": script_dir / "outputs" / "run_with_teacache" / "runs",
    "sweeps_dir": script_dir / "outputs" / "run_with_teacache" / "sweeps",
}

DIFFUSION_SIGNAL_REPORT_CONFIG = {
    "enabled": True,
    "save_json_report": True,
}

# TeaCache 决策原因到中文说明的映射，用于日志与汇总输出。
TEACACHE_REASON_TEXT = {
    "teacache_disabled": "TeaCache 已关闭，执行完整推理",
    "boundary_step": "首步/末步强制完整推理",
    "cache_not_ready": "缓存未就绪，先完整推理",
    "below_threshold": "累计分数未达阈值，复用缓存",
    "threshold_reached": "累计分数达到阈值，执行完整推理",
}


# ====================================================================
# [工具函数] 统一处理格式化、统计与日志字符串拼装
# 这些函数不直接依赖具体模型结构，主要负责通用数据整理。
# ====================================================================
def format_optional_float(value, digits=6):
    """把可选浮点数格式化为便于日志阅读的字符串。"""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def mean_or_none(values):
    """对可能为空的数列做平均，避免 summary 阶段到处判空。"""
    if not values:
        return None
    return float(sum(values) / len(values))


def min_or_none(values):
    """返回可选最小值。"""
    if not values:
        return None
    return float(min(values))


def max_or_none(values):
    """返回可选最大值。"""
    if not values:
        return None
    return float(max(values))


def threshold_text(threshold):
    text = format(Decimal(str(threshold)), "f")
    if "." not in text:
        return f"{text}.000"
    integer, fraction = text.split(".", 1)
    return f"{integer}.{fraction.rstrip('0').ljust(3, '0')}"


def threshold_tag(threshold):
    """把 threshold 转成至少三位小数且不丢失有效精度的文件名标签。"""
    return threshold_text(threshold).replace("-", "m").replace(".", "p")


def build_generation_kwargs():
    """构造一次完整生成所需的推理参数字典。"""
    return {
        "prompt": PROMPT_CONFIG["prompt"],
        "negative_prompt": PROMPT_CONFIG["negative_prompt"],
        "num_inference_steps": GENERATION_CONFIG["num_inference_steps"],
        "generator": torch.Generator(MODEL_CONFIG["device"]).manual_seed(GENERATION_CONFIG["seed"]),
        "width": GENERATION_CONFIG["width"],
        "height": GENERATION_CONFIG["height"],
    }


def configured_device():
    try:
        return torch.device(MODEL_CONFIG["device"])
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"不支持的 device 配置: {MODEL_CONFIG['device']!r}。") from exc


def validate_runtime_device(device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"配置的设备 {device} 需要可用的 CUDA。")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"暂不支持设备类型 {device.type!r}，请使用 'cpu' 或 'cuda'。")


def finite_positive_threshold(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须为有限正数。")
    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"{name} 必须为有限正数。")
    return threshold


def validate_positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} 必须为正整数。")
    if value <= 0:
        raise ValueError(f"{name} 必须为正整数。")


def validate_nonnegative_finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须为有限非负数。")
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} 必须为有限非负数。")


def validate_config():
    validate_positive_integer(GENERATION_CONFIG["num_inference_steps"], "num_inference_steps")
    validate_positive_integer(GENERATION_CONFIG["width"], "width")
    validate_positive_integer(GENERATION_CONFIG["height"], "height")
    validate_nonnegative_finite_number(GENERATION_CONFIG["guidance_scale"], "guidance_scale")
    if not isinstance(GENERATION_CONFIG["seed"], int) or isinstance(GENERATION_CONFIG["seed"], bool):
        raise TypeError("seed 必须为整数。")
    if not isinstance(MODEL_CONFIG["device"], str) or not MODEL_CONFIG["device"].strip():
        raise TypeError("device 必须为非空字符串。")
    if not isinstance(MODEL_CONFIG["torch_dtype"], torch.dtype):
        raise TypeError("torch_dtype 必须是 torch.dtype。")
    if not isinstance(PROMPT_CONFIG["prompt"], str) or not PROMPT_CONFIG["prompt"].strip():
        raise ValueError("prompt 必须为非空字符串。")
    if not isinstance(PROMPT_CONFIG["negative_prompt"], str):
        raise TypeError("negative_prompt 必须为字符串。")
    for config, keys in (
        (TEACACHE_CONFIG, ("enabled", "print_step_logs")),
        (
            THRESHOLD_SWEEP_CONFIG,
            (
                "enabled",
                "print_step_logs",
                "print_detailed_summary",
                "save_images",
                "save_contact_sheet",
            ),
        ),
        (
            REPORT_CONFIG,
            (
                "print_reason_summary",
                "print_condition_summary",
                "print_step_summary",
                "save_json_report",
                "save_sweep_summary_json",
            ),
        ),
        (DIFFUSION_SIGNAL_REPORT_CONFIG, ("enabled", "save_json_report")),
    ):
        for key in keys:
            if not isinstance(config[key], bool):
                raise TypeError(f"{key} 必须为布尔值。")
    if TEACACHE_CONFIG["enabled"]:
        finite_positive_threshold(TEACACHE_CONFIG["rel_l1_thresh"], "rel_l1_thresh")
        coefficients = TEACACHE_CONFIG["coefficients"]
        if not isinstance(coefficients, (list, tuple)) or not coefficients:
            raise ValueError("coefficients 必须是非空列表或元组。")
        for index, coefficient in enumerate(coefficients):
            if isinstance(coefficient, bool) or not isinstance(coefficient, (int, float)):
                raise TypeError(f"coefficients[{index}] 必须为有限数。")
            if not math.isfinite(float(coefficient)):
                raise ValueError(f"coefficients[{index}] 必须为有限数。")


def validated_sweep_thresholds():
    """验证、去重并按数值升序返回 sweep thresholds。"""
    thresholds = [
        finite_positive_threshold(value, f"sweep thresholds[{index}]")
        for index, value in enumerate(THRESHOLD_SWEEP_CONFIG["thresholds"])
    ]

    thresholds = sorted(set(thresholds))
    if not thresholds:
        raise ValueError("sweep 至少需要一个 threshold。")
    threshold_tags = [threshold_tag(threshold) for threshold in thresholds]
    if len(set(threshold_tags)) != len(threshold_tags):
        raise ValueError("sweep thresholds 保留三位小数后必须仍能唯一标识。")
    if THRESHOLD_SWEEP_CONFIG["save_contact_sheet"] and not THRESHOLD_SWEEP_CONFIG["save_images"]:
        raise ValueError("save_contact_sheet=True 时必须同时启用 save_images。")
    return thresholds


def build_teacache_step_log(info):
    """根据 forward 中记录的决策信息，构造一步 TeaCache 日志。"""
    reason_text = TEACACHE_REASON_TEXT.get(info["decision_reason"], info["decision_reason"])
    return (
        "[TeaCache] "
        f"step {info['step_number']:02d}/{info['num_steps']} "
        f"cond {info['condition_number']}/{info['num_conditions']} "
        f"-> {info['action']:<4} | "
        f"reason={reason_text} | "
        f"raw={format_optional_float(info['raw_rel_l1'])} | "
        f"scaled={format_optional_float(info['scaled_rel_l1'])} | "
        f"score={format_optional_float(info['decision_accumulated_score'])}/{info['threshold']:.6f} | "
        f"carry={info['carry_over_accumulated_score']:.6f}"
    )


def teacache_step_log_hook(module, _inputs, _output):
    """通过 PyTorch forward hook 在 forward 外部打印 TeaCache 决策日志。"""
    del _inputs, _output

    if not getattr(module, "teacache_print_step_logs", False):
        return

    info = getattr(module, "teacache_last_step_info", None)
    if info is None:
        return

    print(build_teacache_step_log(info))


def reset_teacache_runtime_state(transformer):
    """重置一次生成任务所需的 TeaCache 运行时状态。"""
    num_conditions = transformer.teacache_num_conditions
    transformer.teacache_call_idx = 0
    transformer.teacache_previous_modulated_input = [None] * num_conditions
    transformer.teacache_previous_residual = [None] * num_conditions
    transformer.teacache_accumulated_rel_l1_distance = [0.0] * num_conditions
    transformer.teacache_full_count = 0
    transformer.teacache_skip_count = 0
    transformer.teacache_last_step_info = None
    transformer.teacache_step_records = []



def compute_relative_l1(current_tensor, previous_tensor):
    """计算相邻两步特征的相对 L1 差异。"""
    if previous_tensor is None:
        return None

    return float(
        ((current_tensor - previous_tensor).abs().mean() / (previous_tensor.abs().mean() + 1e-8))
        .detach()
        .float()
        .cpu()
        .item()
    )



def reset_signal_capture_runtime_state(transformer):
    """重置信号采集运行时缓存，用于记录四条扩散差异曲线。"""
    if not getattr(transformer, "signal_capture_enabled", False):
        return
    num_conditions = transformer.signal_capture_num_conditions
    transformer.signal_capture_call_idx = 0
    transformer.signal_capture_records = []
    transformer.signal_capture_current_record = None
    transformer.signal_capture_previous_noisy_input = [None] * num_conditions
    transformer.signal_capture_previous_timestep_embedding = [None] * num_conditions
    transformer.signal_capture_previous_modulated_noisy_input = [None] * num_conditions
    transformer.signal_capture_previous_model_output = [None] * num_conditions



# ====================================================================
# [信号采集] 通过多组 hook 记录扩散过程中关键张量的逐步变化
# 目标是得到 noisy input、timestep embedding、调制后输入、model output
# 这四条相对 L1 曲线，用于对比 TeaCache 前后的扩散行为。
# ====================================================================
def transformer_signal_capture_pre_hook(module, inputs):
    """在每次 transformer 调用开始前初始化当前 step 的信号采集上下文。"""
    del inputs

    if not getattr(module, "signal_capture_enabled", False):
        return

    num_conditions = module.signal_capture_num_conditions
    call_idx = module.signal_capture_call_idx
    condition_index = call_idx % num_conditions
    step_index = call_idx // num_conditions
    module.signal_capture_current_record = {
        "call_index": int(call_idx),
        "step_index": int(step_index),
        "step_number": int(step_index + 1),
        "num_steps": int(module.signal_capture_num_steps),
        "condition_index": int(condition_index),
        "condition_number": int(condition_index + 1),
        "num_conditions": int(num_conditions),
        "noisy_input_rel_l1": None,
        "timestep_embedding_rel_l1": None,
        "modulated_noisy_input_rel_l1": None,
        "model_output_rel_l1": None,
        "_captured_noisy_input": None,
        "_captured_timestep_embedding": None,
        "_captured_modulated_noisy_input": None,
        "_block0_norm1_seen": False,
        "_block0_norm1_output_seen": False,
    }



def block0_norm1_signal_pre_hook(transformer, module, inputs):
    """捕获严格定义中的 noisy input 与 timestep embedding。"""
    if not getattr(transformer, "signal_capture_enabled", False):
        return

    record = getattr(transformer, "signal_capture_current_record", None)
    if record is None or record["_block0_norm1_seen"]:
        return

    hidden_states = inputs[0].detach().float()
    embedded_timestep = inputs[1]
    temb = inputs[2] if len(inputs) > 2 else None

    timestep_embedding = module.activation(embedded_timestep)
    timestep_embedding = module.linear_1(timestep_embedding)
    timestep_embedding = module.linear_2(timestep_embedding)
    if temb is not None:
        timestep_embedding = timestep_embedding + temb
    timestep_embedding = timestep_embedding.detach().float()

    condition_index = record["condition_index"]
    record["noisy_input_rel_l1"] = compute_relative_l1(
        hidden_states,
        transformer.signal_capture_previous_noisy_input[condition_index],
    )
    record["timestep_embedding_rel_l1"] = compute_relative_l1(
        timestep_embedding,
        transformer.signal_capture_previous_timestep_embedding[condition_index],
    )
    record["_captured_noisy_input"] = hidden_states
    record["_captured_timestep_embedding"] = timestep_embedding
    record["_block0_norm1_seen"] = True



def block0_norm1_signal_forward_hook(transformer, module, inputs, output):
    """捕获严格定义中的 timestep-embedding modulated noisy input。"""
    del module, inputs

    if not getattr(transformer, "signal_capture_enabled", False):
        return

    record = getattr(transformer, "signal_capture_current_record", None)
    if record is None or record["_block0_norm1_output_seen"]:
        return

    modulated_noisy_input = output[0].detach().float() if isinstance(output, tuple) else output.detach().float()
    condition_index = record["condition_index"]
    record["modulated_noisy_input_rel_l1"] = compute_relative_l1(
        modulated_noisy_input,
        transformer.signal_capture_previous_modulated_noisy_input[condition_index],
    )
    record["_captured_modulated_noisy_input"] = modulated_noisy_input
    record["_block0_norm1_output_seen"] = True



def transformer_signal_capture_forward_hook(module, inputs, output):
    """在 transformer 输出时补上 model output，并落盘本次 step 记录。"""
    del inputs

    if not getattr(module, "signal_capture_enabled", False):
        return

    record = getattr(module, "signal_capture_current_record", None)
    if record is None:
        return

    model_output = output.sample if hasattr(output, "sample") else output[0] if isinstance(output, tuple) else output
    model_output = model_output.detach().float()
    condition_index = record["condition_index"]
    record["model_output_rel_l1"] = compute_relative_l1(
        model_output,
        module.signal_capture_previous_model_output[condition_index],
    )
    module.signal_capture_previous_model_output[condition_index] = model_output

    if record["_captured_noisy_input"] is not None:
        module.signal_capture_previous_noisy_input[condition_index] = record["_captured_noisy_input"]
    if record["_captured_timestep_embedding"] is not None:
        module.signal_capture_previous_timestep_embedding[condition_index] = record["_captured_timestep_embedding"]
    if record["_captured_modulated_noisy_input"] is not None:
        module.signal_capture_previous_modulated_noisy_input[condition_index] = record["_captured_modulated_noisy_input"]

    module.signal_capture_records.append(
        {
            "call_index": record["call_index"],
            "step_index": record["step_index"],
            "step_number": record["step_number"],
            "num_steps": record["num_steps"],
            "condition_index": record["condition_index"],
            "condition_number": record["condition_number"],
            "num_conditions": record["num_conditions"],
            "noisy_input_rel_l1": record["noisy_input_rel_l1"],
            "timestep_embedding_rel_l1": record["timestep_embedding_rel_l1"],
            "modulated_noisy_input_rel_l1": record["modulated_noisy_input_rel_l1"],
            "model_output_rel_l1": record["model_output_rel_l1"],
        }
    )
    module.signal_capture_current_record = None
    module.signal_capture_call_idx += 1
    if module.signal_capture_call_idx == module.signal_capture_num_steps * module.signal_capture_num_conditions:
        module.signal_capture_call_idx = 0



def register_signal_capture_hooks(transformer):
    """为信号采集注册所需 hook，并移除旧的重复 hook。"""
    old_transformer_pre_handle = getattr(transformer, "signal_capture_transformer_pre_handle", None)
    if old_transformer_pre_handle is not None:
        old_transformer_pre_handle.remove()

    old_transformer_post_handle = getattr(transformer, "signal_capture_transformer_post_handle", None)
    if old_transformer_post_handle is not None:
        old_transformer_post_handle.remove()

    old_norm1_pre_handle = getattr(transformer, "signal_capture_norm1_pre_handle", None)
    if old_norm1_pre_handle is not None:
        old_norm1_pre_handle.remove()

    old_norm1_post_handle = getattr(transformer, "signal_capture_norm1_post_handle", None)
    if old_norm1_post_handle is not None:
        old_norm1_post_handle.remove()

    transformer.signal_capture_transformer_pre_handle = transformer.register_forward_pre_hook(
        transformer_signal_capture_pre_hook
    )
    transformer.signal_capture_transformer_post_handle = transformer.register_forward_hook(
        transformer_signal_capture_forward_hook
    )
    transformer.signal_capture_norm1_pre_handle = transformer.transformer_blocks[0].norm1.register_forward_pre_hook(
        lambda module, inputs: block0_norm1_signal_pre_hook(transformer, module, inputs)
    )
    transformer.signal_capture_norm1_post_handle = transformer.transformer_blocks[0].norm1.register_forward_hook(
        lambda module, inputs, output: block0_norm1_signal_forward_hook(transformer, module, inputs, output)
    )



def enable_signal_capture(transformer, num_steps, num_conditions):
    """启用严格定义四条曲线采集，不依赖 TeaCache 是否开启。"""
    transformer.signal_capture_enabled = True
    transformer.signal_capture_num_steps = int(num_steps)
    transformer.signal_capture_num_conditions = int(num_conditions)
    reset_signal_capture_runtime_state(transformer)
    register_signal_capture_hooks(transformer)


# 通过额外 hook 打印日志，避免把日志输出逻辑硬编码进 patched forward。
def register_teacache_step_logger(transformer):
    """给 transformer 注册 TeaCache 逐步日志 hook。"""
    old_handle = getattr(transformer, "teacache_step_log_handle", None)
    if old_handle is not None:
        old_handle.remove()

    transformer.teacache_step_log_handle = transformer.register_forward_hook(teacache_step_log_hook)


def set_teacache_runtime_options(transformer, rel_l1_thresh, print_step_logs):
    """切换 threshold / 日志开关，并清空上一轮运行遗留的缓存状态。"""
    transformer.teacache_rel_l1_thresh = float(rel_l1_thresh)
    transformer.teacache_print_step_logs = bool(print_step_logs)
    reset_teacache_runtime_state(transformer)


# ====================================================================
# [TeaCache 统计] 汇总逐步决策记录，生成条件维度与时间步维度的摘要
# 这些结果既用于终端打印，也可直接写入 JSON 报告。
# ====================================================================
def summarize_teacache_step_records(step_records, num_steps, num_conditions, threshold):
    """把逐步记录整理成可打印、可导出的结构化摘要。"""
    total_calls = len(step_records)
    action_counter = Counter(record["action"] for record in step_records)
    reason_counter = Counter(record["decision_reason"] for record in step_records)

    raw_values = [record["raw_rel_l1"] for record in step_records if record["raw_rel_l1"] is not None]
    scaled_values = [record["scaled_rel_l1"] for record in step_records if record["scaled_rel_l1"] is not None]
    score_values = [
        record["decision_accumulated_score"]
        for record in step_records
        if record["decision_accumulated_score"] is not None
    ]

    condition_buckets = []
    for condition_index in range(num_conditions):
        condition_records = [record for record in step_records if record["condition_index"] == condition_index]
        condition_raw_values = [record["raw_rel_l1"] for record in condition_records if record["raw_rel_l1"] is not None]
        condition_scaled_values = [
            record["scaled_rel_l1"] for record in condition_records if record["scaled_rel_l1"] is not None
        ]
        full_count = sum(1 for record in condition_records if record["action"] == "FULL")
        skip_count = sum(1 for record in condition_records if record["action"] == "SKIP")
        condition_buckets.append(
            {
                "condition_index": condition_index,
                "condition_number": condition_index + 1,
                "full": full_count,
                "skip": skip_count,
                "total": len(condition_records),
                "skip_ratio": skip_count / len(condition_records) if condition_records else 0.0,
                "avg_raw_rel_l1": mean_or_none(condition_raw_values),
                "avg_scaled_rel_l1": mean_or_none(condition_scaled_values),
                "max_scaled_rel_l1": max_or_none(condition_scaled_values),
            }
        )

    step_buckets = []
    for step_number in range(1, num_steps + 1):
        step_records_for_number = [record for record in step_records if record["step_number"] == step_number]
        step_raw_values = [record["raw_rel_l1"] for record in step_records_for_number if record["raw_rel_l1"] is not None]
        step_scaled_values = [
            record["scaled_rel_l1"] for record in step_records_for_number if record["scaled_rel_l1"] is not None
        ]
        step_score_values = [
            record["decision_accumulated_score"]
            for record in step_records_for_number
            if record["decision_accumulated_score"] is not None
        ]
        step_buckets.append(
            {
                "step_number": step_number,
                "full": sum(1 for record in step_records_for_number if record["action"] == "FULL"),
                "skip": sum(1 for record in step_records_for_number if record["action"] == "SKIP"),
                "avg_raw_rel_l1": mean_or_none(step_raw_values),
                "avg_scaled_rel_l1": mean_or_none(step_scaled_values),
                "max_scaled_rel_l1": max_or_none(step_scaled_values),
                "avg_decision_score": mean_or_none(step_score_values),
                "max_decision_score": max_or_none(step_score_values),
            }
        )

    return {
        "threshold": float(threshold),
        "num_steps": int(num_steps),
        "num_conditions": int(num_conditions),
        "full": int(action_counter.get("FULL", 0)),
        "skip": int(action_counter.get("SKIP", 0)),
        "total": int(total_calls),
        "skip_ratio": float(action_counter.get("SKIP", 0) / total_calls) if total_calls else 0.0,
        "reason_counts": {key: int(value) for key, value in sorted(reason_counter.items())},
        "raw_rel_l1_stats": {
            "avg": mean_or_none(raw_values),
            "min": min_or_none(raw_values),
            "max": max_or_none(raw_values),
        },
        "scaled_rel_l1_stats": {
            "avg": mean_or_none(scaled_values),
            "min": min_or_none(scaled_values),
            "max": max_or_none(scaled_values),
        },
        "decision_score_stats": {
            "avg": mean_or_none(score_values),
            "min": min_or_none(score_values),
            "max": max_or_none(score_values),
        },
        "per_condition": condition_buckets,
        "per_step": step_buckets,
    }


def print_teacache_summary(summary, title, detailed):
    """打印 TeaCache 汇总信息；可选详细模式。"""
    print(
        f"[TeaCache][{title}] full={summary['full']}, skip={summary['skip']}, "
        f"total={summary['total']}, skip_ratio={summary['skip_ratio']:.2%}, "
        f"threshold={summary['threshold']:.6f}"
    )
    print(
        f"[TeaCache][{title}] raw(avg/min/max)="
        f"{format_optional_float(summary['raw_rel_l1_stats']['avg'])}/"
        f"{format_optional_float(summary['raw_rel_l1_stats']['min'])}/"
        f"{format_optional_float(summary['raw_rel_l1_stats']['max'])}"
    )
    print(
        f"[TeaCache][{title}] scaled(avg/min/max)="
        f"{format_optional_float(summary['scaled_rel_l1_stats']['avg'])}/"
        f"{format_optional_float(summary['scaled_rel_l1_stats']['min'])}/"
        f"{format_optional_float(summary['scaled_rel_l1_stats']['max'])}"
    )
    print(
        f"[TeaCache][{title}] score(avg/min/max)="
        f"{format_optional_float(summary['decision_score_stats']['avg'])}/"
        f"{format_optional_float(summary['decision_score_stats']['min'])}/"
        f"{format_optional_float(summary['decision_score_stats']['max'])}"
    )

    if REPORT_CONFIG["print_reason_summary"]:
        print(f"[TeaCache][{title}] reason counts:")
        for reason_key, count in summary["reason_counts"].items():
            reason_text = TEACACHE_REASON_TEXT.get(reason_key, reason_key)
            print(f"  - {reason_text}: {count}")

    if detailed and REPORT_CONFIG["print_condition_summary"]:
        print(f"[TeaCache][{title}] per-condition summary:")
        for item in summary["per_condition"]:
            print(
                f"  - cond {item['condition_number']}/{summary['num_conditions']}: "
                f"full={item['full']}, skip={item['skip']}, skip_ratio={item['skip_ratio']:.2%}, "
                f"avg_raw={format_optional_float(item['avg_raw_rel_l1'])}, "
                f"avg_scaled={format_optional_float(item['avg_scaled_rel_l1'])}, "
                f"max_scaled={format_optional_float(item['max_scaled_rel_l1'])}"
            )

    if detailed and REPORT_CONFIG["print_step_summary"]:
        print(f"[TeaCache][{title}] per-step summary:")
        for item in summary["per_step"]:
            print(
                f"  - step {item['step_number']:02d}/{summary['num_steps']}: "
                f"full={item['full']}, skip={item['skip']}, "
                f"avg_raw={format_optional_float(item['avg_raw_rel_l1'])}, "
                f"avg_scaled={format_optional_float(item['avg_scaled_rel_l1'])}, "
                f"max_scaled={format_optional_float(item['max_scaled_rel_l1'])}, "
                f"avg_score={format_optional_float(item['avg_decision_score'])}, "
                f"max_score={format_optional_float(item['max_decision_score'])}"
            )


# ====================================================================
# [输出与报告] 统一管理运行目录、生成图像与 JSON 数据落盘
# ====================================================================
def ensure_output_dirs():
    """创建输出目录。"""
    for directory in OUTPUT_CONFIG.values():
        directory.mkdir(parents=True, exist_ok=True)


def next_available_path(directory, prefix, suffix):
    """生成一个不会覆盖旧文件的输出路径。"""
    directory.mkdir(parents=True, exist_ok=True)
    index = 1
    while (directory / f"{prefix}{index}{suffix}").exists():
        index += 1
    return directory / f"{prefix}{index}{suffix}"


def create_run_directory(base_directory):
    """创建带 UTC run ID 的唯一目录。"""
    base_directory.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = base_directory / run_id
    suffix = 1
    while candidate.exists():
        candidate = base_directory / f"{run_id}-{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate.name, candidate


def json_compatible(value):
    """把 pipeline config 转为可写入 JSON 的值。"""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if hasattr(value, "to_dict"):
        return json_compatible(value.to_dict())
    return str(value)


def write_json_atomic(path, payload):
    """在同目录原子写入 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(json_compatible(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def artifact_path(path):
    """返回相对 outputs 根目录的 POSIX 路径。"""
    return path.relative_to(OUTPUT_CONFIG["dir"]).as_posix()


def build_generation_metadata(pipe):
    """从当前 pipeline 和生成配置构造复现信息。"""
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        components = getattr(pipe, "components", {})
        scheduler = components.get("scheduler") if hasattr(components, "get") else None
    scheduler_config = getattr(scheduler, "config", {}) if scheduler is not None else {}
    transformer = getattr(pipe, "transformer", None)
    transformer_parameter = next(transformer.parameters()) if transformer is not None else None
    return {
        "model": {
            "path": (
                MODEL_CONFIG["local_model_path"].relative_to(script_dir).as_posix()
                if MODEL_CONFIG["local_model_path"].is_relative_to(script_dir)
                else MODEL_CONFIG["local_model_path"].as_posix()
            ),
            "pipeline_class": type(pipe).__name__,
            "transformer_class": type(transformer).__name__ if transformer is not None else None,
            "configured_device": MODEL_CONFIG["device"],
            "actual_device": (
                str(transformer_parameter.device) if transformer_parameter is not None else None
            ),
            "configured_torch_dtype": str(MODEL_CONFIG["torch_dtype"]),
            "actual_torch_dtype": (
                str(transformer_parameter.dtype) if transformer_parameter is not None else None
            ),
        },
        "scheduler": {
            "class_name": type(scheduler).__name__ if scheduler is not None else None,
            "config": json_compatible(dict(scheduler_config)),
        },
        "num_inference_steps": GENERATION_CONFIG["num_inference_steps"],
        "guidance_scale": GENERATION_CONFIG["guidance_scale"],
        "width": GENERATION_CONFIG["width"],
        "height": GENERATION_CONFIG["height"],
        "negative_prompt": PROMPT_CONFIG["negative_prompt"],
        "prompts": [PROMPT_CONFIG["prompt"]],
        "seeds": [GENERATION_CONFIG["seed"]],
        "seed_policy": "configured seed",
    }


def build_artifacts(images=None, plots=None, reports=None):
    """构造统一的 artifact 相对路径索引。"""
    return {
        "images": [artifact_path(path) for path in images or [] if path is not None],
        "plots": [artifact_path(path) for path in plots or [] if path is not None],
        "reports": [artifact_path(path) for path in reports or [] if path is not None],
    }


def save_numbered_output_image(image, teacache_enabled, threshold):
    """把 main/plain 图片保存到 outputs 根目录。"""
    state = "on" if teacache_enabled else "off"
    actual_threshold = float(threshold) if teacache_enabled else 0.0
    prefix = f"teacache_{state}_{GENERATION_CONFIG['seed']}_{threshold_tag(actual_threshold)}_"
    save_path = next_available_path(OUTPUT_CONFIG["dir"], prefix, ".png")
    image.save(save_path)
    return save_path


def save_sweep_image(image, sweep_directory, threshold):
    """把 sweep 图片以固定 threshold 文件名写入本次 run 目录。"""
    save_path = sweep_directory / f"teacache_threshold_{threshold_tag(threshold)}.png"
    image.save(save_path)
    return save_path


def save_sweep_baseline_image(image, sweep_directory):
    """保存本次 sweep 共用的 TeaCache-off baseline。"""
    save_path = sweep_directory / "baseline.png"
    image.save(save_path)
    return save_path


def save_sweep_contact_sheet(items, sweep_directory):
    """将 baseline 与升序 threshold 图片拼成带表头的单行对照图。"""
    if not items:
        raise ValueError("contact sheet 至少需要一张图片。")

    source_images = []
    try:
        for item in items:
            with Image.open(item["path"]) as image:
                source_images.append(image.convert("RGB"))

        thumbnail_height = min(768, min(image.height for image in source_images))
        header_height = 64
        margin = 12
        thumbnails = []
        for image in source_images:
            width = max(1, round(image.width * thumbnail_height / image.height))
            thumbnails.append(image.resize((width, thumbnail_height), Image.Resampling.LANCZOS))

        sheet_width = margin + sum(image.width + margin for image in thumbnails)
        sheet_height = margin + header_height + thumbnail_height + margin
        sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=22)
        x = margin
        for item, image in zip(items, thumbnails):
            label = item["label"]
            label_box = draw.textbbox((0, 0), label, font=font)
            label_width = label_box[2] - label_box[0]
            label_x = x + max(0, (image.width - label_width) // 2)
            draw.text((label_x, margin + 18), label, fill="black", font=font)
            sheet.paste(image, (x, margin + header_height))
            x += image.width + margin

        save_path = sweep_directory / "sweep_contact_sheet.png"
        sheet.save(save_path)
        return save_path
    finally:
        for image in source_images:
            image.close()


def summarize_signal_capture_records(signal_records, num_steps, num_conditions):
    """把严格定义四条曲线的逐步记录整理成按 step 聚合的结果。"""
    metric_keys = [
        "model_output_rel_l1",
        "timestep_embedding_rel_l1",
        "modulated_noisy_input_rel_l1",
        "noisy_input_rel_l1",
    ]

    per_step = []
    for step_number in range(1, num_steps + 1):
        step_records = [record for record in signal_records if record["step_number"] == step_number]
        aggregated = {
            "step_number": int(step_number),
            "step_fraction": float(step_number / num_steps),
        }
        for metric_key in metric_keys:
            metric_values = [record[metric_key] for record in step_records if record[metric_key] is not None]
            aggregated[metric_key] = mean_or_none(metric_values)
        per_step.append(aggregated)

    return {
        "num_steps": int(num_steps),
        "num_conditions": int(num_conditions),
        "records": signal_records,
        "per_step": per_step,
    }


def build_diffusion_signal_payload(signal_summary):
    """构造四种扩散信号的数值数据。"""
    per_step = signal_summary["per_step"]
    return {
        "steps": [item["step_number"] for item in per_step],
        "diffusion_percent": [item["step_fraction"] * 100.0 for item in per_step],
        "model_output": [item["model_output_rel_l1"] for item in per_step],
        "timestep_embedding": [item["timestep_embedding_rel_l1"] for item in per_step],
        "timestep_embedding_modulated_noisy_input": [
            item["modulated_noisy_input_rel_l1"] for item in per_step
        ],
        "noisy_input": [item["noisy_input_rel_l1"] for item in per_step],
    }


def maybe_save_diffusion_signal_report(
    pipe,
    run_id,
    run_label,
    threshold,
    teacache_enabled,
    image_path,
    report_path,
):
    """在已启用信号采集时保存扩散信号 JSON。"""
    if not DIFFUSION_SIGNAL_REPORT_CONFIG["enabled"]:
        return None, None

    transformer = pipe.transformer
    signal_records = [dict(record) for record in getattr(transformer, "signal_capture_records", [])]
    if not signal_records:
        print(f"[TeaCache][{run_label}] 未采集到严格定义四条曲线数据，跳过扩散过程报告")
        return None, None

    signal_summary = summarize_signal_capture_records(
        signal_records=signal_records,
        num_steps=transformer.signal_capture_num_steps,
        num_conditions=transformer.signal_capture_num_conditions,
    )
    signal_payload = build_diffusion_signal_payload(signal_summary)

    if DIFFUSION_SIGNAL_REPORT_CONFIG["save_json_report"]:
        report_payload = {
            "run_id": run_id,
            "path_base": "outputs",
            "run_label": run_label,
            "generation": build_generation_metadata(pipe),
            "teacache": {
                "enabled": bool(teacache_enabled),
                "threshold": float(threshold) if teacache_enabled else 0.0,
            },
            "artifacts": build_artifacts(images=[image_path], reports=[report_path]),
            "signal_summary": signal_summary,
            "signals": signal_payload,
        }
        write_json_atomic(report_path, report_payload)
        print(f"[TeaCache][{run_label}] 扩散过程数据已保存: {report_path}")
        return report_path, signal_summary

    return None, signal_summary


def build_run_report(
    pipe,
    run_id,
    run_label,
    threshold,
    summary,
    step_records,
    num_conditions,
    image_path,
    report_path,
    diffusion_report_path,
    elapsed_seconds,
):
    """构造单次 TeaCache 运行的结构化报告。"""
    return {
        "run_id": run_id,
        "path_base": "outputs",
        "run_label": run_label,
        "generation": build_generation_metadata(pipe),
        "teacache": {
            "enabled": True,
            "threshold": float(threshold),
            "num_conditions": int(num_conditions),
            "coefficients": list(TEACACHE_CONFIG["coefficients"]),
        },
        "artifacts": build_artifacts(
            images=[image_path],
            reports=[report_path, diffusion_report_path],
        ),
        "summary": summary,
        "step_records": step_records,
        "elapsed_seconds": float(elapsed_seconds),
    }


# ====================================================================
# [TeaCache 主逻辑] 通过替换 transformer.forward 接入缓存复用与跳步决策
# 这里是脚本最核心的运行路径，负责判断 FULL / SKIP，并记录逐步信息。
# ====================================================================
def teacache_cosmos_forward(
    self,
    hidden_states,
    timestep,
    encoder_hidden_states,
    block_controlnet_hidden_states=None,
    attention_mask=None,
    fps=None,
    condition_mask=None,
    padding_mask=None,
    return_dict=True,
):
    """CosmosTransformer3DModel 的 forward 打补丁版本，加入 TeaCache 跳步逻辑。"""
    batch_size, _, num_frames, height, width = hidden_states.shape

    # 1) 预处理输入：拼接条件掩码 / padding 掩码，并整理 attention mask 的形状。
    if condition_mask is not None:
        hidden_states = torch.cat([hidden_states, condition_mask], dim=1)

    if self.config.concat_padding_mask:
        if padding_mask is None:
            raise ValueError("padding_mask is required when concat_padding_mask=True")

        padding_mask_resized = resize(
            padding_mask, list(hidden_states.shape[-2:]), interpolation=InterpolationMode.NEAREST
        )
        hidden_states = torch.cat(
            [hidden_states, padding_mask_resized.unsqueeze(2).repeat(batch_size, 1, num_frames, 1, 1)], dim=1
        )

    if attention_mask is not None:
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)

    # 2) 位置编码与 patch 信息。
    image_rotary_emb = self.rope(hidden_states, fps=fps)
    extra_pos_emb = self.learnable_pos_embed(hidden_states) if self.config.extra_pos_embed_type else None

    p_t, p_h, p_w = self.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    hidden_states = self.patch_embed(hidden_states)
    hidden_states = hidden_states.flatten(1, 3)

    # 3) 计算时间步嵌入；兼容 [T] 与 [B, 1, T, 1, 1] 两种 timestep 形状。
    if timestep.ndim == 1:
        temb, embedded_timestep = self.time_embed(hidden_states, timestep)
    elif timestep.ndim == 5:
        assert timestep.shape == (batch_size, 1, num_frames, 1, 1), (
            f"Expected timestep to have shape [B, 1, T, 1, 1], but got {timestep.shape}"
        )
        timestep = timestep.flatten()
        temb, embedded_timestep = self.time_embed(hidden_states, timestep)
        temb, embedded_timestep = (
            x.view(batch_size, post_patch_num_frames, 1, 1, -1)
            .expand(-1, -1, post_patch_height, post_patch_width, -1)
            .flatten(1, 3)
            for x in (temb, embedded_timestep)
        )
    else:
        raise ValueError(f"Expected timestep to have shape [B, 1, T, 1, 1] or [T], but got {timestep.shape}")

    # 4) 处理文本 / 图像条件输入。
    text_context, img_context = (
        encoder_hidden_states if isinstance(encoder_hidden_states, tuple) else (encoder_hidden_states, None)
    )
    if self.config.use_crossattn_projection:
        text_context = self.crossattn_proj(text_context)

    if img_context is not None and self.config.img_context_dim_in:
        img_context = self.img_context_proj(img_context)

    processed_encoder_hidden_states = (
        (text_context, img_context) if isinstance(encoder_hidden_states, tuple) else text_context
    )

    # 5) 预先整理 ControlNet 残差，避免在主循环里重复计算索引关系。
    controlnet_block_index_map = {}
    if block_controlnet_hidden_states is not None:
        n_blocks = len(self.transformer_blocks)
        controlnet_block_index_map = {
            block_idx: block_controlnet_hidden_states[idx]
            for idx, block_idx in list(enumerate(range(0, n_blocks, self.config.controlnet_block_every_n)))
        }

    # 6) TeaCache 判断阶段：先估计当前步与上一缓存步之间的特征变化，再决定是否跳过 Transformer 主体计算。
    enable_teacache = getattr(self, "enable_teacache", False)
    record_teacache_call = hasattr(self, "teacache_num_steps")
    should_calc = True
    num_conditions = getattr(self, "teacache_num_conditions", 1)
    call_idx = getattr(self, "teacache_call_idx", 0)
    cache_slot = call_idx % num_conditions
    step_idx = call_idx // num_conditions
    decision_reason = "teacache_disabled"
    raw_rel_l1 = None
    scaled_rel_l1 = None
    decision_accumulated_score = None

    if enable_teacache:

        mod_base = hidden_states + extra_pos_emb if extra_pos_emb is not None else hidden_states
        modulated_inp, _ = self.transformer_blocks[0].norm1(mod_base, embedded_timestep, temb)

        previous_modulated_input = self.teacache_previous_modulated_input[cache_slot]
        previous_residual = self.teacache_previous_residual[cache_slot]

        # 首步和末步强制完整计算，保证序列起点/终点稳定；
        # 对于 CFG 多条件场景，每个 condition 分支维护自己的缓存槽位。
        if step_idx == 0 or step_idx == self.teacache_num_steps - 1:
            should_calc = True
            decision_reason = "boundary_step"
            self.teacache_accumulated_rel_l1_distance[cache_slot] = 0.0
        elif previous_modulated_input is None or previous_residual is None:
            should_calc = True
            decision_reason = "cache_not_ready"
            self.teacache_accumulated_rel_l1_distance[cache_slot] = 0.0
        else:
            raw_rel_l1 = (
                (modulated_inp - previous_modulated_input).abs().mean()
                / (previous_modulated_input.abs().mean() + 1e-8)
            ).detach().float().cpu().item()
            scaled_rel_l1 = float(self.teacache_rescale_func(raw_rel_l1))
            self.teacache_accumulated_rel_l1_distance[cache_slot] += scaled_rel_l1
            decision_accumulated_score = float(self.teacache_accumulated_rel_l1_distance[cache_slot])
            should_calc = decision_accumulated_score >= self.teacache_rel_l1_thresh
            if should_calc:
                decision_reason = "threshold_reached"
                self.teacache_accumulated_rel_l1_distance[cache_slot] = 0.0
            else:
                decision_reason = "below_threshold"

        if decision_accumulated_score is None:
            decision_accumulated_score = float(self.teacache_accumulated_rel_l1_distance[cache_slot])

        self.teacache_previous_modulated_input[cache_slot] = modulated_inp.detach()

    if record_teacache_call:
        self.teacache_call_idx = call_idx + 1
        if self.teacache_call_idx == self.teacache_num_steps * num_conditions:
            self.teacache_call_idx = 0

    # 7) 执行主干计算：要么复用上一轮 residual，要么完整跑一遍 transformer blocks。
    if enable_teacache and not should_calc:
        hidden_states = hidden_states + self.teacache_previous_residual[cache_slot]
        self.teacache_skip_count += 1
        action = "SKIP"
    else:
        ori_hidden_states = hidden_states
        for block_idx, block in enumerate(self.transformer_blocks):
            controlnet_residual = controlnet_block_index_map.get(block_idx)
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    processed_encoder_hidden_states,
                    embedded_timestep,
                    temb,
                    image_rotary_emb,
                    extra_pos_emb,
                    attention_mask,
                    controlnet_residual,
                )
            else:
                hidden_states = block(
                    hidden_states,
                    processed_encoder_hidden_states,
                    embedded_timestep,
                    temb,
                    image_rotary_emb,
                    extra_pos_emb,
                    attention_mask,
                    controlnet_residual,
                )

        action = "FULL"
        if record_teacache_call:
            if enable_teacache:
                self.teacache_previous_residual[cache_slot] = (hidden_states - ori_hidden_states).detach()
            self.teacache_full_count += 1

    # 这里不直接 print，而是把本次决策结果记录下来，交给外部 forward hook 统一打印。
    if record_teacache_call:
        threshold = float(self.teacache_rel_l1_thresh) if enable_teacache else 0.0
        carry_over = (
            float(self.teacache_accumulated_rel_l1_distance[cache_slot]) if enable_teacache else 0.0
        )
        step_info = {
            "call_index": int(call_idx),
            "step_index": int(step_idx),
            "step_number": int(step_idx + 1),
            "num_steps": int(self.teacache_num_steps),
            "condition_index": int(cache_slot),
            "condition_number": int(cache_slot + 1),
            "num_conditions": int(num_conditions),
            "action": action,
            "decision_reason": decision_reason,
            "raw_rel_l1": raw_rel_l1,
            "scaled_rel_l1": scaled_rel_l1,
            "decision_accumulated_score": decision_accumulated_score,
            "carry_over_accumulated_score": carry_over,
            "threshold": threshold,
        }
        self.teacache_last_step_info = step_info
        self.teacache_step_records.append(step_info)

    # 8) 输出层与 unpatchify，还原成最终视频/图像特征布局。
    hidden_states = self.norm_out(hidden_states, embedded_timestep, temb)
    hidden_states = self.proj_out(hidden_states)
    hidden_states = hidden_states.unflatten(2, (p_h, p_w, p_t, -1))
    hidden_states = hidden_states.unflatten(1, (post_patch_num_frames, post_patch_height, post_patch_width))
    hidden_states = hidden_states.permute(0, 7, 1, 6, 2, 4, 3, 5)
    hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    if not return_dict:
        return (hidden_states,)

    return Transformer2DModelOutput(sample=hidden_states)


# ====================================================================
# [运行入口] 封装单次运行、阈值扫描与主流程入口
# 负责把配置、TeaCache、信号采集、输出报告串成完整实验流程。
# ====================================================================
def enable_teacache(transformer, num_steps, num_conditions, rel_l1_thresh, coefficients, print_step_logs=False):
    """为指定 transformer 实例打补丁，并初始化 TeaCache 配置与运行时状态。"""
    transformer.forward = types.MethodType(teacache_cosmos_forward, transformer)
    transformer.enable_teacache = True
    transformer.teacache_num_steps = int(num_steps)
    transformer.teacache_num_conditions = int(num_conditions)
    transformer.teacache_coefficients = list(coefficients)
    transformer.teacache_rescale_func = np.poly1d(coefficients)

    set_teacache_runtime_options(
        transformer,
        rel_l1_thresh=rel_l1_thresh,
        print_step_logs=print_step_logs,
    )
    register_teacache_step_logger(transformer)


def run_generation(
    pipe,
    run_id,
    output_directory,
    threshold,
    print_step_logs,
    run_label,
    print_detailed_summary,
    save_image,
    sweep=False,
):
    """运行一次 TeaCache 生成并保存图片与数值报告。"""
    transformer = pipe.transformer
    transformer.enable_teacache = True
    set_teacache_runtime_options(
        transformer,
        rel_l1_thresh=threshold,
        print_step_logs=print_step_logs,
    )
    reset_signal_capture_runtime_state(transformer)

    print(f"开始运行 {run_label}: threshold={threshold:.6f}, step_logs={print_step_logs}")
    started_at = time.perf_counter()
    output = pipe(**build_generation_kwargs())  # type: ignore
    elapsed_seconds = time.perf_counter() - started_at
    image = output.images[0]  # type: ignore

    image_path = None
    if save_image:
        image_path = (
            save_sweep_image(image, output_directory, threshold)
            if sweep
            else save_numbered_output_image(image, teacache_enabled=True, threshold=threshold)
        )
        print(f"[TeaCache][{run_label}] 图像已保存: {image_path}")

    report_directory = output_directory / "report" if sweep else output_directory
    report_directory.mkdir(parents=True, exist_ok=True)
    tag = threshold_tag(threshold)
    report_path = report_directory / (
        f"teacache_report_{tag}.json" if sweep else "teacache_report.json"
    )
    diffusion_report_path = report_directory / (
        f"diffusion_signal_report_{tag}.json" if sweep else "diffusion_signal_report.json"
    )
    saved_diffusion_report_path, _ = maybe_save_diffusion_signal_report(
        pipe=pipe,
        run_id=run_id,
        run_label=run_label,
        threshold=threshold,
        teacache_enabled=True,
        image_path=image_path,
        report_path=diffusion_report_path,
    )

    step_records = [dict(record) for record in transformer.teacache_step_records]
    summary = summarize_teacache_step_records(
        step_records=step_records,
        num_steps=transformer.teacache_num_steps,
        num_conditions=transformer.teacache_num_conditions,
        threshold=threshold,
    )
    print_teacache_summary(summary, title=run_label, detailed=print_detailed_summary)

    saved_report_path = None
    if REPORT_CONFIG["save_json_report"]:
        report_payload = build_run_report(
            pipe=pipe,
            run_id=run_id,
            run_label=run_label,
            threshold=threshold,
            summary=summary,
            step_records=step_records,
            num_conditions=transformer.teacache_num_conditions,
            image_path=image_path,
            report_path=report_path,
            diffusion_report_path=saved_diffusion_report_path,
            elapsed_seconds=elapsed_seconds,
        )
        write_json_atomic(report_path, report_payload)
        saved_report_path = report_path
        print(f"[TeaCache][{run_label}] JSON 报告已保存: {report_path}")

    return {
        "image_path": image_path,
        "summary": summary,
        "step_records": step_records,
        "elapsed_seconds": float(elapsed_seconds),
        "report_path": saved_report_path,
        "diffusion_report_path": saved_diffusion_report_path,
    }


def run_threshold_sweep(pipe, thresholds):
    """先生成 TeaCache-off baseline，再按升序 threshold 运行 sweep。"""
    run_id, sweep_directory = create_run_directory(OUTPUT_CONFIG["sweeps_dir"])
    report_directory = sweep_directory / "report"
    report_directory.mkdir(parents=True, exist_ok=True)
    print("开始 threshold sweep:", ", ".join(threshold_text(threshold) for threshold in thresholds))

    transformer = pipe.transformer
    transformer.enable_teacache = False
    set_teacache_runtime_options(transformer, rel_l1_thresh=0.0, print_step_logs=False)
    reset_signal_capture_runtime_state(transformer)
    baseline_started_at = time.perf_counter()
    baseline_output = pipe(**build_generation_kwargs())  # type: ignore
    baseline_elapsed_seconds = time.perf_counter() - baseline_started_at
    baseline_image = baseline_output.images[0]  # type: ignore
    baseline_image_path = (
        save_sweep_baseline_image(baseline_image, sweep_directory)
        if THRESHOLD_SWEEP_CONFIG["save_images"]
        else None
    )
    baseline_diffusion_report_path, baseline_signal_summary = maybe_save_diffusion_signal_report(
        pipe=pipe,
        run_id=run_id,
        run_label="baseline",
        threshold=0.0,
        teacache_enabled=False,
        image_path=baseline_image_path,
        report_path=report_directory / "diffusion_signal_report_baseline.json",
    )
    baseline_step_records = [dict(record) for record in transformer.teacache_step_records]
    baseline_summary = summarize_teacache_step_records(
        step_records=baseline_step_records,
        num_steps=transformer.teacache_num_steps,
        num_conditions=transformer.teacache_num_conditions,
        threshold=0.0,
    )
    baseline_result = {
        "label": "Baseline (TeaCache off)",
        "teacache_enabled": False,
        "threshold": None,
        "full": baseline_summary["full"],
        "skip": baseline_summary["skip"],
        "total": baseline_summary["total"],
        "skip_ratio": baseline_summary["skip_ratio"],
        "elapsed_seconds": float(baseline_elapsed_seconds),
        "image_path": artifact_path(baseline_image_path) if baseline_image_path is not None else None,
        "diffusion_signal_report_path": (
            artifact_path(baseline_diffusion_report_path)
            if baseline_diffusion_report_path is not None
            else None
        ),
        "summary": baseline_summary,
        "step_records": baseline_step_records,
        "signal_summary": baseline_signal_summary,
    }

    sweep_results = []
    for threshold in thresholds:
        result = run_generation(
            pipe=pipe,
            run_id=run_id,
            output_directory=sweep_directory,
            threshold=threshold,
            print_step_logs=THRESHOLD_SWEEP_CONFIG["print_step_logs"],
            run_label=f"sweep_{threshold_tag(threshold)}",
            print_detailed_summary=THRESHOLD_SWEEP_CONFIG["print_detailed_summary"],
            save_image=THRESHOLD_SWEEP_CONFIG["save_images"],
            sweep=True,
        )
        summary = result["summary"]
        sweep_results.append(
            {
                "label": f"Threshold = {threshold_text(threshold)}",
                "teacache_enabled": True,
                "threshold": threshold,
                "full": summary["full"],
                "skip": summary["skip"],
                "total": summary["total"],
                "skip_ratio": summary["skip_ratio"],
                "avg_raw_rel_l1": summary["raw_rel_l1_stats"]["avg"],
                "avg_scaled_rel_l1": summary["scaled_rel_l1_stats"]["avg"],
                "avg_decision_score": summary["decision_score_stats"]["avg"],
                "elapsed_seconds": result["elapsed_seconds"],
                "image_path": (
                    artifact_path(result["image_path"]) if result["image_path"] is not None else None
                ),
                "teacache_report_path": (
                    artifact_path(result["report_path"]) if result["report_path"] is not None else None
                ),
                "diffusion_signal_report_path": (
                    artifact_path(result["diffusion_report_path"])
                    if result["diffusion_report_path"] is not None
                    else None
                ),
            }
        )

    contact_sheet_path = None
    if THRESHOLD_SWEEP_CONFIG["save_contact_sheet"]:
        contact_items = [{"label": baseline_result["label"], "path": baseline_image_path}]
        contact_items.extend(
            {
                "label": item["label"],
                "path": OUTPUT_CONFIG["dir"] / item["image_path"],
            }
            for item in sweep_results
        )
        contact_sheet_path = save_sweep_contact_sheet(contact_items, sweep_directory)
        print(f"[TeaCache][sweep] 横向拼图已保存: {contact_sheet_path}")

    print("[TeaCache][sweep] 汇总对比:")
    for item in sweep_results:
        print(
            f"  - threshold={threshold_text(item['threshold'])}: "
            f"full={item['full']}, skip={item['skip']}, total={item['total']}, "
            f"skip_ratio={item['skip_ratio']:.2%}, "
            f"avg_raw={format_optional_float(item['avg_raw_rel_l1'])}, "
            f"avg_scaled={format_optional_float(item['avg_scaled_rel_l1'])}, "
            f"avg_score={format_optional_float(item['avg_decision_score'])}"
        )

    sweep_report_path = None
    if REPORT_CONFIG["save_sweep_summary_json"]:
        sweep_report_path = sweep_directory / "threshold_sweep_summary.json"
        image_paths = [
            *([baseline_image_path] if baseline_image_path is not None else []),
            *[
                OUTPUT_CONFIG["dir"] / item["image_path"]
                for item in sweep_results
                if item["image_path"] is not None
            ],
            *([contact_sheet_path] if contact_sheet_path is not None else []),
        ]
        report_paths = [
            *(
                [baseline_diffusion_report_path]
                if baseline_diffusion_report_path is not None
                else []
            ),
            *[
                OUTPUT_CONFIG["dir"] / path
                for item in sweep_results
                for path in (item["teacache_report_path"], item["diffusion_signal_report_path"])
                if path is not None
            ],
        ]
        sweep_payload = {
            "run_id": run_id,
            "path_base": "outputs",
            "generation": build_generation_metadata(pipe),
            "teacache": {
                "enabled": True,
                "thresholds": thresholds,
                "coefficients": list(TEACACHE_CONFIG["coefficients"]),
            },
            "artifacts": build_artifacts(
                images=image_paths,
                reports=[*report_paths, sweep_report_path],
            ),
            "baseline": baseline_result,
            "contact_sheet_path": (
                artifact_path(contact_sheet_path) if contact_sheet_path is not None else None
            ),
            "results": sweep_results,
        }
        write_json_atomic(sweep_report_path, sweep_payload)
        print(f"[TeaCache][sweep] 汇总 JSON 已保存: {sweep_report_path}")

    return sweep_results, sweep_report_path


def run_plain_generation(pipe, run_id, output_directory):
    """在关闭 TeaCache 时执行普通生成并保存数值报告。"""
    print("TeaCache 未启用，开始普通生成...")
    reset_signal_capture_runtime_state(pipe.transformer)
    output = pipe(**build_generation_kwargs())  # type: ignore
    image = output.images[0]  # type: ignore
    image_path = save_numbered_output_image(image, teacache_enabled=False, threshold=0.0)
    diffusion_report_path = output_directory / "diffusion_signal_report.json"
    saved_diffusion_report_path, _ = maybe_save_diffusion_signal_report(
        pipe=pipe,
        run_id=run_id,
        run_label="plain",
        threshold=0.0,
        teacache_enabled=False,
        image_path=image_path,
        report_path=diffusion_report_path,
    )
    print(f"普通生成完成，图像已保存为 {image_path}")
    return {
        "image_path": image_path,
        "report_path": None,
        "diffusion_report_path": saved_diffusion_report_path,
    }


def save_invocation_summary(pipe, run_id, run_directory, run_label, result):
    """保存一次 main/plain 调用的 artifact 索引。"""
    summary_path = run_directory / "invocation_summary.json"
    report_paths = [result["report_path"], result["diffusion_report_path"]]
    payload = {
        "run_id": run_id,
        "path_base": "outputs",
        "run_label": run_label,
        "generation": build_generation_metadata(pipe),
        "teacache": {
            "enabled": run_label == "main",
            "threshold": float(TEACACHE_CONFIG["rel_l1_thresh"]) if run_label == "main" else 0.0,
        },
        "artifacts": build_artifacts(
            images=[result["image_path"]],
            reports=[
                *[path for path in report_paths if path is not None],
                summary_path,
            ],
        ),
    }
    write_json_atomic(summary_path, payload)
    print(f"本次调用索引已保存: {summary_path}")
    return summary_path


def main():
    """主入口：运行普通 on/off，或只运行一次带 baseline 的 threshold sweep。"""
    validate_config()
    sweep_thresholds = None
    if THRESHOLD_SWEEP_CONFIG["enabled"]:
        if not TEACACHE_CONFIG["enabled"]:
            raise ValueError("threshold sweep 需要 TEACACHE_CONFIG.enabled=True。")
        sweep_thresholds = validated_sweep_thresholds()

    device = configured_device()
    validate_runtime_device(device)

    ensure_output_dirs()

    print("正在初始化 ModularPipeline...")
    pipe = ModularPipeline.from_pretrained(MODEL_CONFIG["local_model_path"])

    print("正在载入底层组件权重...")
    pipe.load_components(
        pretrained_model_name_or_path=str(MODEL_CONFIG["local_model_path"]),
        torch_dtype=MODEL_CONFIG["torch_dtype"],
        local_files_only=True,
    )

    pipe.guider.guidance_scale = GENERATION_CONFIG["guidance_scale"]
    if not math.isclose(
        float(pipe.guider.guidance_scale),
        float(GENERATION_CONFIG["guidance_scale"]),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise RuntimeError(
            f"实际 CFG 为 {pipe.guider.guidance_scale}，预期为 {GENERATION_CONFIG['guidance_scale']}。"
        )
    pipe.transformer.signal_capture_enabled = False
    if DIFFUSION_SIGNAL_REPORT_CONFIG["enabled"]:
        enable_signal_capture(
            pipe.transformer,
            num_steps=GENERATION_CONFIG["num_inference_steps"],
            num_conditions=pipe.guider.num_conditions,
        )
    if TEACACHE_CONFIG["enabled"]:
        enable_teacache(
            pipe.transformer,
            num_steps=GENERATION_CONFIG["num_inference_steps"],
            num_conditions=pipe.guider.num_conditions,
            rel_l1_thresh=TEACACHE_CONFIG["rel_l1_thresh"],
            coefficients=TEACACHE_CONFIG["coefficients"],
            print_step_logs=TEACACHE_CONFIG["print_step_logs"],
        )

    pipe = pipe.to(device)
    print(f"模型已成功加载至 {device}")
    active_thresholds = (
        sweep_thresholds
        if sweep_thresholds is not None
        else [
            finite_positive_threshold(TEACACHE_CONFIG["rel_l1_thresh"], "rel_l1_thresh")
            if TEACACHE_CONFIG["enabled"]
            else 0.0
        ]
    )
    print(
        "当前配置: "
        f"steps={GENERATION_CONFIG['num_inference_steps']}, "
        f"guidance_scale={GENERATION_CONFIG['guidance_scale']}, "
        f"thresholds={active_thresholds}, "
        f"conditions={pipe.guider.num_conditions}, "
        f"step_logs={TEACACHE_CONFIG['print_step_logs']}, "
        f"sweep={THRESHOLD_SWEEP_CONFIG['enabled']}"
    )

    if THRESHOLD_SWEEP_CONFIG["enabled"]:
        run_threshold_sweep(pipe, sweep_thresholds)
        return

    run_id, run_directory = create_run_directory(OUTPUT_CONFIG["runs_dir"])
    if TEACACHE_CONFIG["enabled"]:
        main_result = run_generation(
            pipe=pipe,
            run_id=run_id,
            output_directory=run_directory,
            threshold=TEACACHE_CONFIG["rel_l1_thresh"],
            print_step_logs=TEACACHE_CONFIG["print_step_logs"],
            run_label="main",
            print_detailed_summary=True,
            save_image=True,
        )
        print(f"图像生成完毕并已保存为 {main_result['image_path']}")
        save_invocation_summary(pipe, run_id, run_directory, "main", main_result)
    else:
        plain_result = run_plain_generation(pipe, run_id, run_directory)
        save_invocation_summary(pipe, run_id, run_directory, "plain", plain_result)


if __name__ == "__main__":
    main()
