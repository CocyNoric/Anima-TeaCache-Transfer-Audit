from __future__ import annotations

import hashlib
import json
import math
import os
import random
import secrets
import sys
import time
import traceback
import types
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG = {
    "model_path": PROJECT_ROOT / "Anima-Base-v1.0-Diffusers",
    "output_root": PROJECT_ROOT / "outputs",
    "runs_dir": PROJECT_ROOT / "outputs" / "benchmark_teacache_quality",
    "device": "cuda",
    "torch_dtype": "bfloat16",
    "num_inference_steps": 30,
    "guidance_scale": 4.0,
    "width": 864,
    "height": 1536,
    "negative_prompt": (
        "worst quality, low quality, score_1, score_2, score_3, artist name, "
        "blurry, jpeg artifacts, chromatic aberration"
    ),
}

'''
SAMPLING_CONFIG.mode = "fixed" | "random"
SAMPLING_CONFIG.fixed_prompt / fixed_seed
SAMPLING_CONFIG.prompt_path / generation_count / master_seed

BENCHMARK_CONFIG.threshold_mode = "single" | "sweep"
BENCHMARK_CONFIG.single_threshold / sweep_thresholds
BENCHMARK_CONFIG.save_individual_images / save_comparison_montages
'''
SAMPLING_CONFIG = {
    "mode": "random",
    "generation_count": 25,
    "fixed_prompt": (
        r"masterpiece, best quality, score_7, safe,very aesthetic, masterpiece, best quality, ultra-detailed,pale_skin,fair_skin, high contrast,huge filesize,hatsune miku,hiramado miku,kowareta sekai to utaenai miku,project sekai,vocaloid,1girl,absurdly long hair,baby's-breath,backlighting,bare shoulders,basil leaf,blue eyes,blue hair,blue theme,blurry,blurry background,bokeh,bouquet,closed mouth,daisy \(flower\),depth of field,detached sleeves,dot nose,double horizontal stripe,elbow gloves,eyelashes,falling petals,floating,floating hair,floating object,floating window,flower,gloves,gold trim,hair between eyes,hair ornament,hair ribbon,half-closed eyes,happy,head tilt,high collar,holding,holding bouquet,leaf,light particles,lily \(flower\),limited palette,long hair,neck ribbon,official alternate costume,official alternate hairstyle,olive,pale color,pastel colors,petals,ribbon,sidelocks,smile,solo,straight-on,straight hair,striped ribbon,twintails,upper body,very long hair,white flower,white gloves,white petals,white ribbon,white theme,wide sleeves,window,x hair ornament,yellow ribbon,yellow theme,dark,, (masterpiece, best quality, amazing quality, very aesthetic, extremely detailed, very detailed, absurdres, newest, highres, score_9, score_8,score_7,year2025),(anime screenshot:2),official art,Blurry up close,dynamic pose,dynamic angle, masterpiece, best, newest, absurdres, highres, highly detailed, quality, @Nyte Tyde, Motion Trail, Ghosting Effect, No lineart"
    ),
    "fixed_seed": 42,
    "prompt_path": PROJECT_ROOT / "prompts.txt",
    "master_seed": None,
    "generation_seed_upper_bound": 2**63,
}

BENCHMARK_CONFIG = {
    "threshold_mode": "sweep",
    "single_threshold": 0.05,
    "sweep_thresholds": [
    0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050,
    0.055, 0.060, 0.065, 0.070, 0.075, 0.080, 0.085, 0.090,
    0.095, 0.100, 0.150, 0.200
    ],
    "teacache_coefficients": [
        5.384132316664225,
        -11.928685653412527,
        10.35436059683138,
        -1.3839768671010075,
        0.07568899807366443,
    ],
    "print_step_logs": False,
    "save_individual_images": True,
    "save_comparison_montages": True,
    "montage_panel_width": 360,
}

TEACACHE_REASON_TEXT = {
    "teacache_disabled": "TeaCache disabled",
    "boundary_step": "first/last step forced full",
    "cache_not_ready": "cache not ready",
    "below_threshold": "below threshold",
    "threshold_reached": "threshold reached",
}

# Third-party runtime dependencies are deliberately loaded inside main(). This keeps
# importing this file from loading a model, creating CUDA state, or downloading metrics.
torch = None
np = None
ModularPipeline = None
Transformer2DModelOutput = None
InterpolationMode = None
resize = None
plt = None
PILImage = None
ImageDraw = None
ImageFont = None


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def log(message):
    try:
        print(message)
    except (OSError, ValueError):
        pass


def package_version(package_name):
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def create_run_directory():
    CONFIG["runs_dir"].mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = CONFIG["runs_dir"] / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = CONFIG["runs_dir"] / f"{run_id}-{suffix:02d}"
        suffix += 1
    run_dir.mkdir()
    (run_dir / "report").mkdir()
    return run_dir.name, run_dir


def json_compatible(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "positive_infinity" if value > 0 else "negative_infinity"
        return value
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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(json_compatible(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def artifact_path(path):
    return path.relative_to(CONFIG["output_root"]).as_posix()


def threshold_tag(threshold):
    text = format(Decimal(str(threshold)), "f")
    if "." not in text:
        text = f"{text}.000"
    else:
        integer, fraction = text.split(".", 1)
        text = f"{integer}.{fraction.rstrip('0').ljust(3, '0')}"
    return text.replace("-", "m").replace(".", "p")


def normalized_torch_dtype_name(value):
    if not isinstance(value, str) or not value.strip():
        raise TypeError("torch_dtype must be a nonempty string.")
    name = value.strip().lower()
    if name.startswith("torch."):
        name = name[6:]
    if name not in {"bfloat16", "float16", "float32"}:
        raise ValueError("torch_dtype must be bfloat16, float16, or float32.")
    return name


def resolve_torch_dtype(value):
    return getattr(torch, normalized_torch_dtype_name(value))


def validate_nonnegative_finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite nonnegative number.")
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number.")


def validate_positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def configured_device():
    try:
        return torch.device(CONFIG["device"])
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Unsupported device configuration: {CONFIG['device']!r}.") from exc


def validate_runtime_device(device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Configured device {device} requires an available CUDA device.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Configured device type {device.type!r} is not supported; use 'cpu' or 'cuda'.")


def finite_positive_threshold(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite positive number, not bool.")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero; got {value!r}.")
    return threshold


def validate_config():
    if SAMPLING_CONFIG["mode"] not in {"fixed", "random"}:
        raise ValueError("mode must be 'fixed' or 'random'.")
    if SAMPLING_CONFIG["mode"] == "fixed":
        if not isinstance(SAMPLING_CONFIG["fixed_prompt"], str) or not SAMPLING_CONFIG[
            "fixed_prompt"
        ].strip():
            raise ValueError("fixed_prompt must be a nonempty string.")
        if not isinstance(SAMPLING_CONFIG["fixed_seed"], int) or isinstance(
            SAMPLING_CONFIG["fixed_seed"], bool
        ):
            raise TypeError("fixed_seed must be an integer.")
    else:
        count = SAMPLING_CONFIG["generation_count"]
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise ValueError("generation_count must be a positive integer.")
        seed_upper_bound = SAMPLING_CONFIG["generation_seed_upper_bound"]
        if (
            not isinstance(seed_upper_bound, int)
            or isinstance(seed_upper_bound, bool)
            or seed_upper_bound <= 0
        ):
            raise ValueError("generation_seed_upper_bound must be a positive integer.")
    if BENCHMARK_CONFIG["threshold_mode"] not in {"single", "sweep"}:
        raise ValueError("threshold_mode must be 'single' or 'sweep'.")
    if BENCHMARK_CONFIG["threshold_mode"] == "single":
        thresholds = [
            finite_positive_threshold(BENCHMARK_CONFIG["single_threshold"], "single_threshold")
        ]
    else:
        configured = BENCHMARK_CONFIG["sweep_thresholds"]
        if not isinstance(configured, (list, tuple)) or not configured:
            raise ValueError("sweep_thresholds must be a nonempty list or tuple.")
        thresholds = sorted(
            {
                finite_positive_threshold(value, f"sweep_thresholds[{index}]")
                for index, value in enumerate(configured)
            }
        )
    threshold_tags = [threshold_tag(threshold) for threshold in thresholds]
    if len(set(threshold_tags)) != len(threshold_tags):
        raise ValueError(
            "Configured thresholds must remain distinct when formatted to three decimal places."
        )
    validate_nonnegative_finite_number(CONFIG["guidance_scale"], "guidance_scale")
    validate_positive_integer(CONFIG["num_inference_steps"], "num_inference_steps")
    validate_positive_integer(CONFIG["width"], "width")
    validate_positive_integer(CONFIG["height"], "height")
    normalized_torch_dtype_name(CONFIG["torch_dtype"])
    if not isinstance(CONFIG["device"], str) or not CONFIG["device"].strip():
        raise TypeError("device must be a nonempty string.")
    if not isinstance(CONFIG["negative_prompt"], str):
        raise TypeError("negative_prompt must be a string.")
    coefficients = BENCHMARK_CONFIG["teacache_coefficients"]
    if not isinstance(coefficients, (list, tuple)) or not coefficients:
        raise ValueError("teacache_coefficients must be nonempty.")
    for coefficient in coefficients:
        if isinstance(coefficient, bool) or not math.isfinite(float(coefficient)):
            raise ValueError("Every TeaCache coefficient must be finite.")
    for key in ("save_individual_images", "save_comparison_montages"):
        if not isinstance(BENCHMARK_CONFIG[key], bool):
            raise TypeError(f"{key} must be bool.")
    panel_width = BENCHMARK_CONFIG["montage_panel_width"]
    if not isinstance(panel_width, int) or isinstance(panel_width, bool) or panel_width <= 0:
        raise ValueError("montage_panel_width must be a positive integer.")
    return thresholds


def load_prompts():
    raw_bytes = SAMPLING_CONFIG["prompt_path"].read_bytes()
    text = raw_bytes.decode("utf-8")
    prompts = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        prompt = line.strip()
        if prompt:
            prompts.append({"prompt": prompt, "source_line_number": line_number})
    if not prompts:
        raise ValueError(f"No nonempty prompts found in {SAMPLING_CONFIG['prompt_path']}.")
    metadata = {
        "path": SAMPLING_CONFIG["prompt_path"].relative_to(PROJECT_ROOT).as_posix(),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "source_line_count": len(text.splitlines()),
        "eligible_prompt_count": len(prompts),
    }
    return prompts, metadata


def resolve_master_seed():
    configured = SAMPLING_CONFIG["master_seed"]
    if configured is None:
        return secrets.randbits(64), "secrets.randbits(64)"
    if not isinstance(configured, int) or isinstance(configured, bool):
        raise TypeError("master_seed must be an integer or None.")
    return configured, "configured"


def build_sampling_plan():
    if SAMPLING_CONFIG["mode"] == "fixed":
        return (
            [
                {
                    "sample_index": 0,
                    "sample_number": 1,
                    "prompt": SAMPLING_CONFIG["fixed_prompt"].strip(),
                    "prompt_source_line_number": None,
                    "seed": SAMPLING_CONFIG["fixed_seed"],
                }
            ],
            None,
            None,
            None,
        )

    prompts, prompt_source = load_prompts()
    master_seed, master_seed_source = resolve_master_seed()
    rng = random.Random(master_seed)
    plan = []
    for index in range(SAMPLING_CONFIG["generation_count"]):
        prompt_entry = prompts[rng.randrange(len(prompts))]
        plan.append(
            {
                "sample_index": index,
                "sample_number": index + 1,
                "prompt": prompt_entry["prompt"],
                "prompt_source_line_number": prompt_entry["source_line_number"],
                "seed": rng.randrange(SAMPLING_CONFIG["generation_seed_upper_bound"]),
            }
        )
    return plan, prompt_source, master_seed, master_seed_source


def build_cases(plan, thresholds):
    cases = []
    for item in plan:
        cases.append(
            {
                **item,
                "status": "pending",
                "started_at": None,
                "completed_at": None,
                "baseline": {
                    "status": "pending",
                    "image_path": None,
                    "elapsed_seconds": None,
                    "generation": None,
                    "failure": None,
                },
                "candidates": [
                    {
                        "threshold": threshold,
                        "status": "pending",
                        "image_path": None,
                        "elapsed_seconds": None,
                        "metrics": None,
                        "teacache": None,
                        "generation": None,
                        "failure": None,
                    }
                    for threshold in thresholds
                ],
                "comparison_montage_path": None,
                "failure": None,
            }
        )
    return cases


def build_initial_report(run_id, report_path):
    return {
        "schema_version": 1,
        "status": "running",
        "run_id": run_id,
        "path_base": "outputs",
        "run": {
            "script": Path(__file__).name,
            "stage": "config_validation",
            "started_at": utc_now(),
            "completed_at": None,
            "current": None,
        },
        "configuration": {
            "generation": json_compatible(CONFIG),
            "sampling": json_compatible(SAMPLING_CONFIG),
            "benchmark": json_compatible(BENCHMARK_CONFIG),
        },
        "sampling": {},
        "generation": {
            "model": {},
            "scheduler": {},
            "num_inference_steps": CONFIG["num_inference_steps"],
            "guidance_scale": CONFIG["guidance_scale"],
            "width": CONFIG["width"],
            "height": CONFIG["height"],
            "torch_dtype": CONFIG["torch_dtype"],
            "negative_prompt": CONFIG["negative_prompt"],
            "num_conditions": None,
        },
        "teacache": {
            "threshold_mode": BENCHMARK_CONFIG["threshold_mode"],
            "thresholds": [],
            "coefficients": list(BENCHMARK_CONFIG["teacache_coefficients"]),
        },
        "metrics": {
            "device": "cpu",
            "image_conversion": "PIL RGB to NCHW float32 in [0, 1]",
            "definitions": {
                "psnr": {"implementation": "torchmetrics.image.PeakSignalNoiseRatio", "data_range": 1.0},
                "ssim": {
                    "implementation": "torchmetrics.image.StructuralSimilarityIndexMeasure",
                    "gaussian_kernel": True,
                    "kernel_size": 11,
                    "sigma": 1.5,
                    "data_range": 1.0,
                },
                "lpips": {
                    "implementation": "torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity",
                    "net_type": "alex",
                    "normalize": True,
                },
            },
            "preflight": {"status": "pending", "started_at": None, "completed_at": None, "scores": None},
            "nonfinite_encoding": {
                "positive_infinity": {
                    "value": None,
                    "special_value": "positive_infinity",
                    "is_finite": False,
                    "is_positive_infinity": True,
                }
            },
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": None,
            "torchmetrics": package_version("torchmetrics"),
            "diffusers": package_version("diffusers"),
            "matplotlib": package_version("matplotlib"),
            "pillow": package_version("Pillow"),
        },
        "progress": {},
        "cases": [],
        "aggregates": {"per_threshold": []},
        "artifacts": {"images": [], "plots": [], "reports": [artifact_path(report_path)]},
        "failure": None,
    }


def update_progress(report):
    baselines = [case["baseline"]["status"] for case in report["cases"]]
    candidates = [candidate["status"] for case in report["cases"] for candidate in case["candidates"]]
    cases = [case["status"] for case in report["cases"]]
    report["progress"] = {
        "planned_cases": len(cases),
        "completed_cases": cases.count("completed"),
        "failed_cases": cases.count("failed"),
        "planned_baselines": len(baselines),
        "completed_baselines": baselines.count("completed"),
        "planned_candidates": len(candidates),
        "completed_candidates": candidates.count("completed"),
        "failed_candidates": candidates.count("failed"),
    }


def checkpoint(report, report_path):
    update_progress(report)
    write_json_atomic(report_path, report)


def score_record(value):
    value = float(value)
    if math.isfinite(value):
        return {
            "value": value,
            "special_value": None,
            "is_finite": True,
            "is_positive_infinity": False,
        }
    if math.isinf(value) and value > 0:
        return {
            "value": None,
            "special_value": "positive_infinity",
            "is_finite": False,
            "is_positive_infinity": True,
        }
    raise RuntimeError(f"Metric returned unsupported non-finite value: {value!r}")


def load_metric_dependencies():
    global torch, np
    import numpy as numpy_module
    import torch as torch_module
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    torch = torch_module
    np = numpy_module
    metrics = {
        "psnr": PeakSignalNoiseRatio(data_range=1.0),
        "ssim": StructuralSimilarityIndexMeasure(
            gaussian_kernel=True,
            kernel_size=11,
            sigma=1.5,
            data_range=1.0,
        ),
        "lpips": LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True),
    }
    for name, metric in metrics.items():
        metric.cpu().eval()
        devices = {parameter.device.type for parameter in metric.parameters()}
        devices.update(buffer.device.type for buffer in metric.buffers())
        if devices and devices != {"cpu"}:
            raise RuntimeError(f"{name} metric is not fully on CPU: {sorted(devices)}")
    return metrics


def metric_value(metric, prediction, target):
    metric.reset()
    try:
        with torch.inference_mode():
            value = float(metric(prediction, target).detach().float().cpu().item())
    finally:
        metric.reset()
    return value


def preflight_metrics(metrics):
    side = 64
    base = torch.linspace(0.05, 0.95, steps=side * side, dtype=torch.float32).reshape(1, 1, side, side)
    target = torch.cat([base, base.flip(-1), base.flip(-2)], dim=1).contiguous()
    prediction = torch.clamp(target * 0.94 + 0.03, 0.0, 1.0).contiguous()
    scores = {}
    for name in ("psnr", "ssim", "lpips"):
        value = metric_value(metrics[name], prediction, target)
        if not math.isfinite(value):
            raise RuntimeError(f"Metric preflight for {name} returned non-finite value {value!r}.")
        scores[name] = score_record(value)
    return scores


def load_plot_dependencies():
    global plt, PILImage, ImageDraw, ImageFont
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    from PIL import Image, ImageDraw as PILImageDraw, ImageFont as PILImageFont

    plt = pyplot
    PILImage = Image
    ImageDraw = PILImageDraw
    ImageFont = PILImageFont


def load_model_dependencies():
    global ModularPipeline, Transformer2DModelOutput, InterpolationMode, resize
    from diffusers import ModularPipeline as Pipeline
    from diffusers.models.modeling_outputs import Transformer2DModelOutput as TransformerOutput
    from torchvision.transforms import InterpolationMode as TorchInterpolationMode
    from torchvision.transforms.functional import resize as torch_resize

    ModularPipeline = Pipeline
    Transformer2DModelOutput = TransformerOutput
    InterpolationMode = TorchInterpolationMode
    resize = torch_resize


def image_to_metric_tensor(image):
    rgb = image.convert("RGB")
    array = np.asarray(rgb, dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).div_(255.0)
    if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
        raise RuntimeError("Metric image conversion did not produce a CPU float32 tensor.")
    if tensor.shape[1] != 3 or float(tensor.min()) < 0.0 or float(tensor.max()) > 1.0:
        raise RuntimeError("Metric image conversion did not produce RGB values in [0, 1].")
    return tensor.contiguous()


def evaluate_metrics(metrics, candidate_image, baseline_tensor):
    candidate_tensor = image_to_metric_tensor(candidate_image)
    if candidate_tensor.shape != baseline_tensor.shape:
        raise RuntimeError(
            f"Candidate tensor shape {tuple(candidate_tensor.shape)} differs from baseline {tuple(baseline_tensor.shape)}."
        )
    results = {}
    for name in ("psnr", "ssim", "lpips"):
        value = metric_value(metrics[name], candidate_tensor, baseline_tensor)
        if name != "psnr" and not math.isfinite(value):
            raise RuntimeError(f"{name} returned non-finite value {value!r}; refusing to omit the metric.")
        if name == "psnr" and math.isinf(value) and value < 0:
            raise RuntimeError("PSNR returned negative infinity.")
        results[name] = score_record(value)
    return results


def format_optional_float(value, digits=6):
    return "n/a" if value is None else f"{value:.{digits}f}"


def mean_or_none(values):
    return None if not values else float(sum(values) / len(values))


def std_or_none(values):
    if not values:
        return None
    mean = sum(values) / len(values)
    return float(math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)))


def min_or_none(values):
    return None if not values else float(min(values))


def max_or_none(values):
    return None if not values else float(max(values))


def build_teacache_step_log(info):
    reason_text = TEACACHE_REASON_TEXT.get(info["decision_reason"], info["decision_reason"])
    return (
        "[TeaCache] "
        f"step {info['step_number']:02d}/{info['num_steps']} "
        f"cond {info['condition_number']}/{info['num_conditions']} "
        f"-> {info['action']:<4} | reason={reason_text} | "
        f"raw={format_optional_float(info['raw_rel_l1'])} | "
        f"scaled={format_optional_float(info['scaled_rel_l1'])} | "
        f"score={format_optional_float(info['decision_accumulated_score'])}/{info['threshold']:.6f} | "
        f"carry={info['carry_over_accumulated_score']:.6f}"
    )


def teacache_step_log_hook(module, _inputs, _output):
    del _inputs, _output
    if getattr(module, "teacache_print_step_logs", False):
        info = getattr(module, "teacache_last_step_info", None)
        if info is not None:
            log(build_teacache_step_log(info))


def reset_teacache_runtime_state(transformer):
    num_conditions = transformer.teacache_num_conditions
    transformer.teacache_call_idx = 0
    transformer.teacache_previous_modulated_input = [None] * num_conditions
    transformer.teacache_previous_residual = [None] * num_conditions
    transformer.teacache_accumulated_rel_l1_distance = [0.0] * num_conditions
    transformer.teacache_full_count = 0
    transformer.teacache_skip_count = 0
    transformer.teacache_last_step_info = None
    transformer.teacache_step_records = []


def register_teacache_step_logger(transformer):
    old_handle = getattr(transformer, "teacache_step_log_handle", None)
    if old_handle is not None:
        old_handle.remove()
    transformer.teacache_step_log_handle = transformer.register_forward_hook(teacache_step_log_hook)


def set_teacache_runtime(transformer, enabled, threshold=None):
    transformer.enable_teacache = bool(enabled)
    if threshold is not None:
        transformer.teacache_rel_l1_thresh = float(threshold)
    transformer.teacache_print_step_logs = bool(enabled and BENCHMARK_CONFIG["print_step_logs"])
    reset_teacache_runtime_state(transformer)


def summarize_teacache_step_records(step_records, num_steps, num_conditions, threshold):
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
    per_condition = []
    for condition_index in range(num_conditions):
        records = [record for record in step_records if record["condition_index"] == condition_index]
        condition_raw = [record["raw_rel_l1"] for record in records if record["raw_rel_l1"] is not None]
        condition_scaled = [record["scaled_rel_l1"] for record in records if record["scaled_rel_l1"] is not None]
        full = sum(record["action"] == "FULL" for record in records)
        skip = sum(record["action"] == "SKIP" for record in records)
        per_condition.append(
            {
                "condition_index": condition_index,
                "condition_number": condition_index + 1,
                "full": int(full),
                "skip": int(skip),
                "total": len(records),
                "skip_ratio": float(skip / len(records)) if records else 0.0,
                "avg_raw_rel_l1": mean_or_none(condition_raw),
                "avg_scaled_rel_l1": mean_or_none(condition_scaled),
                "max_scaled_rel_l1": max_or_none(condition_scaled),
            }
        )
    per_step = []
    for step_number in range(1, num_steps + 1):
        records = [record for record in step_records if record["step_number"] == step_number]
        step_raw = [record["raw_rel_l1"] for record in records if record["raw_rel_l1"] is not None]
        step_scaled = [record["scaled_rel_l1"] for record in records if record["scaled_rel_l1"] is not None]
        step_scores = [
            record["decision_accumulated_score"]
            for record in records
            if record["decision_accumulated_score"] is not None
        ]
        per_step.append(
            {
                "step_number": step_number,
                "full": int(sum(record["action"] == "FULL" for record in records)),
                "skip": int(sum(record["action"] == "SKIP" for record in records)),
                "total": len(records),
                "avg_raw_rel_l1": mean_or_none(step_raw),
                "avg_scaled_rel_l1": mean_or_none(step_scaled),
                "max_scaled_rel_l1": max_or_none(step_scaled),
                "avg_decision_score": mean_or_none(step_scores),
                "max_decision_score": max_or_none(step_scores),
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
        "raw_rel_l1_stats": {"avg": mean_or_none(raw_values), "min": min_or_none(raw_values), "max": max_or_none(raw_values)},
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
        "per_condition": per_condition,
        "per_step": per_step,
    }


def validate_teacache_records(records, num_steps, num_conditions, threshold, enabled=True):
    expected = num_steps * num_conditions
    if len(records) != expected:
        raise RuntimeError(f"Observed {len(records)} TeaCache calls; expected {expected}.")
    if [record["call_index"] for record in records] != list(range(expected)):
        raise RuntimeError("TeaCache call indices are incomplete or out of order.")
    for step_number in range(1, num_steps + 1):
        step_records = [record for record in records if record["step_number"] == step_number]
        conditions = sorted(record["condition_index"] for record in step_records)
        if conditions != list(range(num_conditions)):
            raise RuntimeError(f"TeaCache condition records are incomplete at step {step_number}: {conditions}")
    if any(record["threshold"] != float(threshold) for record in records):
        raise RuntimeError("TeaCache record threshold does not match the configured threshold.")
    if not enabled and any(
        record["action"] != "FULL" or record["decision_reason"] != "teacache_disabled"
        for record in records
    ):
        raise RuntimeError("TeaCache-disabled baseline contains a cache decision or skipped call.")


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
    """CosmosTransformer3DModel forward patched with the Anima TeaCache policy."""
    batch_size, _, num_frames, height, width = hidden_states.shape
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

    image_rotary_emb = self.rope(hidden_states, fps=fps)
    extra_pos_emb = self.learnable_pos_embed(hidden_states) if self.config.extra_pos_embed_type else None
    p_t, p_h, p_w = self.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w
    hidden_states = self.patch_embed(hidden_states)
    hidden_states = hidden_states.flatten(1, 3)

    if timestep.ndim == 1:
        temb, embedded_timestep = self.time_embed(hidden_states, timestep)
    elif timestep.ndim == 5:
        assert timestep.shape == (batch_size, 1, num_frames, 1, 1), (
            f"Expected timestep shape [B, 1, T, 1, 1], got {timestep.shape}"
        )
        timestep = timestep.flatten()
        temb, embedded_timestep = self.time_embed(hidden_states, timestep)
        temb, embedded_timestep = (
            value.view(batch_size, post_patch_num_frames, 1, 1, -1)
            .expand(-1, -1, post_patch_height, post_patch_width, -1)
            .flatten(1, 3)
            for value in (temb, embedded_timestep)
        )
    else:
        raise ValueError(f"Expected timestep shape [B, 1, T, 1, 1] or [T], got {timestep.shape}")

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

    controlnet_block_index_map = {}
    if block_controlnet_hidden_states is not None:
        n_blocks = len(self.transformer_blocks)
        controlnet_block_index_map = {
            block_idx: block_controlnet_hidden_states[index]
            for index, block_idx in enumerate(range(0, n_blocks, self.config.controlnet_block_every_n))
        }

    enable_cache = getattr(self, "enable_teacache", False)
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

    if enable_cache:
        mod_base = hidden_states + extra_pos_emb if extra_pos_emb is not None else hidden_states
        modulated_input, _ = self.transformer_blocks[0].norm1(mod_base, embedded_timestep, temb)
        previous_modulated_input = self.teacache_previous_modulated_input[cache_slot]
        previous_residual = self.teacache_previous_residual[cache_slot]
        if step_idx == 0 or step_idx == self.teacache_num_steps - 1:
            decision_reason = "boundary_step"
            self.teacache_accumulated_rel_l1_distance[cache_slot] = 0.0
        elif previous_modulated_input is None or previous_residual is None:
            decision_reason = "cache_not_ready"
            self.teacache_accumulated_rel_l1_distance[cache_slot] = 0.0
        else:
            raw_rel_l1 = (
                (modulated_input - previous_modulated_input).abs().mean()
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
        self.teacache_previous_modulated_input[cache_slot] = modulated_input.detach()

    if record_teacache_call:
        self.teacache_call_idx = call_idx + 1
        if self.teacache_call_idx == self.teacache_num_steps * num_conditions:
            self.teacache_call_idx = 0

    if enable_cache and not should_calc:
        hidden_states = hidden_states + self.teacache_previous_residual[cache_slot]
        self.teacache_skip_count += 1
        action = "SKIP"
    else:
        original_hidden_states = hidden_states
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
            if enable_cache:
                self.teacache_previous_residual[cache_slot] = (
                    hidden_states - original_hidden_states
                ).detach()
            self.teacache_full_count += 1

    if record_teacache_call:
        threshold = float(self.teacache_rel_l1_thresh) if enable_cache else 0.0
        carry_over = (
            float(self.teacache_accumulated_rel_l1_distance[cache_slot])
            if enable_cache
            else 0.0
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

    hidden_states = self.norm_out(hidden_states, embedded_timestep, temb)
    hidden_states = self.proj_out(hidden_states)
    hidden_states = hidden_states.unflatten(2, (p_h, p_w, p_t, -1))
    hidden_states = hidden_states.unflatten(1, (post_patch_num_frames, post_patch_height, post_patch_width))
    hidden_states = hidden_states.permute(0, 7, 1, 6, 2, 4, 3, 5)
    hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
    if not return_dict:
        return (hidden_states,)
    return Transformer2DModelOutput(sample=hidden_states)


def enable_teacache_patch(transformer, num_conditions, initial_threshold):
    transformer.forward = types.MethodType(teacache_cosmos_forward, transformer)
    transformer.enable_teacache = False
    transformer.teacache_num_steps = int(CONFIG["num_inference_steps"])
    transformer.teacache_num_conditions = int(num_conditions)
    transformer.teacache_coefficients = list(BENCHMARK_CONFIG["teacache_coefficients"])
    transformer.teacache_rescale_func = np.poly1d(BENCHMARK_CONFIG["teacache_coefficients"])
    transformer.teacache_rel_l1_thresh = finite_positive_threshold(initial_threshold, "initial_threshold")
    transformer.teacache_print_step_logs = False
    reset_teacache_runtime_state(transformer)
    register_teacache_step_logger(transformer)


def scheduler_metadata(pipe):
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        components = getattr(pipe, "components", {})
        scheduler = components.get("scheduler") if hasattr(components, "get") else None
    scheduler_config = getattr(scheduler, "config", {}) if scheduler is not None else {}
    return {
        "class_name": type(scheduler).__name__ if scheduler is not None else None,
        "config": json_compatible(dict(scheduler_config)),
    }


def canonical_json(value):
    return json.dumps(json_compatible(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def scheduler_fingerprint(pipe):
    return canonical_json(scheduler_metadata(pipe))


def generation_kwargs(prompt, seed):
    return {
        "prompt": prompt,
        "negative_prompt": CONFIG["negative_prompt"],
        "num_inference_steps": CONFIG["num_inference_steps"],
        "generator": torch.Generator(CONFIG["device"]).manual_seed(seed),
        "width": CONFIG["width"],
        "height": CONFIG["height"],
    }


def synchronize_for_timing(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def generate_image(pipe, prompt, seed, expected_scheduler_fingerprint):
    if scheduler_fingerprint(pipe) != expected_scheduler_fingerprint:
        raise RuntimeError("Scheduler class/config changed during benchmark.")
    device = configured_device()
    synchronize_for_timing(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = pipe(**generation_kwargs(prompt, seed))
    synchronize_for_timing(device)
    elapsed = float(time.perf_counter() - started)
    image = output.images[0].convert("RGB")
    output = None
    return image, elapsed


def atomic_save_image(image, path):
    temporary_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    image.convert("RGB").save(temporary_path, format="PNG")
    os.replace(temporary_path, path)


def save_comparison_montage(baseline_image, candidates, path):
    panel_width = BENCHMARK_CONFIG["montage_panel_width"]
    source_width, source_height = baseline_image.size
    panel_height = max(1, round(source_height * panel_width / source_width))
    header_height = 54
    ordered = [("Baseline\nTeaCache disabled", baseline_image)] + [
        (f"TeaCache\nthreshold={candidate['threshold']:.6g}", candidate["image"])
        for candidate in sorted(candidates, key=lambda item: item["threshold"])
    ]
    montage = PILImage.new("RGB", (panel_width * len(ordered), panel_height + header_height), "#fcfcfb")
    draw = ImageDraw.Draw(montage)
    font = ImageFont.load_default()
    resampling = getattr(PILImage, "Resampling", PILImage).LANCZOS
    for index, (header, image) in enumerate(ordered):
        x = index * panel_width
        resized = image.convert("RGB").resize((panel_width, panel_height), resampling)
        montage.paste(resized, (x, header_height))
        draw.multiline_text((x + 10, 8), header, fill="#0b0b0b", font=font, spacing=3)
    atomic_save_image(montage, path)


def aggregate_metric(records, metric_name):
    score_records = [record["metrics"][metric_name] for record in records]
    finite_values = [record["value"] for record in score_records if record["is_finite"]]
    positive_infinity_count = sum(record["special_value"] == "positive_infinity" for record in score_records)
    if metric_name != "psnr" and positive_infinity_count:
        raise RuntimeError(f"Unexpected infinite {metric_name} during aggregation.")
    if positive_infinity_count:
        aggregate_mean = score_record(math.inf)
    elif finite_values:
        aggregate_mean = score_record(sum(finite_values) / len(finite_values))
    else:
        aggregate_mean = None
    return {
        "total_count": len(score_records),
        "finite_count": len(finite_values),
        "non_finite_count": len(score_records) - len(finite_values),
        "positive_infinity_count": int(positive_infinity_count),
        "mean": aggregate_mean,
        "mean_finite": mean_or_none(finite_values),
        "std_finite": std_or_none(finite_values),
        "min_finite": min_or_none(finite_values),
        "max_finite": max_or_none(finite_values),
    }


def update_aggregates(report):
    rows = []
    for threshold in report["teacache"]["thresholds"]:
        completed = [
            candidate
            for case in report["cases"]
            for candidate in case["candidates"]
            if candidate["status"] == "completed" and candidate["threshold"] == threshold
        ]
        baseline_elapsed = [
            case["baseline"]["elapsed_seconds"]
            for case in report["cases"]
            if case["baseline"]["status"] == "completed"
        ]
        candidate_elapsed = [candidate["elapsed_seconds"] for candidate in completed]
        skip_ratios = [candidate["teacache"]["summary"]["skip_ratio"] for candidate in completed]
        row = {
            "threshold": threshold,
            "completed_count": len(completed),
            "metrics": {
                metric_name: aggregate_metric(completed, metric_name) if completed else None
                for metric_name in ("psnr", "ssim", "lpips")
            },
            "skip_ratio": {
                "mean": mean_or_none(skip_ratios),
                "std": std_or_none(skip_ratios),
                "min": min_or_none(skip_ratios),
                "max": max_or_none(skip_ratios),
            },
            "elapsed_seconds": {
                "candidate_mean": mean_or_none(candidate_elapsed),
                "candidate_std": std_or_none(candidate_elapsed),
                "baseline_mean": mean_or_none(baseline_elapsed),
                "baseline_std": std_or_none(baseline_elapsed),
                "baseline_count": len(baseline_elapsed),
                "candidate_count": len(candidate_elapsed),
                "speedup_ratio": (
                    float(mean_or_none(baseline_elapsed) / mean_or_none(candidate_elapsed))
                    if baseline_elapsed and candidate_elapsed and mean_or_none(candidate_elapsed) > 0
                    else None
                ),
            },
        }
        rows.append(row)
    report["aggregates"]["per_threshold"] = rows


def configure_plot_axis(axis):
    axis.set_facecolor("#fcfcfb")
    axis.grid(True, axis="y", color="#e1e0d9", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#c3c2b7")
    axis.spines["bottom"].set_color("#c3c2b7")
    axis.tick_params(colors="#52514e")


def atomic_save_figure(figure, path):
    temporary_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    figure.savefig(temporary_path, dpi=180, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(figure)
    os.replace(temporary_path, path)


def save_quality_metric_plot(aggregates, metric_name, title, unit, path):
    thresholds = [row["threshold"] for row in aggregates]
    metric_rows = [row["metrics"][metric_name] for row in aggregates]
    values = [row["mean_finite"] if row is not None else math.nan for row in metric_rows]
    figure, axis = plt.subplots(figsize=(9, 5.5))
    figure.patch.set_facecolor("#fcfcfb")
    axis.plot(
        thresholds,
        values,
        color="#2a78d6",
        linewidth=2.0,
        marker="o",
        markersize=7,
        markeredgecolor="#fcfcfb",
        markeredgewidth=1.5,
    )
    axis.set_title(
        f"{title} relative to per-case baseline — finite mean",
        loc="left",
        color="#0b0b0b",
        fontsize=13,
    )
    axis.set_xlabel("TeaCache threshold", color="#52514e")
    axis.set_ylabel(unit, color="#52514e")
    configure_plot_axis(axis)
    for threshold, row in zip(thresholds, metric_rows):
        if row is not None and row["positive_infinity_count"]:
            axis.annotate(
                f"∞ ×{row['positive_infinity_count']}",
                xy=(threshold, 0.92),
                xycoords=axis.get_xaxis_transform(),
                ha="center",
                va="top",
                color="#0b0b0b",
                fontsize=9,
            )
    figure.tight_layout()
    atomic_save_figure(figure, path)


def save_skip_ratio_plot(aggregates, path):
    thresholds = [row["threshold"] for row in aggregates]
    values = [row["skip_ratio"]["mean"] for row in aggregates]
    figure, axis = plt.subplots(figsize=(9, 5.5))
    figure.patch.set_facecolor("#fcfcfb")
    axis.plot(
        thresholds,
        values,
        color="#2a78d6",
        linewidth=2.0,
        marker="o",
        markersize=7,
        markeredgecolor="#fcfcfb",
        markeredgewidth=1.5,
    )
    axis.set_title("Mean TeaCache skip ratio by threshold", loc="left", color="#0b0b0b", fontsize=14)
    axis.set_xlabel("TeaCache threshold", color="#52514e")
    axis.set_ylabel("Skip ratio", color="#52514e")
    axis.set_ylim(bottom=0.0, top=max(1.0, max(values) * 1.08 if values else 1.0))
    configure_plot_axis(axis)
    if values:
        axis.annotate(f"{values[-1]:.1%}", (thresholds[-1], values[-1]), xytext=(7, 7), textcoords="offset points")
    figure.tight_layout()
    atomic_save_figure(figure, path)


def save_elapsed_time_plot(aggregates, path):
    thresholds = [row["threshold"] for row in aggregates]
    candidate = [row["elapsed_seconds"]["candidate_mean"] for row in aggregates]
    baseline = [row["elapsed_seconds"]["baseline_mean"] for row in aggregates]
    figure, axis = plt.subplots(figsize=(9, 5.5))
    figure.patch.set_facecolor("#fcfcfb")
    axis.plot(
        thresholds,
        candidate,
        color="#2a78d6",
        linewidth=2.0,
        marker="o",
        markersize=7,
        markeredgecolor="#fcfcfb",
        markeredgewidth=1.5,
        label="TeaCache candidate",
    )
    axis.plot(
        thresholds,
        baseline,
        color="#1baf7a",
        linewidth=2.0,
        marker="s",
        markersize=7,
        markeredgecolor="#fcfcfb",
        markeredgewidth=1.5,
        label="TeaCache-disabled baseline",
    )
    axis.set_title("Mean generation time by threshold", loc="left", color="#0b0b0b", fontsize=14)
    axis.set_xlabel("TeaCache threshold", color="#52514e")
    axis.set_ylabel("Elapsed time (seconds)", color="#52514e")
    axis.set_ylim(bottom=0.0)
    configure_plot_axis(axis)
    axis.legend(frameon=False, labelcolor="#0b0b0b")
    figure.tight_layout()
    atomic_save_figure(figure, path)


def mark_current_failed(report, exc):
    current = report["run"].get("current")
    if not current:
        return
    sample_number = current.get("sample_number")
    case = next((item for item in report["cases"] if item["sample_number"] == sample_number), None)
    if case is None:
        return
    failure = {"exception_type": type(exc).__name__, "message": str(exc)}
    if current.get("kind") == "baseline":
        case["baseline"]["status"] = "failed"
        case["baseline"]["failure"] = failure
    elif current.get("kind") == "candidate":
        threshold = current.get("threshold")
        candidate = next((item for item in case["candidates"] if item["threshold"] == threshold), None)
        if candidate is not None:
            candidate["status"] = "failed"
            candidate["failure"] = failure
    case["status"] = "failed"
    case["failure"] = failure


def run_cases(pipe, metrics, report, report_path, run_dir, expected_scheduler_fingerprint):
    transformer = pipe.transformer
    num_conditions = report["generation"]["num_conditions"]
    scheduler_snapshot = report["generation"]["scheduler"]
    expected_generation_identity = {
        "negative_prompt": CONFIG["negative_prompt"],
        "num_inference_steps": CONFIG["num_inference_steps"],
        "guidance_scale": CONFIG["guidance_scale"],
        "width": CONFIG["width"],
        "height": CONFIG["height"],
        "torch_dtype": CONFIG["torch_dtype"],
        "scheduler": scheduler_snapshot,
    }
    for case in report["cases"]:
        sample_number = case["sample_number"]
        case["status"] = "running"
        case["started_at"] = utc_now()

        baseline_entry = case["baseline"]
        baseline_entry["status"] = "running"
        report["run"]["current"] = {"sample_number": sample_number, "kind": "baseline", "threshold": None}
        report["run"]["stage"] = "baseline_generation"
        checkpoint(report, report_path)
        set_teacache_runtime(transformer, enabled=False)
        baseline_image, baseline_elapsed = generate_image(
            pipe, case["prompt"], case["seed"], expected_scheduler_fingerprint
        )
        baseline_records = [dict(record) for record in transformer.teacache_step_records]
        validate_teacache_records(
            baseline_records,
            CONFIG["num_inference_steps"],
            num_conditions,
            0.0,
            enabled=False,
        )
        baseline_summary = summarize_teacache_step_records(
            baseline_records,
            CONFIG["num_inference_steps"],
            num_conditions,
            0.0,
        )
        baseline_path = run_dir / f"case_{case['sample_index']:03d}_baseline.png"
        if BENCHMARK_CONFIG["save_individual_images"]:
            atomic_save_image(baseline_image, baseline_path)
            baseline_image_path = artifact_path(baseline_path)
            report["artifacts"]["images"].append(baseline_image_path)
        else:
            baseline_image_path = None
        baseline_tensor = image_to_metric_tensor(baseline_image)
        baseline_entry.update(
            {
                "status": "completed",
                "image_path": baseline_image_path,
                "elapsed_seconds": baseline_elapsed,
                "completed_at": utc_now(),
                "generation": {
                    "prompt": case["prompt"],
                    "negative_prompt": CONFIG["negative_prompt"],
                    "seed": case["seed"],
                    "num_inference_steps": CONFIG["num_inference_steps"],
                    "guidance_scale": CONFIG["guidance_scale"],
                    "width": CONFIG["width"],
                    "height": CONFIG["height"],
                    "torch_dtype": CONFIG["torch_dtype"],
                    "scheduler": scheduler_snapshot,
                    "teacache_enabled": False,
                },
                "teacache": {
                    "enabled": False,
                    "summary": baseline_summary,
                    "step_records": baseline_records,
                },
                "failure": None,
            }
        )
        report["run"]["current"] = None
        checkpoint(report, report_path)

        montage_candidates = []
        for candidate in case["candidates"]:
            threshold = candidate["threshold"]
            candidate["status"] = "running"
            report["run"]["current"] = {
                "sample_number": sample_number,
                "kind": "candidate",
                "threshold": threshold,
            }
            report["run"]["stage"] = "candidate_generation"
            checkpoint(report, report_path)
            candidate_generation_identity = {
                "negative_prompt": CONFIG["negative_prompt"],
                "num_inference_steps": CONFIG["num_inference_steps"],
                "guidance_scale": CONFIG["guidance_scale"],
                "width": CONFIG["width"],
                "height": CONFIG["height"],
                "torch_dtype": CONFIG["torch_dtype"],
                "scheduler": scheduler_metadata(pipe),
            }
            if canonical_json(candidate_generation_identity) != canonical_json(expected_generation_identity):
                raise RuntimeError("Candidate generation settings differ from the baseline settings.")
            set_teacache_runtime(transformer, enabled=True, threshold=threshold)
            candidate_image, candidate_elapsed = generate_image(
                pipe, case["prompt"], case["seed"], expected_scheduler_fingerprint
            )
            records = [dict(record) for record in transformer.teacache_step_records]
            validate_teacache_records(
                records,
                CONFIG["num_inference_steps"],
                num_conditions,
                threshold,
            )
            summary = summarize_teacache_step_records(
                records,
                CONFIG["num_inference_steps"],
                num_conditions,
                threshold,
            )
            metric_results = evaluate_metrics(metrics, candidate_image, baseline_tensor)
            candidate_path = run_dir / (
                f"case_{case['sample_index']:03d}_threshold_{threshold_tag(threshold)}.png"
            )
            if BENCHMARK_CONFIG["save_individual_images"]:
                atomic_save_image(candidate_image, candidate_path)
                candidate_image_path = artifact_path(candidate_path)
                report["artifacts"]["images"].append(candidate_image_path)
            else:
                candidate_image_path = None
            candidate.update(
                {
                    "status": "completed",
                    "image_path": candidate_image_path,
                    "elapsed_seconds": candidate_elapsed,
                    "completed_at": utc_now(),
                    "metrics": metric_results,
                    "generation": {
                        "prompt": case["prompt"],
                        "negative_prompt": candidate_generation_identity["negative_prompt"],
                        "seed": case["seed"],
                        "num_inference_steps": candidate_generation_identity["num_inference_steps"],
                        "guidance_scale": candidate_generation_identity["guidance_scale"],
                        "width": candidate_generation_identity["width"],
                        "height": candidate_generation_identity["height"],
                        "torch_dtype": candidate_generation_identity["torch_dtype"],
                        "scheduler": candidate_generation_identity["scheduler"],
                    },
                    "teacache": {
                        "enabled": True,
                        "threshold": threshold,
                        "summary": summary,
                        "step_records": records,
                    },
                    "failure": None,
                }
            )
            montage_candidates.append({"threshold": threshold, "image": candidate_image})
            update_aggregates(report)
            checkpoint(report, report_path)
            report["run"]["current"] = None
            log(
                f"[{sample_number:03d}/{len(report['cases']):03d}] threshold={threshold:.6g} "
                f"skip={summary['skip_ratio']:.1%} elapsed={candidate_elapsed:.2f}s"
            )

        report["run"]["current"] = {
            "sample_number": sample_number,
            "kind": "case_finalization",
            "threshold": None,
        }
        if BENCHMARK_CONFIG["save_comparison_montages"]:
            montage_path = run_dir / f"case_{case['sample_index']:03d}_comparison.png"
            save_comparison_montage(baseline_image, montage_candidates, montage_path)
            case["comparison_montage_path"] = artifact_path(montage_path)
            report["artifacts"]["images"].append(artifact_path(montage_path))
        set_teacache_runtime(transformer, enabled=False)
        case["status"] = "completed"
        case["completed_at"] = utc_now()
        checkpoint(report, report_path)
        report["run"]["current"] = None
        baseline_tensor = None
        baseline_image = None
        montage_candidates = []


def main():
    run_id, run_dir = create_run_directory()
    report_path = run_dir / "report" / "report.json"
    report = build_initial_report(run_id, report_path)
    checkpoint(report, report_path)

    try:
        thresholds = validate_config()
        plan, prompt_source, master_seed, master_seed_source = build_sampling_plan()
        report["teacache"]["thresholds"] = thresholds
        report["cases"] = build_cases(plan, thresholds)
        report["sampling"] = {
            "mode": SAMPLING_CONFIG["mode"],
            "generation_count": len(plan),
            "configured_random_generation_count": SAMPLING_CONFIG["generation_count"],
            "prompt_sampling": (
                "with_replacement" if SAMPLING_CONFIG["mode"] == "random" else "configured prompt"
            ),
            "prompt_source": prompt_source,
            "configured_master_seed": SAMPLING_CONFIG["master_seed"],
            "effective_master_seed": master_seed,
            "master_seed_source": master_seed_source,
            "seed_policy": "master RNG" if SAMPLING_CONFIG["mode"] == "random" else "configured seed",
            "generation_seed_min_inclusive": 0 if SAMPLING_CONFIG["mode"] == "random" else None,
            "generation_seed_max_exclusive": (
                SAMPLING_CONFIG["generation_seed_upper_bound"]
                if SAMPLING_CONFIG["mode"] == "random"
                else None
            ),
        }
        report["run"]["stage"] = "metric_preflight"
        report["metrics"]["preflight"]["status"] = "running"
        report["metrics"]["preflight"]["started_at"] = utc_now()
        checkpoint(report, report_path)

        # LPIPS may download AlexNet weights here. This completes before any Anima model loading.
        metrics = load_metric_dependencies()
        report["software"]["torch"] = str(torch.__version__)
        preflight_scores = preflight_metrics(metrics)
        report["metrics"]["preflight"].update(
            {
                "status": "completed",
                "completed_at": utc_now(),
                "scores": preflight_scores,
            }
        )
        checkpoint(report, report_path)

        load_plot_dependencies()
        load_model_dependencies()
        device = configured_device()
        validate_runtime_device(device)
        model_dtype = resolve_torch_dtype(CONFIG["torch_dtype"])

        report["run"]["stage"] = "model_loading"
        checkpoint(report, report_path)
        log("Loading Anima ModularPipeline after metric preflight...")
        pipe = ModularPipeline.from_pretrained(str(CONFIG["model_path"]))
        pipe.load_components(
            pretrained_model_name_or_path=str(CONFIG["model_path"]),
            torch_dtype=model_dtype,
            local_files_only=True,
        )
        pipe.guider.guidance_scale = CONFIG["guidance_scale"]
        if not math.isclose(
            float(pipe.guider.guidance_scale),
            float(CONFIG["guidance_scale"]),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise RuntimeError(
                f"Actual CFG is {pipe.guider.guidance_scale}; "
                f"expected {CONFIG['guidance_scale']}."
            )
        num_conditions = max(1, int(getattr(pipe.guider, "num_conditions", 1)))
        enable_teacache_patch(pipe.transformer, num_conditions, thresholds[0])
        pipe = pipe.to(device)

        scheduler = scheduler_metadata(pipe)
        expected_scheduler_fingerprint = scheduler_fingerprint(pipe)
        transformer_parameter = next(pipe.transformer.parameters())
        report["generation"]["model"] = {
            "path": (
                CONFIG["model_path"].relative_to(PROJECT_ROOT).as_posix()
                if CONFIG["model_path"].is_relative_to(PROJECT_ROOT)
                else CONFIG["model_path"].as_posix()
            ),
            "pipeline_class": type(pipe).__name__,
            "transformer_class": type(pipe.transformer).__name__,
            "configured_device": CONFIG["device"],
            "actual_device": str(transformer_parameter.device),
            "configured_torch_dtype": CONFIG["torch_dtype"],
            "actual_torch_dtype": str(transformer_parameter.dtype),
        }
        report["generation"]["scheduler"] = scheduler
        report["generation"]["num_conditions"] = num_conditions
        report["run"]["stage"] = "model_ready"
        checkpoint(report, report_path)

        run_cases(pipe, metrics, report, report_path, run_dir, expected_scheduler_fingerprint)
        if report["progress"]["completed_cases"] != len(plan):
            raise RuntimeError("Not all benchmark cases completed; aggregate plots will not be created.")

        report["run"]["stage"] = "plotting"
        update_aggregates(report)
        checkpoint(report, report_path)
        aggregate_rows = report["aggregates"]["per_threshold"]
        metric_plots = [
            ("psnr", "PSNR", "dB", run_dir / "aggregate_psnr.png"),
            ("ssim", "SSIM", "score", run_dir / "aggregate_ssim.png"),
            ("lpips", "LPIPS (AlexNet)", "distance", run_dir / "aggregate_lpips.png"),
        ]
        skip_plot = run_dir / "aggregate_skip_ratio.png"
        elapsed_plot = run_dir / "aggregate_elapsed_time.png"
        for metric_name, title, unit, plot_path in metric_plots:
            save_quality_metric_plot(aggregate_rows, metric_name, title, unit, plot_path)
        save_skip_ratio_plot(aggregate_rows, skip_plot)
        save_elapsed_time_plot(aggregate_rows, elapsed_plot)
        report["artifacts"]["plots"] = [
            *(artifact_path(plot_path) for _, _, _, plot_path in metric_plots),
            artifact_path(skip_plot),
            artifact_path(elapsed_plot),
        ]
        report["status"] = "completed"
        report["run"]["stage"] = "completed"
        report["run"]["completed_at"] = utc_now()
        report["run"]["current"] = None
        report["failure"] = None
        checkpoint(report, report_path)
        log(f"Benchmark complete: {run_dir}")
        log(f"Report: {report_path}")
    except BaseException as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        mark_current_failed(report, exc)
        report["status"] = "interrupted" if interrupted else "failed"
        report["run"]["completed_at"] = utc_now()
        if report["metrics"]["preflight"]["status"] == "running":
            report["metrics"]["preflight"]["status"] = "failed"
            report["metrics"]["preflight"]["completed_at"] = utc_now()
        report["failure"] = {
            "stage": report["run"]["stage"],
            "current": report["run"].get("current"),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        update_aggregates(report)
        try:
            checkpoint(report, report_path)
        except OSError:
            pass
        raise


if __name__ == "__main__":
    main()
