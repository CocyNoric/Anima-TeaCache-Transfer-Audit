import hashlib
import json
import math
import os
import random
import secrets
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib
import torch
from diffusers import ModularPipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG = {
    "mode": "fixed",
    "model_path": PROJECT_ROOT / "Anima-Base-v1.0-Diffusers",
    "output_root": PROJECT_ROOT / "outputs",
    "runs_dir": PROJECT_ROOT / "outputs" / "capture_timestep_l1_signals",
    "device": "cuda",
    "torch_dtype": torch.bfloat16,
    "num_inference_steps": 30,
    "guidance_scale": 4.0,
    "width": 864,
    "height": 1536,
    "negative_prompt": "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration",
}

FIXED_CONFIG = {
    "prompt": (
        r"masterpiece, best quality, score_7, safe,very aesthetic, masterpiece, best quality, ultra-detailed,pale_skin,fair_skin, high contrast,huge filesize,hatsune miku,hiramado miku,kowareta sekai to utaenai miku,project sekai,vocaloid,1girl,absurdly long hair,baby's-breath,backlighting,bare shoulders,basil leaf,blue eyes,blue hair,blue theme,blurry,blurry background,bokeh,bouquet,closed mouth,daisy \(flower\),depth of field,detached sleeves,dot nose,double horizontal stripe,elbow gloves,eyelashes,falling petals,floating,floating hair,floating object,floating window,flower,gloves,gold trim,hair between eyes,hair ornament,hair ribbon,half-closed eyes,happy,head tilt,high collar,holding,holding bouquet,leaf,light particles,lily \(flower\),limited palette,long hair,neck ribbon,official alternate costume,official alternate hairstyle,olive,pale color,pastel colors,petals,ribbon,sidelocks,smile,solo,straight-on,straight hair,striped ribbon,twintails,upper body,very long hair,white flower,white gloves,white petals,white ribbon,white theme,wide sleeves,window,x hair ornament,yellow ribbon,yellow theme,dark,, (masterpiece, best quality, amazing quality, very aesthetic, extremely detailed, very detailed, absurdres, newest, highres, score_9, score_8,score_7,year2025),(anime screenshot:2),official art,Blurry up close,dynamic pose,dynamic angle, masterpiece, best, newest, absurdres, highres, highly detailed, quality, @Nyte Tyde, Motion Trail, Ghosting Effect, No lineart"
    ),
    "seed": 42,
    "save_image": True,
}

RANDOM_CONFIG = {
    "prompt_path": PROJECT_ROOT / "prompts.txt",
    "generation_count": 50,
    "master_seed": None,
    "generation_seed_upper_bound": 2**63,
    "save_images": False,
}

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


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def log(message):
    try:
        print(message)
    except (OSError, ValueError):
        pass


def create_run_directory():
    CONFIG["runs_dir"].mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = CONFIG["runs_dir"] / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = CONFIG["runs_dir"] / f"{run_id}-{suffix:02d}"
        suffix += 1
    run_dir.mkdir()
    return run_dir.name, run_dir


def json_compatible(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if hasattr(value, "to_dict"):
        return json_compatible(value.to_dict())
    return str(value)


def write_json_atomic(path, payload):
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(json_compatible(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def artifact_path(path):
    return path.relative_to(CONFIG["output_root"]).as_posix()


def package_version(package_name):
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def load_prompts():
    raw_bytes = RANDOM_CONFIG["prompt_path"].read_bytes()
    text = raw_bytes.decode("utf-8")
    prompts = []
    for source_line_number, line in enumerate(text.splitlines(), start=1):
        prompt = line.strip()
        if prompt:
            prompts.append(
                {
                    "prompt_index": len(prompts),
                    "source_line_number": source_line_number,
                    "prompt": prompt,
                }
            )
    if not prompts:
        raise ValueError(f"没有在 {RANDOM_CONFIG['prompt_path']} 中找到非空提示词。")
    prompt_path = RANDOM_CONFIG["prompt_path"]
    prompt_source = {
        "path": (
            prompt_path.relative_to(PROJECT_ROOT).as_posix()
            if prompt_path.is_relative_to(PROJECT_ROOT)
            else prompt_path.as_posix()
        ),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "source_line_count": len(text.splitlines()),
        "eligible_prompt_count": len(prompts),
    }
    return prompts, prompt_source


def resolve_master_seed():
    configured_seed = RANDOM_CONFIG["master_seed"]
    if configured_seed is None:
        return secrets.randbits(64), "secrets.randbits(64)"
    if not isinstance(configured_seed, int) or isinstance(configured_seed, bool):
        raise TypeError("master_seed 必须是整数或 None。")
    return configured_seed, "configured"


def build_random_generation_plan(prompts, master_seed):
    rng = random.Random(master_seed)
    plan = []
    for generation_index in range(RANDOM_CONFIG["generation_count"]):
        prompt_entry = prompts[rng.randrange(len(prompts))]
        plan.append(
            {
                "generation_index": generation_index,
                "generation_number": generation_index + 1,
                "status": "pending",
                "prompt_index": prompt_entry["prompt_index"],
                "prompt_source_line_number": prompt_entry["source_line_number"],
                "prompt": prompt_entry["prompt"],
                "seed": rng.randrange(RANDOM_CONFIG["generation_seed_upper_bound"]),
                "started_at": None,
                "completed_at": None,
                "elapsed_seconds": None,
                "expected_transformer_calls": None,
                "observed_transformer_calls": None,
                "records": [],
                "per_step": [],
                "image_path": None,
                "failure": None,
            }
        )
    return plan


def build_fixed_generation_plan():
    return [
        {
            "generation_index": 0,
            "generation_number": 1,
            "status": "pending",
            "prompt_index": None,
            "prompt_source_line_number": None,
            "prompt": FIXED_CONFIG["prompt"],
            "seed": FIXED_CONFIG["seed"],
            "started_at": None,
            "completed_at": None,
            "elapsed_seconds": None,
            "expected_transformer_calls": None,
            "observed_transformer_calls": None,
            "records": [],
            "per_step": [],
            "image_path": None,
            "failure": None,
        }
    ]


def update_progress(report):
    statuses = [item["status"] for item in report["generations"]]
    report["progress"] = {
        "planned": len(statuses),
        "pending": statuses.count("pending"),
        "running": statuses.count("running"),
        "completed": statuses.count("completed"),
        "failed": statuses.count("failed"),
        "interrupted": statuses.count("interrupted"),
    }
    report["generation"]["completed_generation_count"] = statuses.count("completed")


def build_initial_report(
    run_id,
    report_path,
    mode,
    prompt_source,
    master_seed,
    master_seed_source,
    generations,
):
    random_mode = mode == "random"
    report = {
        "schema_version": 1,
        "status": "running",
        "run_id": run_id,
        "path_base": "outputs",
        "run": {
            "script": Path(__file__).name,
            "stage": "planned",
            "started_at": utc_now(),
            "completed_at": None,
            "current_generation_number": None,
        },
        "capture": {
            "mode": mode,
            "signal_keys": SIGNAL_KEYS,
            "aggregation_method": "Mean across generation-level per-step condition means; null values excluded.",
        },
        "generation": {
            "model": {
                "path": (
                    CONFIG["model_path"].relative_to(PROJECT_ROOT).as_posix()
                    if CONFIG["model_path"].is_relative_to(PROJECT_ROOT)
                    else CONFIG["model_path"].as_posix()
                ),
                "pipeline_class": None,
                "transformer_class": None,
                "configured_device": CONFIG["device"],
                "actual_device": None,
                "configured_torch_dtype": str(CONFIG["torch_dtype"]),
                "actual_torch_dtype": None,
            },
            "scheduler": {
                "class_name": None,
                "config": {},
            },
            "requested_generation_count": len(generations),
            "completed_generation_count": 0,
            "num_inference_steps": CONFIG["num_inference_steps"],
            "guidance_scale": CONFIG["guidance_scale"],
            "width": CONFIG["width"],
            "height": CONFIG["height"],
            "negative_prompt": CONFIG["negative_prompt"],
            "num_conditions": None,
            "save_images": bool(RANDOM_CONFIG["save_images"] if random_mode else FIXED_CONFIG["save_image"]),
        },
        "rng": (
            {
                "configured_master_seed": RANDOM_CONFIG["master_seed"],
                "effective_master_seed": master_seed,
                "master_seed_source": master_seed_source,
                "sampler": "Python random.Random (MT19937)",
                "prompt_sampling": "with_replacement",
                "generation_seed_min_inclusive": 0,
                "generation_seed_max_exclusive": RANDOM_CONFIG["generation_seed_upper_bound"],
            }
            if random_mode
            else None
        ),
        "prompt_source": prompt_source,
        "software": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "diffusers": package_version("diffusers"),
            "matplotlib": package_version("matplotlib"),
        },
        "progress": {},
        "generations": generations,
        "global_aggregation": {
            "method": "Mean across generation-level per-step condition means; null values excluded.",
            "completed_generation_count": 0,
            "per_step": [],
            "plot_payload": {},
        },
        "artifacts": {
            "images": [],
            "plots": [],
            "reports": [artifact_path(report_path)],
        },
        "failure": None,
    }
    update_progress(report)
    return report


def update_pipeline_metadata(report, pipe, num_conditions):
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        components = getattr(pipe, "components", {})
        scheduler = components.get("scheduler") if hasattr(components, "get") else None
    scheduler_config = getattr(scheduler, "config", {}) if scheduler is not None else {}
    report["generation"]["model"]["pipeline_class"] = type(pipe).__name__
    report["generation"]["model"]["transformer_class"] = type(pipe.transformer).__name__
    transformer_parameter = next(pipe.transformer.parameters())
    report["generation"]["model"]["actual_device"] = str(transformer_parameter.device)
    report["generation"]["model"]["actual_torch_dtype"] = str(transformer_parameter.dtype)
    report["generation"]["scheduler"] = {
        "class_name": type(scheduler).__name__ if scheduler is not None else None,
        "config": json_compatible(dict(scheduler_config)),
    }
    report["generation"]["num_conditions"] = int(num_conditions)
    expected_calls = CONFIG["num_inference_steps"] * num_conditions
    for generation in report["generations"]:
        generation["expected_transformer_calls"] = int(expected_calls)


def tensor_snapshot(value):
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if value is None:
        return None
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach().float().cpu()


def relative_l1(current, previous):
    if current is None or previous is None:
        return None
    return float(((current - previous).abs().mean() / (previous.abs().mean() + 1e-8)).item())


def mean_or_none(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


class TimestepL1SignalCollector:
    def __init__(self, num_steps, num_conditions):
        self.num_steps = int(num_steps)
        self.num_conditions = max(1, int(num_conditions))
        self.handles = []
        self.call_index = 0
        self.records = []
        self.current_record = None
        self.current_block_stack_input = None
        self.previous = {}
        self.reset_generation()

    def reset_generation(self):
        self.release_snapshots()
        self.call_index = 0
        self.records = []
        self.current_record = None
        self.previous = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}

    def release_snapshots(self):
        self.current_record = None
        self.current_block_stack_input = None
        self.previous = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}

    def install(self, transformer):
        self.handles = [
            transformer.register_forward_pre_hook(self.transformer_pre_hook, with_kwargs=True),
            transformer.register_forward_hook(self.transformer_forward_hook, with_kwargs=True),
            transformer.patch_embed.register_forward_hook(self.patch_embed_forward_hook),
            transformer.transformer_blocks[0].register_forward_pre_hook(self.first_block_pre_hook, with_kwargs=True),
            transformer.transformer_blocks[-1].register_forward_hook(self.last_block_forward_hook, with_kwargs=True),
            transformer.transformer_blocks[0].norm1.register_forward_pre_hook(
                self.block0_norm1_pre_hook,
                with_kwargs=True,
            ),
            transformer.transformer_blocks[0].norm1.register_forward_hook(
                self.block0_norm1_forward_hook,
                with_kwargs=True,
            ),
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


def validate_generation_records(collector):
    records = collector.records
    expected_calls = collector.num_steps * collector.num_conditions
    if len(records) != expected_calls:
        raise RuntimeError(f"采集到 {len(records)} 次 transformer 调用，预期为 {expected_calls} 次。")
    if collector.call_index != expected_calls or collector.current_record is not None:
        raise RuntimeError("信号采集器在生成结束后仍有未完成记录。")
    if [record["call_index"] for record in records] != list(range(expected_calls)):
        raise RuntimeError("transformer 调用索引不连续。")
    for record in records:
        if record["num_steps"] != collector.num_steps or record["num_conditions"] != collector.num_conditions:
            raise RuntimeError("记录中的 step/condition 配置与采集器不一致。")
        for key in SIGNAL_KEYS:
            rel_l1_field = f"{key}_rel_l1"
            shape_field = f"{key}_shape"
            if rel_l1_field not in record or shape_field not in record:
                raise RuntimeError(f"记录缺少信号字段: {key}")
            if record[shape_field] is None:
                raise RuntimeError(
                    f"第 {record['step_number']} 步 condition {record['condition_number']} "
                    f"未捕获信号: {key}"
                )
            if record["step_number"] > 1 and record[rel_l1_field] is None:
                raise RuntimeError(
                    f"第 {record['step_number']} 步 condition {record['condition_number']} "
                    f"缺少 relative L1: {key}"
                )
    for step_number in range(1, collector.num_steps + 1):
        step_records = [record for record in records if record["step_number"] == step_number]
        condition_indices = sorted(record["condition_index"] for record in step_records)
        if condition_indices != list(range(collector.num_conditions)):
            raise RuntimeError(f"第 {step_number} 步的 condition 记录不完整: {condition_indices}")


def summarize_records(records, num_steps):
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


def summarize_generations(generations, num_steps):
    completed = [generation for generation in generations if generation["status"] == "completed"]
    per_step = []
    for step_number in range(1, num_steps + 1):
        item = {
            "step_number": int(step_number),
            "step_fraction": float(step_number / num_steps),
        }
        for key in SIGNAL_KEYS:
            field = f"{key}_rel_l1"
            values = [generation["per_step"][step_number - 1][field] for generation in completed]
            valid_values = [value for value in values if value is not None]
            item[field] = mean_or_none(valid_values)
            item[f"{field}_valid_generation_count"] = len(valid_values)
        per_step.append(item)
    return per_step


def build_plot_payload(per_step):
    payload = {
        "steps": [item["step_number"] for item in per_step],
        "diffusion_percent": [item["step_fraction"] * 100.0 for item in per_step],
    }
    for key in SIGNAL_KEYS:
        payload[key] = [item[f"{key}_rel_l1"] for item in per_step]
    return payload


def update_global_aggregation(report):
    completed_count = report["progress"]["completed"]
    if completed_count == 0:
        per_step = []
        plot_payload = {}
    else:
        per_step = summarize_generations(report["generations"], CONFIG["num_inference_steps"])
        plot_payload = build_plot_payload(per_step)
    report["global_aggregation"] = {
        "method": "Mean across generation-level per-step condition means; null values excluded.",
        "completed_generation_count": completed_count,
        "per_step": per_step,
        "plot_payload": plot_payload,
    }


def save_signal_plot(plot_payload, plot_path):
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


def run_generations(pipe, report, report_path, run_dir):
    num_conditions = report["generation"]["num_conditions"]
    mode = report["capture"]["mode"]
    save_images = report["generation"]["save_images"]
    collector = TimestepL1SignalCollector(
        num_steps=CONFIG["num_inference_steps"],
        num_conditions=num_conditions,
    )
    collector.install(pipe.transformer)
    try:
        for generation in report["generations"]:
            generation["status"] = "running"
            generation["started_at"] = utc_now()
            report["run"]["stage"] = "generating"
            report["run"]["current_generation_number"] = generation["generation_number"]
            update_progress(report)

            started = time.perf_counter()
            output = None
            collector.reset_generation()
            try:
                with torch.inference_mode():
                    output = pipe(
                        prompt=generation["prompt"],
                        negative_prompt=CONFIG["negative_prompt"],
                        num_inference_steps=CONFIG["num_inference_steps"],
                        generator=torch.Generator(CONFIG["device"]).manual_seed(generation["seed"]),
                        width=CONFIG["width"],
                        height=CONFIG["height"],
                    )
                validate_generation_records(collector)
                generation["observed_transformer_calls"] = len(collector.records)
                generation["records"] = [dict(record) for record in collector.records]
                generation["per_step"] = summarize_records(
                    generation["records"],
                    CONFIG["num_inference_steps"],
                )
                if save_images:
                    image_path = (
                        run_dir / "generated_image.png"
                        if mode == "fixed"
                        else run_dir / f"generation_{generation['generation_index']:03d}.png"
                    )
                    output.images[0].save(image_path)
                    generation["image_path"] = artifact_path(image_path)
                    report["artifacts"]["images"].append(generation["image_path"])
                generation["status"] = "completed"
                generation["completed_at"] = utc_now()
                generation["elapsed_seconds"] = float(time.perf_counter() - started)
                generation["failure"] = None
                update_progress(report)
                write_json_atomic(report_path, report)
                source = (
                    f"prompt_line={generation['prompt_source_line_number']}"
                    if mode == "random"
                    else "fixed_prompt"
                )
                log(
                    f"[{generation['generation_number']:03d}/{len(report['generations']):03d}] "
                    f"seed={generation['seed']} {source}"
                )
            except BaseException as exc:
                generation["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                generation["completed_at"] = utc_now()
                generation["elapsed_seconds"] = float(time.perf_counter() - started)
                generation["observed_transformer_calls"] = len(collector.records)
                generation["records"] = [dict(record) for record in collector.records]
                if generation["records"]:
                    generation["per_step"] = summarize_records(
                        generation["records"],
                        CONFIG["num_inference_steps"],
                    )
                generation["failure"] = {
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
                update_progress(report)
                raise
            finally:
                output = None
                collector.release_snapshots()
        report["run"]["current_generation_number"] = None
    finally:
        collector.remove()
        collector.release_snapshots()


def validate_nonnegative_finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是有限非负数。")
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} 必须是有限非负数。")


def validate_positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} 必须为正整数。")
    if value <= 0:
        raise ValueError(f"{name} 必须大于 0。")


def configured_device():
    try:
        return torch.device(CONFIG["device"])
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"不支持的 device 配置: {CONFIG['device']!r}。") from exc


def validate_runtime_device(device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"配置的设备 {device} 需要可用的 CUDA。")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"暂不支持设备类型 {device.type!r}，请使用 'cpu' 或 'cuda'。")


def validate_config():
    mode = CONFIG["mode"]
    if mode not in {"fixed", "random"}:
        raise ValueError("mode 必须是 'fixed' 或 'random'。")
    validate_nonnegative_finite_number(CONFIG["guidance_scale"], "guidance_scale")
    validate_positive_integer(CONFIG["num_inference_steps"], "num_inference_steps")
    validate_positive_integer(CONFIG["width"], "width")
    validate_positive_integer(CONFIG["height"], "height")
    if not isinstance(CONFIG["device"], str) or not CONFIG["device"].strip():
        raise TypeError("device 必须是非空字符串。")
    if not isinstance(CONFIG["torch_dtype"], torch.dtype):
        raise TypeError("torch_dtype 必须是 torch.dtype，例如 torch.bfloat16。")
    if not isinstance(CONFIG["negative_prompt"], str):
        raise TypeError("negative_prompt 必须是字符串。")
    if mode == "fixed":
        if not isinstance(FIXED_CONFIG["prompt"], str) or not FIXED_CONFIG["prompt"].strip():
            raise ValueError("fixed prompt 不得为空。")
        if not isinstance(FIXED_CONFIG["seed"], int) or isinstance(FIXED_CONFIG["seed"], bool):
            raise TypeError("fixed seed 必须为整数。")
        if not isinstance(FIXED_CONFIG["save_image"], bool):
            raise TypeError("save_image 必须为布尔值。")
        return
    if not isinstance(RANDOM_CONFIG["generation_count"], int) or isinstance(
        RANDOM_CONFIG["generation_count"], bool
    ):
        raise TypeError("generation_count 必须为正整数。")
    if RANDOM_CONFIG["generation_count"] <= 0:
        raise ValueError("generation_count 必须大于 0。")
    if not isinstance(RANDOM_CONFIG["generation_seed_upper_bound"], int) or isinstance(
        RANDOM_CONFIG["generation_seed_upper_bound"], bool
    ):
        raise TypeError("generation_seed_upper_bound 必须为正整数。")
    if RANDOM_CONFIG["generation_seed_upper_bound"] <= 0:
        raise ValueError("generation_seed_upper_bound 必须大于 0。")
    if not isinstance(RANDOM_CONFIG["save_images"], bool):
        raise TypeError("save_images 必须为布尔值。")


def build_capture_plan():
    if CONFIG["mode"] == "fixed":
        return build_fixed_generation_plan(), None, None, None
    prompts, prompt_source = load_prompts()
    master_seed, master_seed_source = resolve_master_seed()
    generations = build_random_generation_plan(prompts, master_seed)
    return generations, prompt_source, master_seed, master_seed_source


def main():
    validate_config()
    generations, prompt_source, master_seed, master_seed_source = build_capture_plan()
    run_id, run_dir = create_run_directory()
    report_dir = run_dir / "report"
    report_dir.mkdir()
    report_path = report_dir / "report.json"
    plot_path = run_dir / "timestep_l1_signals.png"
    report = build_initial_report(
        run_id,
        report_path,
        CONFIG["mode"],
        prompt_source,
        master_seed,
        master_seed_source,
        generations,
    )
    write_json_atomic(report_path, report)

    try:
        report["run"]["stage"] = "model_loading"
        write_json_atomic(report_path, report)
        log("正在初始化 ModularPipeline...")
        pipe = ModularPipeline.from_pretrained(str(CONFIG["model_path"]))
        pipe.load_components(
            pretrained_model_name_or_path=str(CONFIG["model_path"]),
            torch_dtype=CONFIG["torch_dtype"],
            local_files_only=True,
        )
        pipe.guider.guidance_scale = CONFIG["guidance_scale"]
        if not math.isclose(
            float(pipe.guider.guidance_scale),
            float(CONFIG["guidance_scale"]),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise RuntimeError(f"实际 CFG 为 {pipe.guider.guidance_scale}，预期为 {CONFIG['guidance_scale']}。")
        device = configured_device()
        validate_runtime_device(device)
        pipe = pipe.to(device)

        num_conditions = max(1, int(getattr(pipe.guider, "num_conditions", 1)))
        update_pipeline_metadata(report, pipe, num_conditions)
        report["run"]["stage"] = "model_ready"
        write_json_atomic(report_path, report)

        mode_detail = (
            f"master_seed={master_seed}"
            if CONFIG["mode"] == "random"
            else f"seed={FIXED_CONFIG['seed']}"
        )
        log(
            f"开始 {len(generations)} 次 {CONFIG['mode']} 生成: "
            f"CFG={CONFIG['guidance_scale']}, steps={CONFIG['num_inference_steps']}, "
            f"conditions={num_conditions}, {mode_detail}"
        )
        run_generations(pipe, report, report_path, run_dir)

        if report["progress"]["completed"] != len(generations):
            raise RuntimeError("未完成全部生成，拒绝创建汇总图。")

        report["run"]["stage"] = "aggregating"
        update_global_aggregation(report)
        plot_payload = report["global_aggregation"]["plot_payload"]

        report["run"]["stage"] = "plotting"
        save_signal_plot(plot_payload, plot_path)
        report["artifacts"]["plots"] = [artifact_path(plot_path)]
        report["status"] = "completed"
        report["run"]["stage"] = "completed"
        report["run"]["current_generation_number"] = None
        report["run"]["completed_at"] = utc_now()
        report["failure"] = None
        write_json_atomic(report_path, report)

        log(f"汇总曲线已保存: {plot_path}")
        log(f"JSON report 已保存: {report_path}")
    except BaseException as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        report["status"] = "interrupted" if interrupted else "failed"
        report["run"]["completed_at"] = utc_now()
        report["failure"] = {
            "stage": report["run"]["stage"],
            "generation_number": report["run"]["current_generation_number"],
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        update_progress(report)
        update_global_aggregation(report)
        try:
            write_json_atomic(report_path, report)
        except OSError:
            pass
        raise


if __name__ == "__main__":
    main()
