import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


SIGNAL_KEYS = (
    "model_output",
    "model_output_residual",
    "raw_noisy_latent",
    "patch_noisy_token",
    "raw_timestep",
    "temb",
    "embedded_timestep",
    "text_embedding",
    "time_embedding_modulated_noisy_input",
)

PROXY_KEYS = (
    "raw_noisy_latent",
    "patch_noisy_token",
    "raw_timestep",
    "temb",
    "embedded_timestep",
    "text_embedding",
    "time_embedding_modulated_noisy_input",
)

TARGET_KEYS = (
    "model_output",
    "model_output_residual",
)

REL_L1_FIELDS = {key: f"{key}_rel_l1" for key in SIGNAL_KEYS}
MODULATED_INPUT_KEY = "time_embedding_modulated_noisy_input"
RESIDUAL_TARGET_KEY = "model_output_residual"
POLYNOMIAL_DEGREE = 4
LOG_EPSILON = 1e-12

DISPLAY_NAMES = {
    "raw_noisy_latent": "raw noisy latent",
    "patch_noisy_token": "patch noisy token",
    "raw_timestep": "timestep",
    "temb": "temb",
    "embedded_timestep": "embedded timestep",
    "text_embedding": "text embedding",
    "time_embedding_modulated_noisy_input": "time-emb modulated noisy input",
    "model_output": "model output",
    "model_output_residual": "block-stack residual",
}

NEGATIVE_PROMPT = (
    "worst quality, low quality, score_1, score_2, score_3, artist name, "
    "blurry, jpeg artifacts, chromatic aberration"
)

# Generation and analysis defaults remain editable through this configuration block.
FIXED_GENERATION_CONFIG = {
    "device": "cuda",
    "torch_dtype": "torch.bfloat16",
    "num_inference_steps": 30,
    "guidance_scale": 4.0,
    "width": 864,
    "height": 1536,
    "seed_base": 10000,
    "negative_prompt": NEGATIVE_PROMPT,
    "save_images": False,
}

# Validated dataviz palette slots. Target identity is reinforced by marker,
# line, and hatch differences rather than color alone.
SURFACE_COLOR = "#fcfcfb"
INK_COLOR = "#0b0b0b"
SECONDARY_INK = "#52514e"
GRID_COLOR = "#e1e0d9"
TARGET_STYLES = {
    "model_output": {"color": "#2a78d6", "marker": "o", "linestyle": "-", "hatch": "//"},
    "model_output_residual": {"color": "#1baf7a", "marker": "D", "linestyle": "--", "hatch": "\\\\"},
}

# Third-party dependencies are populated only by load_runtime_dependencies(),
# which is called from main(). Importing this project script therefore performs
# no model, CUDA, generation, analysis, or plotting work.
np = None
plt = None
torch = None
ModularPipeline = None
tqdm = None
Normalize = None
LinearSegmentedColormap = None
Patch = None


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def log(message):
    try:
        print(message, flush=True)
    except (OSError, ValueError):
        pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Collect all nine TeaCache transition signals once, then fit the "
            "coefficient and run proxy/timestep analyses."
        )
    )
    parser.add_argument(
        "--prompt-count",
        type=int,
        default=100,
        help="Number of non-empty prompts to sample from prompts.txt (default: 100).",
    )
    parser.add_argument(
        "--prompts",
        default="prompts.txt",
        help="Prompt file path, absolute or relative to this script (default: prompts.txt).",
    )
    return parser.parse_args(argv)


def resolve_from_project(project_root, value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def build_config(project_root, args):
    output_root = project_root / "outputs"
    return {
        **FIXED_GENERATION_CONFIG,
        "project_root": project_root,
        "model_path": project_root / "Anima-Base-v1.0-Diffusers",
        "prompt_path": resolve_from_project(project_root, args.prompts),
        "output_root": output_root,
        "runs_dir": output_root / "get_coefficient_and_analyze",
        "prompt_count": args.prompt_count,
        "polynomial_degree": POLYNOMIAL_DEGREE,
        "log_epsilon": LOG_EPSILON,
    }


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


def configured_device(config):
    try:
        return torch.device(config["device"])
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Unsupported device configuration: {config['device']!r}.") from exc


def validate_runtime_device(device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Configured device {device} requires an available CUDA device.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Configured device type {device.type!r} is not supported; use 'cpu' or 'cuda'.")


def validate_config(config):
    validate_positive_integer(config["prompt_count"], "--prompt-count")
    validate_positive_integer(config["num_inference_steps"], "num_inference_steps")
    if config["num_inference_steps"] < 2:
        raise ValueError("num_inference_steps must be at least 2 for transition analysis.")
    validate_positive_integer(config["width"], "width")
    validate_positive_integer(config["height"], "height")
    validate_positive_integer(config["polynomial_degree"], "polynomial_degree")
    if not isinstance(config["seed_base"], int) or isinstance(config["seed_base"], bool):
        raise TypeError("seed_base must be an integer.")
    validate_nonnegative_finite_number(config["guidance_scale"], "guidance_scale")
    if (
        isinstance(config["log_epsilon"], bool)
        or not isinstance(config["log_epsilon"], (int, float))
        or not math.isfinite(float(config["log_epsilon"]))
        or float(config["log_epsilon"]) <= 0.0
    ):
        raise ValueError("log_epsilon must be a finite positive number.")
    normalized_torch_dtype_name(config["torch_dtype"])
    if not isinstance(config["device"], str) or not config["device"].strip():
        raise TypeError("device must be a nonempty string.")
    if not isinstance(config["negative_prompt"], str):
        raise TypeError("negative_prompt must be a string.")
    if not isinstance(config["save_images"], bool):
        raise TypeError("save_images must be bool.")


def load_runtime_dependencies():
    global LinearSegmentedColormap, ModularPipeline, Normalize, Patch
    global np, plt, torch, tqdm

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as imported_plt
    import numpy as imported_np
    import torch as imported_torch
    from diffusers import ModularPipeline as ImportedModularPipeline
    from matplotlib.colors import LinearSegmentedColormap as ImportedLinearSegmentedColormap
    from matplotlib.colors import Normalize as ImportedNormalize
    from matplotlib.patches import Patch as ImportedPatch
    from tqdm import tqdm as imported_tqdm

    np = imported_np
    plt = imported_plt
    torch = imported_torch
    ModularPipeline = ImportedModularPipeline
    tqdm = imported_tqdm
    Normalize = ImportedNormalize
    LinearSegmentedColormap = ImportedLinearSegmentedColormap
    Patch = ImportedPatch


def package_version(package_name):
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def create_run_directory(config):
    config["runs_dir"].mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = config["runs_dir"] / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = config["runs_dir"] / f"{run_id}-{suffix:02d}"
        suffix += 1
    run_dir.mkdir()
    report_dir = run_dir / "report"
    report_dir.mkdir()
    return run_dir.name, run_dir, report_dir / "report.json"


def artifact_path(path, config):
    return path.resolve().relative_to(config["output_root"].resolve()).as_posix()


def normalize_json(value):
    """Normalize arbitrary metadata and reject non-finite analysis payloads."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): normalize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json(item) for item in value]
    if hasattr(value, "item"):
        try:
            return normalize_json(value.item())
        except (TypeError, ValueError, RuntimeError):
            pass
    if hasattr(value, "to_dict"):
        try:
            return normalize_json(value.to_dict())
        except (TypeError, ValueError, RuntimeError):
            pass
    return str(value)


def write_json_atomic(path, payload):
    """Write strict JSON to a same-directory temporary file, then replace."""
    normalized = normalize_json(payload)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(normalized, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_image_atomic(image, path):
    temporary_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    try:
        image.save(temporary_path, format="PNG")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_prompts(config):
    prompt_path = config["prompt_path"]
    raw_bytes = prompt_path.read_bytes()
    text = raw_bytes.decode("utf-8")
    eligible = []
    for source_line_number, line in enumerate(text.splitlines(), start=1):
        prompt = line.strip()
        if prompt:
            eligible.append(
                {
                    "prompt_index": len(eligible),
                    "source_line_number": source_line_number,
                    "prompt": prompt,
                }
            )
    selected = eligible[: config["prompt_count"]]
    if not selected:
        raise ValueError(f"No non-empty prompts found in {prompt_path}.")
    source = {
        "path": (
            prompt_path.relative_to(config["project_root"]).as_posix()
            if prompt_path.is_relative_to(config["project_root"])
            else prompt_path.as_posix()
        ),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "source_line_count": len(text.splitlines()),
        "eligible_prompt_count": len(eligible),
        "selected_prompt_count": len(selected),
    }
    return selected, source


def initial_report(run_id, report_path, config):
    return {
        "schema_version": 1,
        "status": "running",
        "run_id": run_id,
        "path_base": "outputs",
        "run": {
            "script": Path(__file__).name,
            "stage": "initializing",
            "started_at": utc_now(),
            "completed_at": None,
            "current_prompt_index": None,
        },
        "generation": {
            "model": {
                "path": (
                    config["model_path"].relative_to(config["project_root"]).as_posix()
                    if config["model_path"].is_relative_to(config["project_root"])
                    else config["model_path"].as_posix()
                ),
                "pipeline_class": None,
                "transformer_class": None,
                "device": config["device"],
                "torch_dtype": config["torch_dtype"],
            },
            "scheduler": {"class_name": None, "config": {}},
            "prompt_count_requested": config["prompt_count"],
            "prompt_count_selected": 0,
            "num_inference_steps": config["num_inference_steps"],
            "guidance_scale": config["guidance_scale"],
            "width": config["width"],
            "height": config["height"],
            "negative_prompt": config["negative_prompt"],
            "seed_policy": f"{config['seed_base']} + prompt_index",
            "seeds": [],
            "prompts": [],
            "num_conditions": None,
            "save_images": config["save_images"],
        },
        "analysis_configuration": {
            "polynomial_degree": config["polynomial_degree"],
            "log_epsilon": config["log_epsilon"],
        },
        "prompt_source": None,
        "software": {
            "python": sys.version.split()[0],
            "torch": None,
            "diffusers": None,
            "numpy": None,
            "matplotlib": None,
        },
        "sampling": {
            "collector_count": 1,
            "sampling_pass_count": 1,
            "snapshot_policy": (
                "Only current and previous detached float32 CPU snapshots are retained per signal "
                "and condition; trajectories are reduced immediately to scalar transition rows."
            ),
            "expected_transition_count": None,
            "observed_transition_count": 0,
            "progress": {
                "planned": 0,
                "pending": 0,
                "running": 0,
                "completed": 0,
                "failed": 0,
                "interrupted": 0,
            },
            "samples": [],
        },
        "transition_schema": {
            "identity_fields": [
                "prompt_index",
                "seed",
                "condition_index",
                "from_step",
                "to_step",
            ],
            "relative_l1_fields": [REL_L1_FIELDS[key] for key in SIGNAL_KEYS],
            "signal_order": list(SIGNAL_KEYS),
            "relative_l1_definition": "mean(abs(current - previous)) / (mean(abs(previous)) + 1e-8)",
        },
        "transitions": [],
        "coefficient_fit": None,
        "proxy_correlation": None,
        "timestep_analysis": None,
        "artifacts": {
            "images": [],
            "plots": [],
            "reports": [artifact_path(report_path, config)],
        },
        "json_policy": {
            "nonfinite_observations": "rejected during sampling",
            "nonfinite_derived_values": "normalized to null",
            "serializer": "allow_nan=False",
            "writes": "atomic same-directory os.replace",
        },
        "failure": None,
    }


def refresh_progress(report):
    statuses = [sample["status"] for sample in report["sampling"]["samples"]]
    report["sampling"]["progress"] = {
        "planned": len(statuses),
        "pending": statuses.count("pending"),
        "running": statuses.count("running"),
        "completed": statuses.count("completed"),
        "failed": statuses.count("failed"),
        "interrupted": statuses.count("interrupted"),
    }
    report["sampling"]["observed_transition_count"] = len(report["transitions"])


def populate_prompt_plan(report, prompts, prompt_source, config):
    seeds = [config["seed_base"] + index for index in range(len(prompts))]
    report["prompt_source"] = prompt_source
    report["generation"]["prompt_count_selected"] = len(prompts)
    report["generation"]["prompts"] = [entry["prompt"] for entry in prompts]
    report["generation"]["seeds"] = seeds
    report["sampling"]["samples"] = [
        {
            "prompt_index": index,
            "source_line_number": entry["source_line_number"],
            "seed": seeds[index],
            "status": "pending",
            "started_at": None,
            "completed_at": None,
            "elapsed_seconds": None,
            "expected_transformer_calls": None,
            "observed_transformer_calls": 0,
            "expected_transition_count": None,
            "observed_transition_count": 0,
            "image_path": None,
            "failure": None,
        }
        for index, entry in enumerate(prompts)
    ]
    refresh_progress(report)


def update_pipeline_metadata(report, pipe, num_conditions, config):
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        components = getattr(pipe, "components", {})
        scheduler = components.get("scheduler") if hasattr(components, "get") else None
    scheduler_config = getattr(scheduler, "config", {}) if scheduler is not None else {}
    report["generation"]["model"]["pipeline_class"] = type(pipe).__name__
    report["generation"]["model"]["transformer_class"] = type(pipe.transformer).__name__
    report["generation"]["scheduler"] = {
        "class_name": type(scheduler).__name__ if scheduler is not None else None,
        "config": normalize_json(dict(scheduler_config)),
    }
    report["generation"]["num_conditions"] = int(num_conditions)
    expected_calls = config["num_inference_steps"] * num_conditions
    expected_rows = (config["num_inference_steps"] - 1) * num_conditions
    report["sampling"]["expected_transition_count"] = expected_rows * len(
        report["sampling"]["samples"]
    )
    for sample in report["sampling"]["samples"]:
        sample["expected_transformer_calls"] = int(expected_calls)
        sample["expected_transition_count"] = int(expected_rows)


def first_tensor_value(value):
    if isinstance(value, (tuple, list)):
        return value[0] if value else None
    return value


def tensor_snapshot(value):
    value = first_tensor_value(value)
    if value is None:
        return None
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach().float().cpu()


def relative_l1(current, previous):
    value = ((current - previous).abs().mean() / (previous.abs().mean() + 1e-8)).item()
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("A sampled relative-L1 value was non-finite.")
    return value


class BroadTransitionCollector:
    """Collect all nine signals and immediately emit aligned scalar transitions."""

    def __init__(self, num_steps, num_conditions, destination):
        self.num_steps = int(num_steps)
        self.num_conditions = max(1, int(num_conditions))
        self.destination = destination
        self.handles = []
        self.prompt_index = None
        self.seed = None
        self.call_index = 0
        self.current = None
        self.current_block_stack_input = None
        self.previous = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}

    def install(self, transformer):
        first_block = transformer.transformer_blocks[0]
        last_block = transformer.transformer_blocks[-1]
        self.handles = [
            transformer.register_forward_pre_hook(self.transformer_pre_hook, with_kwargs=True),
            transformer.register_forward_hook(self.transformer_forward_hook, with_kwargs=True),
            transformer.patch_embed.register_forward_hook(self.patch_embed_forward_hook),
            first_block.register_forward_pre_hook(self.first_block_pre_hook, with_kwargs=True),
            last_block.register_forward_hook(self.last_block_forward_hook, with_kwargs=True),
            first_block.norm1.register_forward_pre_hook(self.norm1_pre_hook, with_kwargs=True),
            first_block.norm1.register_forward_hook(self.norm1_forward_hook, with_kwargs=True),
        ]

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def reset_prompt(self, prompt_index, seed):
        self.release_snapshots()
        self.prompt_index = int(prompt_index)
        self.seed = int(seed)
        self.call_index = 0
        self.previous = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}

    def release_snapshots(self):
        self.current = None
        self.current_block_stack_input = None
        self.previous = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}

    @property
    def condition_index(self):
        return self.call_index % self.num_conditions

    @property
    def step_index(self):
        return self.call_index // self.num_conditions

    def begin_call(self):
        if self.current is not None:
            raise RuntimeError("A new transformer call began before the prior call was finalized.")
        if self.step_index >= self.num_steps:
            raise RuntimeError("Observed more transformer calls than configured steps and conditions.")
        self.current = {key: None for key in SIGNAL_KEYS}
        self.current_block_stack_input = None

    def capture(self, key, value):
        if self.current is None:
            raise RuntimeError(f"Signal {key!r} arrived outside a transformer call.")
        snapshot = tensor_snapshot(value)
        if snapshot is None:
            raise RuntimeError(f"Signal {key!r} produced no tensor value.")
        self.current[key] = snapshot

    def finish_call(self):
        if self.current is None:
            raise RuntimeError("Transformer output arrived without a current signal set.")
        missing = [key for key in SIGNAL_KEYS if self.current[key] is None]
        if missing:
            raise RuntimeError(f"Transformer call is missing signals: {', '.join(missing)}")

        condition_index = self.condition_index
        step_number = self.step_index + 1
        if step_number > 1:
            row = {
                "prompt_index": self.prompt_index,
                "seed": self.seed,
                "condition_index": int(condition_index),
                "from_step": int(step_number - 1),
                "to_step": int(step_number),
            }
            for key in SIGNAL_KEYS:
                previous = self.previous[key][condition_index]
                if previous is None:
                    raise RuntimeError(
                        f"Signal {key!r} has no previous snapshot at step {step_number}, "
                        f"condition {condition_index}."
                    )
                row[REL_L1_FIELDS[key]] = relative_l1(self.current[key], previous)
            self.destination.append(row)

        for key in SIGNAL_KEYS:
            self.previous[key][condition_index] = self.current[key]
        self.current = None
        self.current_block_stack_input = None
        self.call_index += 1

    def transformer_pre_hook(self, module, args, kwargs):
        del module
        self.begin_call()
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        encoder_hidden_states = kwargs.get(
            "encoder_hidden_states", args[2] if len(args) > 2 else None
        )
        text_context = first_tensor_value(encoder_hidden_states)
        self.capture("raw_noisy_latent", hidden_states)
        self.capture("raw_timestep", timestep)
        self.capture("text_embedding", text_context)

    def patch_embed_forward_hook(self, module, args, output):
        del module, args
        patch_tokens = first_tensor_value(output)
        if torch.is_tensor(patch_tokens) and patch_tokens.ndim == 5:
            patch_tokens = patch_tokens.flatten(1, 3)
        self.capture("patch_noisy_token", patch_tokens)

    def first_block_pre_hook(self, module, args, kwargs):
        del module
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        self.current_block_stack_input = tensor_snapshot(hidden_states)
        if self.current_block_stack_input is None:
            raise RuntimeError("Could not snapshot the transformer block-stack input.")

    def last_block_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        if self.current_block_stack_input is None:
            raise RuntimeError("Block-stack output arrived without its input snapshot.")
        block_stack_output = tensor_snapshot(output)
        if block_stack_output is None:
            raise RuntimeError("Could not snapshot the transformer block-stack output.")
        residual = block_stack_output - self.current_block_stack_input
        self.capture("model_output_residual", residual)
        self.current_block_stack_input = None

    def norm1_pre_hook(self, module, args, kwargs):
        del module
        embedded_timestep = kwargs.get(
            "embedded_timestep", args[1] if len(args) > 1 else None
        )
        temb = kwargs.get("temb", args[2] if len(args) > 2 else None)
        self.capture("embedded_timestep", embedded_timestep)
        self.capture("temb", temb)

    def norm1_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        self.capture("time_embedding_modulated_noisy_input", output)

    def transformer_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        model_output = output.sample if hasattr(output, "sample") else first_tensor_value(output)
        self.capture("model_output", model_output)
        self.finish_call()

    def validate_completed_prompt(self, row_count_before):
        expected_calls = self.num_steps * self.num_conditions
        expected_rows = (self.num_steps - 1) * self.num_conditions
        observed_rows = len(self.destination) - row_count_before
        if self.call_index != expected_calls:
            raise RuntimeError(
                f"Observed {self.call_index} transformer calls; expected {expected_calls}."
            )
        if self.current is not None or self.current_block_stack_input is not None:
            raise RuntimeError("Collector retained an unfinished current call.")
        if observed_rows != expected_rows:
            raise RuntimeError(f"Observed {observed_rows} transition rows; expected {expected_rows}.")


def run_sampling(pipe, prompts, report, report_path, run_dir, config):
    num_conditions = report["generation"]["num_conditions"]
    collector = BroadTransitionCollector(
        config["num_inference_steps"],
        num_conditions,
        report["transitions"],
    )
    collector.install(pipe.transformer)
    try:
        progress = tqdm(prompts, desc="Collecting aligned TeaCache transitions")
        for prompt_index, prompt_entry in enumerate(progress):
            sample = report["sampling"]["samples"][prompt_index]
            seed = config["seed_base"] + prompt_index
            sample["status"] = "running"
            sample["started_at"] = utc_now()
            report["run"]["stage"] = "sampling"
            report["run"]["current_prompt_index"] = prompt_index
            collector.reset_prompt(prompt_index, seed)
            row_count_before = len(report["transitions"])
            refresh_progress(report)
            write_json_atomic(report_path, report)

            started = time.perf_counter()
            result = None
            try:
                with torch.inference_mode():
                    result = pipe(
                        prompt=prompt_entry["prompt"],
                        negative_prompt=config["negative_prompt"],
                        num_inference_steps=config["num_inference_steps"],
                        generator=torch.Generator(config["device"]).manual_seed(seed),
                        width=config["width"],
                        height=config["height"],
                    )
                collector.validate_completed_prompt(row_count_before)
                if config["save_images"]:
                    image_path = run_dir / f"sample_{prompt_index:03d}.png"
                    save_image_atomic(result.images[0], image_path)
                    sample["image_path"] = artifact_path(image_path, config)
                    report["artifacts"]["images"].append(sample["image_path"])
                sample["status"] = "completed"
                sample["completed_at"] = utc_now()
                sample["elapsed_seconds"] = float(time.perf_counter() - started)
                sample["observed_transformer_calls"] = collector.call_index
                sample["observed_transition_count"] = (
                    len(report["transitions"]) - row_count_before
                )
                sample["failure"] = None
                refresh_progress(report)
                write_json_atomic(report_path, report)
            except BaseException as exc:
                sample["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                sample["completed_at"] = utc_now()
                sample["elapsed_seconds"] = float(time.perf_counter() - started)
                sample["observed_transformer_calls"] = collector.call_index
                sample["observed_transition_count"] = (
                    len(report["transitions"]) - row_count_before
                )
                sample["failure"] = {
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
                refresh_progress(report)
                write_json_atomic(report_path, report)
                raise
            finally:
                result = None
                collector.release_snapshots()
    finally:
        collector.remove()
        collector.release_snapshots()
        report["run"]["current_prompt_index"] = None


def finite_float_or_none(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def pearson_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return finite_float_or_none(np.corrcoef(x, y)[0, 1])


def spearman_corr(x, y):
    if len(x) < 2:
        return None
    return pearson_corr(rankdata(x), rankdata(y))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return None
    total = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if total == 0.0:
        return None
    residual = float(np.sum((y_true - y_pred) ** 2))
    return finite_float_or_none(1.0 - residual / total)


def polynomial_fit(x, y, degree):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) <= degree or len(np.unique(x)) <= degree:
        return None, None, None, int(len(x))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coefficients = np.polyfit(x, y, degree)
        predictions = np.polyval(coefficients, x)
    except (FloatingPointError, ValueError, np.linalg.LinAlgError):
        return None, None, None, int(len(x))
    if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(predictions)):
        return None, None, None, int(len(x))
    return coefficients, predictions, r2_score(y, predictions), int(len(x))


def transition_arrays(rows, x_field, y_field, positive=False):
    indices = []
    x_values = []
    y_values = []
    for index, row in enumerate(rows):
        x_value = row[x_field]
        y_value = row[y_field]
        if not (math.isfinite(x_value) and math.isfinite(y_value)):
            continue
        if positive and (x_value <= 0.0 or y_value <= 0.0):
            continue
        indices.append(index)
        x_values.append(x_value)
        y_values.append(y_value)
    return (
        np.asarray(indices, dtype=np.int64),
        np.asarray(x_values, dtype=np.float64),
        np.asarray(y_values, dtype=np.float64),
    )


def timestep_analysis(rows, config):
    input_field = REL_L1_FIELDS[MODULATED_INPUT_KEY]
    residual_field = REL_L1_FIELDS[RESIDUAL_TARGET_KEY]
    points = [
        {
            "row_index": index,
            "prompt_index": row["prompt_index"],
            "seed": row["seed"],
            "condition_index": row["condition_index"],
            "from_step": row["from_step"],
            "to_step": row["to_step"],
            "modulated_input_rel_l1": row[input_field],
            "residual_output_rel_l1": row[residual_field],
        }
        for index, row in enumerate(rows)
    ]
    statistics = []
    for to_step in range(2, config["num_inference_steps"] + 1):
        selected = [point for point in points if point["to_step"] == to_step]
        x = np.asarray(
            [point["modulated_input_rel_l1"] for point in selected], dtype=np.float64
        )
        y = np.asarray(
            [point["residual_output_rel_l1"] for point in selected], dtype=np.float64
        )
        statistics.append(
            {
                "to_step": to_step,
                "count": int(len(selected)),
                "modulated_input_mean": finite_float_or_none(np.mean(x)) if len(x) else None,
                "modulated_input_std": finite_float_or_none(np.std(x)) if len(x) else None,
                "residual_output_mean": finite_float_or_none(np.mean(y)) if len(y) else None,
                "residual_output_std": finite_float_or_none(np.std(y)) if len(y) else None,
                "within_step_pearson": pearson_corr(x, y),
            }
        )
    return {
        "input_signal": MODULATED_INPUT_KEY,
        "target_signal": RESIDUAL_TARGET_KEY,
        "point_count": len(points),
        "points": points,
        "statistics": statistics,
    }


def coefficient_analysis(rows, timestep_result, config):
    input_field = REL_L1_FIELDS[MODULATED_INPUT_KEY]
    residual_field = REL_L1_FIELDS[RESIDUAL_TARGET_KEY]
    row_indices, x, y = transition_arrays(rows, input_field, residual_field)
    coefficients, predictions, raw_r2, raw_count = polynomial_fit(
        x, y, config["polynomial_degree"]
    )

    mean_points = []
    mean_x = []
    mean_y = []
    for item in timestep_result["statistics"]:
        if item["modulated_input_mean"] is None or item["residual_output_mean"] is None:
            continue
        mean_points.append(
            {
                "to_step": item["to_step"],
                "source_transition_count": item["count"],
                "modulated_input_mean": item["modulated_input_mean"],
                "residual_output_mean": item["residual_output_mean"],
            }
        )
        mean_x.append(item["modulated_input_mean"])
        mean_y.append(item["residual_output_mean"])

    mean_coefficients, mean_predictions, mean_r2, mean_count = polynomial_fit(
        mean_x, mean_y, config["polynomial_degree"]
    )
    if mean_predictions is not None:
        for point, prediction in zip(mean_points, mean_predictions):
            point["prediction"] = float(prediction)
    else:
        for point in mean_points:
            point["prediction"] = None

    return {
        "relationship": (
            "time_embedding_modulated_noisy_input_rel_l1 -> "
            "model_output_residual_rel_l1"
        ),
        "degree": config["polynomial_degree"],
        "coefficient_order": "descending powers",
        "raw_points": {
            "count": raw_count,
            "row_indices": row_indices.tolist(),
            "input_values": x.tolist(),
            "target_values": y.tolist(),
            "coefficients": coefficients.tolist() if coefficients is not None else None,
            "predictions": predictions.tolist() if predictions is not None else None,
            "r2": raw_r2,
        },
        "per_timestep_means": {
            "count": mean_count,
            "points": mean_points,
            "coefficients": (
                mean_coefficients.tolist() if mean_coefficients is not None else None
            ),
            "predictions": (
                mean_predictions.tolist() if mean_predictions is not None else None
            ),
            "r2": mean_r2,
        },
    }


def proxy_correlation_analysis(rows, config):
    results = {}
    ranking_rows = []
    for target_key in TARGET_KEYS:
        target_results = {}
        target_field = REL_L1_FIELDS[target_key]
        for proxy_key in PROXY_KEYS:
            proxy_field = REL_L1_FIELDS[proxy_key]
            _, raw_x, raw_y = transition_arrays(rows, proxy_field, target_field)
            raw_coefficients, _, raw_poly_r2, raw_poly_count = polynomial_fit(
                raw_x, raw_y, config["polynomial_degree"]
            )

            _, positive_x, positive_y = transition_arrays(
                rows, proxy_field, target_field, positive=True
            )
            log_x = np.log(positive_x) if len(positive_x) else positive_x
            log_y = np.log(positive_y) if len(positive_y) else positive_y
            log_coefficients, _, log_poly_r2, log_poly_count = polynomial_fit(
                log_x, log_y, config["polynomial_degree"]
            )

            raw_count = int(len(raw_x))
            total_rows = len(rows)
            positive_count = int(len(positive_x))
            metrics = {
                "counts": {
                    "total_transition_rows": total_rows,
                    "finite_pairs": raw_count,
                    "excluded_nonfinite_pairs": total_rows - raw_count,
                    "pearson": raw_count,
                    "spearman": raw_count,
                    "polynomial": raw_poly_count,
                    "positive_log_pairs": positive_count,
                    "excluded_nonpositive_log_pairs": raw_count - positive_count,
                    "log_polynomial": log_poly_count,
                },
                "pearson": pearson_corr(raw_x, raw_y),
                "spearman": spearman_corr(raw_x, raw_y),
                "polynomial": {
                    "degree": config["polynomial_degree"],
                    "coefficient_order": "descending powers",
                    "coefficients": (
                        raw_coefficients.tolist() if raw_coefficients is not None else None
                    ),
                    "r2": raw_poly_r2,
                    "count": raw_poly_count,
                },
                "log_polynomial": {
                    "degree": config["polynomial_degree"],
                    "transform": "natural log of positive x and y pairs",
                    "coefficient_order": "descending powers",
                    "coefficients": (
                        log_coefficients.tolist() if log_coefficients is not None else None
                    ),
                    "r2": log_poly_r2,
                    "count": log_poly_count,
                },
            }
            target_results[proxy_key] = metrics
            ranking_rows.append(
                {
                    "target": target_key,
                    "proxy": proxy_key,
                    "log_polynomial_r2": log_poly_r2,
                    "pearson": metrics["pearson"],
                    "spearman": metrics["spearman"],
                    "count": raw_count,
                }
            )
        results[target_key] = target_results

    def ranking_key(row):
        score = row["log_polynomial_r2"]
        return (score is not None, score if score is not None else float("-inf"))

    global_ranking = sorted(ranking_rows, key=ranking_key, reverse=True)
    for rank, row in enumerate(global_ranking, start=1):
        row["rank"] = rank

    per_target = {}
    for target_key in TARGET_KEYS:
        target_ranking = [row.copy() for row in global_ranking if row["target"] == target_key]
        for rank, row in enumerate(target_ranking, start=1):
            row["rank"] = rank
        per_target[target_key] = target_ranking

    return {
        "proxy_keys": list(PROXY_KEYS),
        "target_keys": list(TARGET_KEYS),
        "pair_count": len(PROXY_KEYS) * len(TARGET_KEYS),
        "degree": config["polynomial_degree"],
        "results": results,
        "ranking": {
            "metric": "log_polynomial_r2",
            "global": global_ranking,
            "per_target": per_target,
        },
    }


def configure_plot_style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE_COLOR,
            "axes.facecolor": SURFACE_COLOR,
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": INK_COLOR,
            "axes.titlecolor": INK_COLOR,
            "text.color": INK_COLOR,
            "xtick.color": SECONDARY_INK,
            "ytick.color": SECONDARY_INK,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "font.family": "sans-serif",
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
        }
    )


def format_metric(value):
    return "n/a" if value is None else f"{value:.3f}"


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE_COLOR)
    plt.close(fig)
    return path


def plot_residual_fit(rows, coefficient_result, run_dir, config):
    path = run_dir / "residual_polynomial_fitting_log.png"
    log_epsilon = config["log_epsilon"]
    input_field = REL_L1_FIELDS[MODULATED_INPUT_KEY]
    residual_field = REL_L1_FIELDS[RESIDUAL_TARGET_KEY]
    _, x, y = transition_arrays(rows, input_field, residual_field, positive=True)
    raw_fit = coefficient_result["raw_points"]
    mean_fit = coefficient_result["per_timestep_means"]
    degree = coefficient_result["degree"]

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    ax.scatter(
        np.log(np.maximum(x, log_epsilon)),
        np.log(np.maximum(y, log_epsilon)),
        s=18,
        marker="o",
        alpha=0.22,
        color="#2a78d6",
        edgecolors=SURFACE_COLOR,
        linewidths=0.4,
        label="transition rows",
    )

    if raw_fit["coefficients"] is not None and len(x):
        x_line = np.linspace(float(np.min(x)), float(np.max(x)), 400)
        y_line = np.polyval(raw_fit["coefficients"], x_line)
        valid = y_line > 0.0
        ax.plot(
            np.log(np.maximum(x_line[valid], log_epsilon)),
            np.log(y_line[valid]),
            color="#4a3aa7",
            linestyle="-",
            label=f"raw degree-{degree} fit (R²={format_metric(raw_fit['r2'])})",
        )

    mean_points = mean_fit["points"]
    mean_x = np.asarray([point["modulated_input_mean"] for point in mean_points])
    mean_y = np.asarray([point["residual_output_mean"] for point in mean_points])
    ax.scatter(
        np.log(np.maximum(mean_x, log_epsilon)),
        np.log(np.maximum(mean_y, log_epsilon)),
        s=58,
        marker="D",
        alpha=0.95,
        color="#eda100",
        edgecolors=SURFACE_COLOR,
        linewidths=1.0,
        label="per-timestep means",
        zorder=4,
    )
    if mean_fit["coefficients"] is not None and len(mean_x):
        mean_line_x = np.linspace(float(np.min(mean_x)), float(np.max(mean_x)), 300)
        mean_line_y = np.polyval(mean_fit["coefficients"], mean_line_x)
        valid = mean_line_y > 0.0
        ax.plot(
            np.log(np.maximum(mean_line_x[valid], log_epsilon)),
            np.log(mean_line_y[valid]),
            color="#e34948",
            linestyle="--",
            label=f"mean degree-{degree} fit (R²={format_metric(mean_fit['r2'])})",
        )

    ax.set_xlabel("log modulated-input relative L1")
    ax.set_ylabel("log residual-output relative L1")
    ax.set_title("TeaCache residual coefficient fit")
    ax.grid(True, alpha=0.8)
    ax.legend(loc="best")
    return save_figure(fig, path)


def plot_proxy_ranking(proxy_result, run_dir):
    path = run_dir / "proxy_correlation_ranking.png"
    rows = proxy_result["ranking"]["global"]
    degree = proxy_result["degree"]
    labels = [
        f"{DISPLAY_NAMES[row['proxy']]} → {DISPLAY_NAMES[row['target']]}" for row in rows
    ]
    values = [
        row["log_polynomial_r2"] if row["log_polynomial_r2"] is not None else 0.0
        for row in rows
    ]
    colors = [TARGET_STYLES[row["target"]]["color"] for row in rows]
    hatches = [TARGET_STYLES[row["target"]]["hatch"] for row in rows]

    fig, ax = plt.subplots(figsize=(12.5, 9.0))
    positions = np.arange(len(rows))
    bars = ax.barh(positions, values, height=0.58, color=colors, linewidth=0)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    ax.set_yticks(positions, labels=labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"log-space degree-{degree} polynomial R²")
    ax.set_title("TeaCache proxy correlation ranking")
    ax.axvline(0.0, color="#c3c2b7", linewidth=1.0)
    ax.grid(True, axis="x", alpha=0.8)
    ax.grid(False, axis="y")
    handles = [
        Patch(
            facecolor=TARGET_STYLES[target]["color"],
            hatch=TARGET_STYLES[target]["hatch"],
            linewidth=0,
            label=DISPLAY_NAMES[target],
        )
        for target in TARGET_KEYS
    ]
    ax.legend(handles=handles, title="Target", loc="lower right")
    return save_figure(fig, path)


def plot_pair_scatter(rows, proxy_key, target_key, metrics, run_dir, config):
    path = run_dir / f"{target_key}_vs_{proxy_key}.png"
    log_epsilon = config["log_epsilon"]
    proxy_field = REL_L1_FIELDS[proxy_key]
    target_field = REL_L1_FIELDS[target_key]
    _, x, y = transition_arrays(rows, proxy_field, target_field)
    log_x = np.log(np.maximum(x, log_epsilon))
    log_y = np.log(np.maximum(y, log_epsilon))
    style = TARGET_STYLES[target_key]

    fig, ax = plt.subplots(figsize=(8.2, 7.3))
    ax.scatter(
        log_x,
        log_y,
        s=18,
        marker=style["marker"],
        alpha=0.24,
        color=style["color"],
        edgecolors=SURFACE_COLOR,
        linewidths=0.4,
        label="transition rows",
    )

    log_fit = metrics["log_polynomial"]
    positive = (x > 0.0) & (y > 0.0)
    positive_log_x = np.log(x[positive]) if np.any(positive) else np.asarray([])
    if log_fit["coefficients"] is not None and len(np.unique(positive_log_x)) > 1:
        x_line = np.linspace(float(np.min(positive_log_x)), float(np.max(positive_log_x)), 300)
        y_line = np.polyval(log_fit["coefficients"], x_line)
        ax.plot(
            x_line,
            y_line,
            color="#0b0b0b",
            linestyle=style["linestyle"],
            label=(
                f"log degree-{log_fit['degree']} fit "
                f"(R²={format_metric(log_fit['r2'])})"
            ),
        )

    ax.set_xlabel(f"log {DISPLAY_NAMES[proxy_key]} relative L1")
    ax.set_ylabel(f"log {DISPLAY_NAMES[target_key]} relative L1")
    ax.set_title(
        f"{DISPLAY_NAMES[target_key]} vs {DISPLAY_NAMES[proxy_key]}\n"
        f"Pearson={format_metric(metrics['pearson'])}, "
        f"Spearman={format_metric(metrics['spearman'])}"
    )
    ax.grid(True, alpha=0.8)
    if len(ax.get_legend_handles_labels()[0]) >= 2:
        ax.legend(loc="best")
    return save_figure(fig, path)


def plot_timestep_colored(timestep_result, config, run_dir):
    path = run_dir / "scatter_colored_by_timestep.png"
    log_epsilon = config["log_epsilon"]
    points = timestep_result["points"]
    x = np.asarray([point["modulated_input_rel_l1"] for point in points])
    y = np.asarray([point["residual_output_rel_l1"] for point in points])
    steps = np.asarray([point["to_step"] for point in points])
    cmap = LinearSegmentedColormap.from_list(
        "timestep_blue", ["#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"]
    )
    norm = Normalize(vmin=2, vmax=config["num_inference_steps"])

    fig, ax = plt.subplots(figsize=(9.8, 8.0))
    scatter = ax.scatter(
        np.log(np.maximum(x, log_epsilon)),
        np.log(np.maximum(y, log_epsilon)),
        c=steps,
        cmap=cmap,
        norm=norm,
        s=20,
        alpha=0.58,
        edgecolors=SURFACE_COLOR,
        linewidths=0.35,
    )
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("target timestep")
    available_steps = sorted({int(step) for step in steps})
    tick_count = min(7, len(available_steps))
    tick_indices = (
        np.linspace(0, len(available_steps) - 1, tick_count, dtype=int)
        if tick_count
        else np.asarray([], dtype=int)
    )
    colorbar.set_ticks([available_steps[index] for index in sorted(set(tick_indices.tolist()))])
    ax.set_xlabel("log modulated-input relative L1")
    ax.set_ylabel("log residual-output relative L1")
    ax.set_title(f"TeaCache proxy by target timestep (CFG={config['guidance_scale']:.1f})")
    ax.grid(True, alpha=0.8)
    return save_figure(fig, path)


def plot_timestep_statistics(timestep_result, run_dir, config):
    path = run_dir / "per_timestep_mean_std.png"
    log_epsilon = config["log_epsilon"]
    statistics = timestep_result["statistics"]
    steps = np.asarray([item["to_step"] for item in statistics])
    input_mean = np.asarray([item["modulated_input_mean"] for item in statistics])
    input_std = np.asarray([item["modulated_input_std"] for item in statistics])
    residual_mean = np.asarray([item["residual_output_mean"] for item in statistics])
    residual_std = np.asarray([item["residual_output_std"] for item in statistics])

    def log_safe_errors(means, stds):
        lower = np.minimum(stds, np.maximum(means - log_epsilon, 0.0))
        return np.vstack([lower, stds])

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.errorbar(
        steps,
        input_mean,
        yerr=log_safe_errors(input_mean, input_std),
        marker="o",
        markersize=6,
        markeredgecolor=SURFACE_COLOR,
        markeredgewidth=1.0,
        color="#2a78d6",
        linestyle="-",
        capsize=2.5,
        label="modulated input mean ± std",
    )
    ax.errorbar(
        steps,
        residual_mean,
        yerr=log_safe_errors(residual_mean, residual_std),
        marker="D",
        markersize=6,
        markeredgecolor=SURFACE_COLOR,
        markeredgewidth=1.0,
        color="#1baf7a",
        linestyle="--",
        capsize=2.5,
        label="residual output mean ± std",
    )
    ax.set_yscale("log")
    ax.set_xlabel("target timestep")
    ax.set_ylabel("relative L1 (mean ± std, log scale)")
    ax.set_title("Per-timestep TeaCache transition statistics")
    ax.grid(True, which="both", alpha=0.8)
    ax.legend(loc="best")
    return save_figure(fig, path)


def create_all_plots(report, run_dir, config):
    rows = report["transitions"]
    coefficient_result = report["coefficient_fit"]
    proxy_result = report["proxy_correlation"]
    timestep_result = report["timestep_analysis"]

    paths = [
        plot_residual_fit(rows, coefficient_result, run_dir, config),
        plot_proxy_ranking(proxy_result, run_dir),
    ]
    for target_key in TARGET_KEYS:
        for proxy_key in PROXY_KEYS:
            metrics = proxy_result["results"][target_key][proxy_key]
            paths.append(
                plot_pair_scatter(rows, proxy_key, target_key, metrics, run_dir, config)
            )
    paths.extend(
        [
            plot_timestep_colored(timestep_result, config, run_dir),
            plot_timestep_statistics(timestep_result, run_dir, config),
        ]
    )
    return paths


def discover_plot_artifacts(run_dir, config):
    return [
        artifact_path(path, config)
        for path in sorted(run_dir.glob("*.png"))
        if not path.name.startswith("sample_")
    ]


def main(argv=None):
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parent
    config = build_config(project_root, args)
    run_id, run_dir, report_path = create_run_directory(config)
    report = initial_report(run_id, report_path, config)
    write_json_atomic(report_path, report)

    pipe = None
    try:
        validate_config(config)
        report["run"]["stage"] = "loading_prompts"
        prompts, prompt_source = load_prompts(config)
        populate_prompt_plan(report, prompts, prompt_source, config)
        write_json_atomic(report_path, report)

        report["run"]["stage"] = "loading_dependencies"
        write_json_atomic(report_path, report)
        load_runtime_dependencies()
        report["software"].update(
            {
                "torch": str(torch.__version__),
                "diffusers": package_version("diffusers"),
                "numpy": str(np.__version__),
                "matplotlib": package_version("matplotlib"),
            }
        )

        device = configured_device(config)
        validate_runtime_device(device)
        model_dtype = resolve_torch_dtype(config["torch_dtype"])

        report["run"]["stage"] = "model_loading"
        write_json_atomic(report_path, report)
        log("Loading the local ModularPipeline...")
        pipe = ModularPipeline.from_pretrained(str(config["model_path"]))
        pipe.load_components(
            pretrained_model_name_or_path=str(config["model_path"]),
            torch_dtype=model_dtype,
            local_files_only=True,
        )
        pipe.guider.guidance_scale = config["guidance_scale"]
        if not math.isclose(
            float(pipe.guider.guidance_scale),
            float(config["guidance_scale"]),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise RuntimeError(
                f"Pipeline CFG is {pipe.guider.guidance_scale}; expected {config['guidance_scale']}."
            )
        pipe = pipe.to(device)
        transformer_parameter = next(pipe.transformer.parameters())
        num_conditions = max(1, int(getattr(pipe.guider, "num_conditions", 1)))
        report["generation"]["model"]["configured_device"] = config["device"]
        report["generation"]["model"]["actual_device"] = str(transformer_parameter.device)
        report["generation"]["model"]["configured_torch_dtype"] = config["torch_dtype"]
        report["generation"]["model"]["actual_torch_dtype"] = str(transformer_parameter.dtype)
        update_pipeline_metadata(report, pipe, num_conditions, config)
        write_json_atomic(report_path, report)

        log(
            f"Sampling {len(prompts)} prompts once with CFG={config['guidance_scale']}, "
            f"steps={config['num_inference_steps']}, conditions={num_conditions}."
        )
        run_sampling(pipe, prompts, report, report_path, run_dir, config)
        if report["sampling"]["progress"]["completed"] != len(prompts):
            raise RuntimeError("Sampling did not complete for every selected prompt.")
        if len(report["transitions"]) != report["sampling"]["expected_transition_count"]:
            raise RuntimeError("The final aligned transition-row count is incomplete.")

        report["run"]["stage"] = "analyzing"
        timestep_result = timestep_analysis(report["transitions"], config)
        coefficient_result = coefficient_analysis(
            report["transitions"], timestep_result, config
        )
        proxy_result = proxy_correlation_analysis(report["transitions"], config)
        report["coefficient_fit"] = coefficient_result
        report["proxy_correlation"] = proxy_result
        report["timestep_analysis"] = timestep_result
        write_json_atomic(report_path, report)

        report["run"]["stage"] = "plotting"
        configure_plot_style()
        refresh_progress(report)
        plot_paths = create_all_plots(report, run_dir, config)
        if any(path.parent != run_dir or path.suffix.lower() != ".png" for path in plot_paths):
            raise RuntimeError("Every PNG artifact must be written directly under the run directory.")
        report["artifacts"]["plots"] = [artifact_path(path, config) for path in plot_paths]

        report["status"] = "completed"
        report["run"]["stage"] = "completed"
        report["run"]["completed_at"] = utc_now()
        report["run"]["current_prompt_index"] = None
        report["failure"] = None
        refresh_progress(report)
        write_json_atomic(report_path, report)

        log(f"Completed run: {run_id}")
        log(f"Report: {report_path}")
        log(f"Plots: {len(plot_paths)} PNG files directly under {run_dir}")
    except BaseException as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        report["status"] = "interrupted" if interrupted else "failed"
        failed_stage = report["run"]["stage"]
        report["run"]["completed_at"] = utc_now()
        report["failure"] = {
            "stage": failed_stage,
            "prompt_index": report["run"]["current_prompt_index"],
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        report["run"]["current_prompt_index"] = None
        refresh_progress(report)
        report["artifacts"]["plots"] = discover_plot_artifacts(run_dir, config)
        try:
            write_json_atomic(report_path, report)
        except OSError:
            pass
        raise
    finally:
        pipe = None


if __name__ == "__main__":
    main()
