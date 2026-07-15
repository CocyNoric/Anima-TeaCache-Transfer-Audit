import json
import math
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


# ====================================================================
# [配置区] 路径、推理参数、信号分组与绘图展示名称
# 这个脚本用于分析 TeaCache proxy 信号与 target 信号之间的相关性。
# ====================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "Anima-Base-v1.0-Diffusers"
PROMPT_PATH = PROJECT_ROOT / "prompts.txt"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
RUNS_DIR = OUTPUT_ROOT / "analyze_teacache_proxy_correlation"

CONFIG = {
    "prompt_count": 100,
    "num_inference_steps": 30,
    "guidance_scale": 4.0,
    "width": 864,
    "height": 1536,
    "seed_base": 10000,
    "poly_degree": 4,
    "log_eps": 1e-12,
    "torch_dtype": torch.bfloat16,
    "device": "cuda",
}

NEGATIVE_PROMPT = "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration"

# 作为 proxy 的候选信号。
PROXY_KEYS = [
    "raw_noisy_latent",
    "patch_noisy_token",
    "raw_timestep",
    "temb",
    "embedded_timestep",
    "text_embedding",
    "time_embedding_modulated_noisy_input",
]

# 作为目标拟合对象的信号。
TARGET_KEYS = [
    "model_output",
    "model_output_residual",
]

# 统一的信号全集，便于采集与统计时复用。
SIGNAL_KEYS = TARGET_KEYS + PROXY_KEYS

# 图表与终端输出中使用的人类可读名称。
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

# 不同 target 在图中使用的主色。
TARGET_COLORS = {
    "model_output": "#1f77b4",
    "model_output_residual": "#17becf",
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
    (run_dir / "scatter").mkdir()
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
    seeds = [CONFIG["seed_base"] + index for index in range(len(prompts))]
    return {
        "model": {
            "path": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "pipeline_class": type(pipe).__name__,
            "transformer_class": type(pipe.transformer).__name__,
            "device": CONFIG["device"],
            "torch_dtype": str(CONFIG["torch_dtype"]),
        },
        "scheduler": {
            "class_name": type(scheduler).__name__ if scheduler is not None else None,
            "config": json_compatible(dict(scheduler_config)),
        },
        "num_inference_steps": CONFIG["num_inference_steps"],
        "guidance_scale": CONFIG["guidance_scale"],
        "width": CONFIG["width"],
        "height": CONFIG["height"],
        "negative_prompt": NEGATIVE_PROMPT,
        "prompts": prompts,
        "seeds": seeds,
        "seed_policy": f"{CONFIG['seed_base']} + prompt_index",
    }


def read_prompts():
    """读取提示词文件，并截取配置中指定数量的样本。"""
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(f"找不到提示词文件: {PROMPT_PATH}")
    prompts = [line.strip() for line in PROMPT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return prompts[: CONFIG["prompt_count"]]


def tensor_snapshot(value):
    """把任意候选张量转换为脱离计算图的 CPU float 快照。"""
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
# [数值工具] 统一处理相对 L1、排序相关性与多项式拟合
# 这些函数只负责数值分析，不涉及模型调用。
# ====================================================================
def rel_l1(current, previous):
    """计算当前值相对上一时刻的相对 L1 差异。"""
    if current is None or previous is None:
        return None
    return float(((current - previous).abs().mean() / (previous.abs().mean() + 1e-8)).item())


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = rank
        i = j
    return ranks


def pearson_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x, y):
    if len(x) < 2:
        return None
    return pearson_corr(rankdata(x), rankdata(y))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0:
        return None
    return float(1.0 - ss_res / ss_tot)


def safe_polyfit(x, y, degree):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) <= degree or len(np.unique(x)) <= degree:
        return None, None, None
    try:
        coefficients = np.polyfit(x, y, degree)
        y_pred = np.poly1d(coefficients)(x)
        return coefficients, y_pred, r2_score(y, y_pred)
    except np.linalg.LinAlgError:
        return None, None, None


def safe_log_polyfit(x, y, degree, eps):
    x = np.log(np.maximum(np.asarray(x, dtype=np.float64), eps))
    y = np.log(np.maximum(np.asarray(y, dtype=np.float64), eps))
    return safe_polyfit(x, y, degree)


class CorrelationCollector:
    """通过 hook 采集 proxy 与 target 信号的逐步相对 L1 差异。"""
    def __init__(self, num_steps, num_conditions):
        self.num_steps = int(num_steps)
        self.num_conditions = max(1, int(num_conditions))
        self.handles = []
        self.reset_sample()

    def reset_sample(self):
        self.call_index = 0
        self.current_block_stack_input = None
        self.current_values = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}
        self.previous_values = {key: [None] * self.num_conditions for key in SIGNAL_KEYS}
        self.diffs = {key: [[] for _ in range(self.num_conditions)] for key in SIGNAL_KEYS}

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

    @property
    def condition_index(self):
        return self.call_index % self.num_conditions

    def set_current(self, key, value):
        current = tensor_snapshot(value)
        if current is None:
            return
        self.current_values[key][self.condition_index] = current

    def finalize_current(self):
        condition_index = self.condition_index
        for key in SIGNAL_KEYS:
            current = self.current_values[key][condition_index]
            previous = self.previous_values[key][condition_index]
            diff = rel_l1(current, previous)
            if diff is not None and math.isfinite(diff):
                self.diffs[key][condition_index].append(diff)
            self.previous_values[key][condition_index] = current
            self.current_values[key][condition_index] = None
        self.call_index += 1

    def transformer_pre_hook(self, module, args, kwargs):
        del module
        self.current_block_stack_input = None
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        encoder_hidden_states = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
        text_context = encoder_hidden_states[0] if isinstance(encoder_hidden_states, tuple) else encoder_hidden_states
        self.set_current("raw_noisy_latent", hidden_states)
        self.set_current("raw_timestep", timestep)
        self.set_current("text_embedding", text_context)

    def patch_embed_forward_hook(self, module, args, output):
        del module, args
        patch_tokens = output.flatten(1, 3) if torch.is_tensor(output) and output.ndim == 5 else output
        self.set_current("patch_noisy_token", patch_tokens)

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
        self.set_current("model_output_residual", block_stack_output - self.current_block_stack_input)
        self.current_block_stack_input = None

    def block0_norm1_pre_hook(self, module, args, kwargs):
        del module
        embedded_timestep = kwargs.get("embedded_timestep", args[1] if len(args) > 1 else None)
        temb = kwargs.get("temb", args[2] if len(args) > 2 else None)
        self.set_current("embedded_timestep", embedded_timestep)
        self.set_current("temb", temb)

    def block0_norm1_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        modulated_noisy_input = output[0] if isinstance(output, tuple) else output
        self.set_current("time_embedding_modulated_noisy_input", modulated_noisy_input)

    def transformer_forward_hook(self, module, args, kwargs, output):
        del module, args, kwargs
        model_output = output.sample if hasattr(output, "sample") else output[0] if isinstance(output, tuple) else output
        self.set_current("model_output", model_output)
        self.finalize_current()


# ====================================================================
# [采集与分析] 运行模型、汇总差异，并计算 proxy 到 target 的相关指标
# 这一层负责把 hook 采集结果变成可比较的统计结果。
# ====================================================================
def flatten_condition_diffs(diffs, key):
    """把多 condition 的差异列表压平成单个一维序列。"""
    values = []
    for condition_values in diffs[key]:
        values.extend(condition_values)
    return values


def collect_all_diffs(pipe, prompts):
    num_conditions = getattr(pipe.guider, "num_conditions", 1)
    collector = CorrelationCollector(CONFIG["num_inference_steps"], num_conditions)
    collector.install(pipe.transformer)

    all_diffs = {key: [] for key in SIGNAL_KEYS}
    per_prompt_lengths = []

    for prompt_index, prompt in enumerate(tqdm(prompts, desc="采集 proxy/target 差异")):
        collector.reset_sample()
        seed = CONFIG["seed_base"] + prompt_index
        with torch.inference_mode():
            _ = pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=CONFIG["num_inference_steps"],
                generator=torch.Generator(CONFIG["device"]).manual_seed(seed),
                width=CONFIG["width"],
                height=CONFIG["height"],
            )

        prompt_lengths = {}
        for key in SIGNAL_KEYS:
            values = flatten_condition_diffs(collector.diffs, key)
            all_diffs[key].extend(values)
            prompt_lengths[key] = len(values)
        per_prompt_lengths.append(prompt_lengths)

    collector.remove()
    return all_diffs, per_prompt_lengths, num_conditions


def analyze_pair(x, y, degree, eps):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[finite]
    y = y[finite]

    coefficients, y_pred, poly_r2 = safe_polyfit(x, y, degree)
    log_coefficients, log_y_pred, log_poly_r2 = safe_log_polyfit(x, y, degree, eps)

    return {
        "sample_count": int(len(x)),
        "pearson": pearson_corr(x, y),
        "spearman": spearman_corr(x, y),
        "poly_degree": int(degree),
        "poly_r2": poly_r2,
        "poly_coefficients": coefficients.tolist() if coefficients is not None else None,
        "log_poly_r2": log_poly_r2,
        "log_poly_coefficients": log_coefficients.tolist() if log_coefficients is not None else None,
    }


def analyze_all_pairs(all_diffs):
    results = {}
    for target_key in TARGET_KEYS:
        target_results = {}
        y = all_diffs[target_key]
        for proxy_key in PROXY_KEYS:
            target_results[proxy_key] = analyze_pair(
                all_diffs[proxy_key],
                y,
                CONFIG["poly_degree"],
                CONFIG["log_eps"],
            )
        results[target_key] = target_results
    return results


def best_proxy_rows(results):
    rows = []
    for target_key, target_results in results.items():
        for proxy_key, metrics in target_results.items():
            rows.append(
                {
                    "target": target_key,
                    "proxy": proxy_key,
                    "sample_count": metrics["sample_count"],
                    "pearson": metrics["pearson"],
                    "spearman": metrics["spearman"],
                    "poly_r2": metrics["poly_r2"],
                    "log_poly_r2": metrics["log_poly_r2"],
                }
            )
    return sorted(rows, key=lambda row: row["log_poly_r2"] if row["log_poly_r2"] is not None else -999.0, reverse=True)


# ====================================================================
# [报告与绘图] 输出 JSON 汇总、散点拟合图与排名柱状图
# 这里只整理注释，不改图表标题、标签或文件命名。
# ====================================================================
def save_summary_report(
    pipe,
    run_id,
    run_dir,
    prompts,
    all_diffs,
    results,
    per_prompt_lengths,
    num_conditions,
    ranking_path,
    pair_plot_paths,
):
    """保存完整的相关性分析摘要报告。"""
    report_path = run_dir / "proxy_correlation_summary.json"
    payload = {
        "run_id": run_id,
        "path_base": "outputs",
        "generation": build_generation_metadata(pipe, prompts),
        "artifacts": {
            "images": [],
            "plots": [artifact_path(ranking_path)] + [artifact_path(path) for path in pair_plot_paths],
            "reports": [artifact_path(report_path)],
        },
        "config": {
            key: str(value) if key == "torch_dtype" else value for key, value in CONFIG.items()
        },
        "prompt_count": len(prompts),
        "num_conditions": int(num_conditions),
        "signal_keys": SIGNAL_KEYS,
        "proxy_keys": PROXY_KEYS,
        "target_keys": TARGET_KEYS,
        "per_signal_sample_counts": {key: len(values) for key, values in all_diffs.items()},
        "per_prompt_lengths": per_prompt_lengths,
        "results": results,
        "best_by_log_poly_r2": best_proxy_rows(results),
    }
    write_json_atomic(report_path, payload)
    return report_path


def format_metric(value):
    if value is None:
        return "None"
    return f"{value:.4f}"


def print_summary(results):
    """按 target 分组打印 proxy 相关性汇总表。"""
    print("\n" + "=" * 96)
    print("TeaCache proxy correlation summary")
    print("=" * 96)
    for target_key in TARGET_KEYS:
        print(f"\nTarget: {DISPLAY_NAMES[target_key]} ({target_key})")
        print(f"{'proxy':42s} {'n':>7s} {'pearson':>9s} {'spearman':>9s} {'polyR2':>9s} {'logPolyR2':>10s}")
        sorted_items = sorted(
            results[target_key].items(),
            key=lambda item: item[1]["log_poly_r2"] if item[1]["log_poly_r2"] is not None else -999.0,
            reverse=True,
        )
        for proxy_key, metrics in sorted_items:
            print(
                f"{DISPLAY_NAMES[proxy_key]:42s} "
                f"{metrics['sample_count']:7d} "
                f"{format_metric(metrics['pearson']):>9s} "
                f"{format_metric(metrics['spearman']):>9s} "
                f"{format_metric(metrics['poly_r2']):>9s} "
                f"{format_metric(metrics['log_poly_r2']):>10s}"
            )
    print("=" * 96 + "\n")


def fit_line_for_plot(x, coefficients, eps):
    x = np.asarray(x, dtype=np.float64)
    if coefficients is None or len(x) == 0:
        return None, None
    log_x_min = float(np.min(np.log(np.maximum(x, eps))))
    log_x_max = float(np.max(np.log(np.maximum(x, eps))))
    x_line_log = np.linspace(log_x_min, log_x_max, 200)
    y_line_log = np.poly1d(coefficients)(x_line_log)
    return x_line_log, y_line_log


def save_pair_plot(proxy_key, target_key, all_diffs, metrics, scatter_dir):
    x = np.asarray(all_diffs[proxy_key], dtype=np.float64)
    y = np.asarray(all_diffs[target_key], dtype=np.float64)
    eps = CONFIG["log_eps"]
    finite = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[finite]
    y = y[finite]
    if len(x) == 0:
        return None

    log_x = np.log(np.maximum(x, eps))
    log_y = np.log(np.maximum(y, eps))
    x_line_log, y_line_log = fit_line_for_plot(x, metrics["log_poly_coefficients"], eps)

    plot_path = scatter_dir / f"{target_key}_vs_{proxy_key}.png"
    plt.clf()
    plt.figure(figsize=(7.5, 7.0))
    plt.scatter(log_x, log_y, s=9, alpha=0.24, color="#2ca02c", label="samples")
    if x_line_log is not None:
        plt.plot(x_line_log, y_line_log, linewidth=2.4, color=TARGET_COLORS[target_key], label="4th-order fit")

    plt.xlabel(f"log {DISPLAY_NAMES[proxy_key]} rel L1")
    plt.ylabel(f"log {DISPLAY_NAMES[target_key]} rel L1")
    plt.title(
        f"{DISPLAY_NAMES[target_key]} vs {DISPLAY_NAMES[proxy_key]}\n"
        f"Spearman={format_metric(metrics['spearman'])}, log-poly R²={format_metric(metrics['log_poly_r2'])}"
    )
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180)
    plt.close()
    return plot_path


def save_all_pair_plots(all_diffs, results, scatter_dir):
    plot_paths = []
    for target_key in TARGET_KEYS:
        for proxy_key in PROXY_KEYS:
            path = save_pair_plot(
                proxy_key,
                target_key,
                all_diffs,
                results[target_key][proxy_key],
                scatter_dir,
            )
            if path is not None:
                plot_paths.append(path)
    return plot_paths


def save_ranking_bar_chart(results, run_dir):
    rows = best_proxy_rows(results)
    plot_path = run_dir / "proxy_correlation_ranking.png"
    labels = [f"{DISPLAY_NAMES[row['proxy']]}\n→ {DISPLAY_NAMES[row['target']]}" for row in rows]
    values = [row["log_poly_r2"] if row["log_poly_r2"] is not None else 0.0 for row in rows]
    colors = [TARGET_COLORS[row["target"]] for row in rows]

    plt.clf()
    plt.figure(figsize=(11, 7))
    positions = np.arange(len(rows))
    plt.bar(positions, values, color=colors, alpha=0.82)
    plt.xticks(positions, labels, rotation=45, ha="right", fontsize=8)
    plt.ylabel("log-space 4th-order polynomial R²")
    plt.title("TeaCache proxy correlation ranking")
    plt.ylim(min(0.0, min(values) - 0.05 if values else 0.0), max(0.05, max(values) + 0.05 if values else 0.05))
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180)
    plt.close()
    return plot_path


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("当前脚本需要可用的 CUDA 设备。")

    run_id, run_dir = create_run_directory()
    prompts = read_prompts()
    print(f"成功从 prompts.txt 加载 {len(prompts)} 条 prompt。")

    print("正在初始化 ModularPipeline...")
    pipe = ModularPipeline.from_pretrained(str(MODEL_PATH))
    pipe.load_components(torch_dtype=CONFIG["torch_dtype"], local_files_only=True)
    pipe.guider.guidance_scale = CONFIG["guidance_scale"]
    pipe = pipe.to(CONFIG["device"])
    print("模型已成功加载至 GPU")
    print(
        "当前配置: "
        f"prompts={len(prompts)}, "
        f"steps={CONFIG['num_inference_steps']}, "
        f"guidance_scale={CONFIG['guidance_scale']}, "
        f"size={CONFIG['width']}x{CONFIG['height']}"
    )

    all_diffs, per_prompt_lengths, num_conditions = collect_all_diffs(pipe, prompts)
    results = analyze_all_pairs(all_diffs)
    print_summary(results)

    ranking_path = save_ranking_bar_chart(results, run_dir)
    pair_plot_paths = save_all_pair_plots(all_diffs, results, run_dir / "scatter")
    report_path = save_summary_report(
        pipe,
        run_id,
        run_dir,
        prompts,
        all_diffs,
        results,
        per_prompt_lengths,
        num_conditions,
        ranking_path,
        pair_plot_paths,
    )

    print(f"相关性 JSON 已保存: {report_path}")
    print(f"proxy 排名图已保存: {ranking_path}")
    print(f"散点拟合图数量: {len(pair_plot_paths)}")
    print(f"散点拟合图目录: {run_dir / 'scatter'}")


if __name__ == "__main__":
    main()
