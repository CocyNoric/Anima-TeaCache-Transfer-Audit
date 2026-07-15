import json
import os
from datetime import datetime, timezone
import torch
import numpy as np
from diffusers import ModularPipeline
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys

# 集中配置模型、提示词、采样、拟合与输出路径。
script_dir = Path(__file__).resolve().parent
CONFIG = {
    "model_path": script_dir / "Anima-Base-v1.0-Diffusers",
    "prompt_path": script_dir / "prompts.txt",
    "output_root": script_dir / "outputs",
    "runs_dir": script_dir / "outputs" / "coefficient",
    "device": "cuda",
    "torch_dtype": torch.bfloat16,
    "prompt_count": 100,
    "num_inference_steps": 30,
    "guidance_scale_with_cfg": 4.0,
    "guidance_scale_without_cfg": 1.0,
    "use_cfg_coeff": True,
    "seed_base": 10000,
    "width": 864,
    "height": 1536,
    "polynomial_degree": 4,
    "negative_prompt": "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration",
    "fit_report_name": "fit_report.json",
    "plot_name": "residual_polynomial_fitting_log.png",
}


local_model_path = CONFIG["model_path"]
output_root = CONFIG["output_root"]
runs_dir = CONFIG["runs_dir"]


def create_run_directory():
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = runs_dir / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = runs_dir / f"{run_id}-{suffix:02d}"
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


def build_generation_metadata(pipe, prompts):
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        components = getattr(pipe, "components", {})
        scheduler = components.get("scheduler") if hasattr(components, "get") else None
    scheduler_config = getattr(scheduler, "config", {}) if scheduler is not None else {}
    return {
        "model": {
            "path": local_model_path.relative_to(script_dir).as_posix(),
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
        "guidance_scale": float(pipe.guider.guidance_scale),
        "width": CONFIG["width"],
        "height": CONFIG["height"],
        "negative_prompt": CONFIG["negative_prompt"],
        "prompts": prompts,
        "seeds": [CONFIG["seed_base"] + index for index in range(len(prompts))],
        "seed_policy": f"{CONFIG['seed_base']} + prompt_index",
    }


print("正在初始化 ModularPipeline...")
pipe = ModularPipeline.from_pretrained(CONFIG["model_path"])
pipe.load_components(torch_dtype=CONFIG["torch_dtype"], local_files_only=True)
pipe = pipe.to(CONFIG["device"])
print("模型已成功加载至 GPU")

# ====================================================================
# [模块 1] 读取本地提示词样本
# 这里只取前 100 条非空提示词，作为拟合所用的采样集合。
# ====================================================================
prompt_file_path = CONFIG["prompt_path"]
if not prompt_file_path.exists():
    raise FileNotFoundError(f"找不到提示词文件: {prompt_file_path.resolve()}")

with open(prompt_file_path, "r", encoding="utf-8") as f:
    prompt_list = [line.strip() for line in f if line.strip()]

prompt_list = prompt_list[:CONFIG["prompt_count"]]
run_id, run_dir = create_run_directory()
fit_curve_report_path = run_dir / CONFIG["fit_report_name"]
residual_plot_path = run_dir / CONFIG["plot_name"]
print(f"成功从 prompts.txt 中加载了 {len(prompt_list)} 条提示词。")

# ====================================================================
# [模块 2] 定位需要观测的层
# - block0.norm1：用于提取 TeaCache 运行时使用的调制后输入
# - block0 / last_block：用于截取 transformer 主干的输入与输出，进而计算残差
# ====================================================================
transformer = pipe.transformer
block0 = transformer.transformer_blocks[0]
last_block = transformer.transformer_blocks[-1]
mod_layer = block0.norm1


# ====================================================================
# [模块 3] 三重 Hook 机制
# 1. 捕获 block0.norm1 的调制后输入
# 2. 捕获 transformer block 堆栈的入口输入
# 3. 捕获 transformer block 堆栈末端输出，并与入口输入相减得到残差
# ====================================================================
class HookState:
    def __init__(self):
        self.mod_inputs = []    # 保存 block0.norm1 的 output[0]
        self.res_outputs = []   # 保存 transformer 主干的残差输出
        self.body_input = None  # 保存 transformer block 堆栈入口输入


hook_state = HookState()


# Hook 1：捕获 TeaCache 运行时用于计算 input_diff 的调制后输入
def mod_hook(module, args, output):
    # norm1 的输出通常为 (norm_hidden_states, gate)
    norm_hidden_states = output[0]
    hook_state.mod_inputs.append(norm_hidden_states.detach().float().cpu())


# Hook 2：捕获 transformer block 堆栈入口处的输入
def body_in_hook(module, args):
    # 这里的 args[0] 对应运行时主干的原始 hidden_states
    hook_state.body_input = args[0].detach().float().cpu()


# Hook 3：捕获 transformer block 堆栈末端输出，并计算主干残差
def body_out_hook(module, args, output):
    hidden_after = output

    # 某些分支可能返回 tuple，这里只取真正的 hidden_states
    if isinstance(hidden_after, tuple):
        hidden_after = hidden_after[0]

    if hook_state.body_input is None:
        raise RuntimeError("body_input is None，说明 block0 pre-hook 没有正常触发")

    # 这里的 residual 对应主干输出减去主干输入
    residual = hidden_after.detach().float().cpu() - hook_state.body_input
    hook_state.res_outputs.append(residual)

    # 及时清空，避免下一次 forward 误用旧输入
    hook_state.body_input = None


handle_in = mod_layer.register_forward_hook(mod_hook)
handle_body_in = block0.register_forward_pre_hook(body_in_hook)
handle_body_out = last_block.register_forward_hook(body_out_hook)

# ====================================================================
# [模块 4] 批量生成样本并统计逐步差异
# 采集两类轨迹：
# - input_diff：相邻 timestep 的调制后输入相对 L1 差异
# - output_diff：相邻 timestep 的主干残差输出相对 L1 差异
# ====================================================================
neg_prompt = CONFIG["negative_prompt"]
num_inference_steps = CONFIG["num_inference_steps"]

# 是否使用带 CFG 的系数采样模式
if CONFIG["use_cfg_coeff"]:
    pipe.guider.guidance_scale = CONFIG["guidance_scale_with_cfg"]
else:
    pipe.guider.guidance_scale = CONFIG["guidance_scale_without_cfg"]

all_input_diffs = []
all_output_diffs = []

print(f"\n>>> 开始进行样本特征采集，请耐心等待...")

for i, current_prompt in enumerate(tqdm(prompt_list, desc="采集进度")):
    # 每个样本开始前清空缓存，避免不同提示词之间串数据
    hook_state.mod_inputs.clear()
    hook_state.res_outputs.clear()
    hook_state.body_input = None

    seed = CONFIG["seed_base"] + i

    _ = pipe(
        prompt=current_prompt,
        negative_prompt=neg_prompt,
        num_inference_steps=num_inference_steps,
        generator=torch.Generator(CONFIG["device"]).manual_seed(seed),
        width=CONFIG["width"],
        height=CONFIG["height"],
    ) # type: ignore

    traj_in = hook_state.mod_inputs
    traj_out = hook_state.res_outputs

    sample_input_diff_trajs = []
    sample_output_diff_trajs = []

    # 当 CFG=1 时，每个 timestep 只对应一条轨迹：
    # [step0, step1, step2, ...]
    if pipe.guider.guidance_scale == 1.0:
        curr_in_diff = []
        curr_out_diff = []

        assert len(traj_in) == num_inference_steps
        assert len(traj_out) == num_inference_steps

        for t in range(1, num_inference_steps):
            prev_in = traj_in[t - 1]
            curr_in = traj_in[t]
            in_diff = (
                torch.abs(prev_in - curr_in).mean()
                / (torch.abs(prev_in).mean() + 1e-8)
            ).item()
            curr_in_diff.append(in_diff)

            prev_out = traj_out[t - 1]
            curr_out = traj_out[t]
            out_diff = (
                torch.abs(prev_out - curr_out).mean()
                / (torch.abs(prev_out).mean() + 1e-8)
            ).item()
            curr_out_diff.append(out_diff)

        sample_input_diff_trajs.append(curr_in_diff)
        sample_output_diff_trajs.append(curr_out_diff)

    else:
        # 当 CFG>1 时，轨迹通常按条件分支交错排列，例如：
        # [cond0, uncond0, cond1, uncond1, ...]
        # 因此这里先按 condition 拆分，再分别计算相邻 timestep 差异，
        # 最后汇总到同一批样本中参与拟合。
        num_conditions = getattr(pipe.guider, "num_conditions", 2)

        assert len(traj_in) == num_inference_steps * num_conditions, (
            f"len(traj_in)={len(traj_in)}, expected={num_inference_steps * num_conditions}"
        )
        assert len(traj_out) == num_inference_steps * num_conditions, (
            f"len(traj_out)={len(traj_out)}, expected={num_inference_steps * num_conditions}"
        )

        for condition_idx in range(num_conditions):
            one_in_traj = traj_in[condition_idx::num_conditions]
            one_out_traj = traj_out[condition_idx::num_conditions]

            assert len(one_in_traj) == num_inference_steps
            assert len(one_out_traj) == num_inference_steps

            curr_in_diff = []
            curr_out_diff = []

            for t in range(1, num_inference_steps):
                prev_in = one_in_traj[t - 1]
                curr_in = one_in_traj[t]
                in_diff = (
                    torch.abs(prev_in - curr_in).mean()
                    / (torch.abs(prev_in).mean() + 1e-8)
                ).item()
                curr_in_diff.append(in_diff)

                prev_out = one_out_traj[t - 1]
                curr_out = one_out_traj[t]
                out_diff = (
                    torch.abs(prev_out - curr_out).mean()
                    / (torch.abs(prev_out).mean() + 1e-8)
                ).item()
                curr_out_diff.append(out_diff)

            sample_input_diff_trajs.append(curr_in_diff)
            sample_output_diff_trajs.append(curr_out_diff)

    all_input_diffs.extend(sample_input_diff_trajs)
    all_output_diffs.extend(sample_output_diff_trajs)

# 样本采集完成后及时移除 Hook，避免影响后续运行
handle_in.remove()
handle_body_in.remove()
handle_body_out.remove()

# ====================================================================
# [模块 5] 拟合 input_diff 到 output_diff 的四次多项式
# 拟合两套系数：
# - coefficients：基于全部展开样本拟合
# - mean_coefficients：基于每个 timestep 的均值曲线拟合
# ====================================================================
print("\n" + "=" * 60)
if len(all_input_diffs) > 0:
    # 跨全部提示词样本求均值，得到长度为 N-1 的平均曲线
    x_avg = np.mean(all_input_diffs, axis=0)
    y_avg = np.mean(all_output_diffs, axis=0)

    # 将所有样本直接拼接，用于全量散点拟合
    x = np.concatenate(all_input_diffs)
    y = np.concatenate(all_output_diffs)

    # 构建四次多项式：X=input_diff，Y=output_diff
    degree = CONFIG["polynomial_degree"]
    mean_coefficients = np.polyfit(x_avg, y_avg, degree)
    coefficients = np.polyfit(x, y, degree)

    print(f"成功采集样本数: {len(all_input_diffs)}")
    print(f"拟合方式: 预测 output_diff = f(input_diff)")
    print(f"\n推荐系数 (Coefficients): \n{coefficients.tolist()}")
    print(f"\n推荐系数 (Mean_Coefficients): \n{mean_coefficients.tolist()}")
    print("\n你可以直接复制这 5 个数字使用。大功告成！")

    fit_steps = list(range(2, num_inference_steps + 1))
    fit_curve_payload = {
        "run_id": run_id,
        "path_base": "outputs",
        "generation": build_generation_metadata(pipe, prompt_list),
        "artifacts": {
            "images": [],
            "plots": [residual_plot_path.relative_to(output_root).as_posix()],
            "reports": [fit_curve_report_path.relative_to(output_root).as_posix()],
        },
        "num_inference_steps": int(num_inference_steps),
        "guidance_scale": float(pipe.guider.guidance_scale),
        "sample_count": int(len(all_input_diffs)),
        "steps": fit_steps,
        "fit_raw_input_rel_l1_avg": [float(value) for value in x_avg],
        "fit_raw_output_rel_l1_avg": [float(value) for value in y_avg],
        "coefficients": [float(value) for value in coefficients],
        "mean_coefficients": [float(value) for value in mean_coefficients],
    }

    # 分别确保 JSON 报告与图像输出目录存在
    fit_curve_report_path.parent.mkdir(parents=True, exist_ok=True)
    residual_plot_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n[FitCurve] step | raw_input_L1(avg) | raw_residual_output_L1(avg)")
    for step, input_value, output_value in zip(fit_steps, x_avg, y_avg):
        print(f"[FitCurve] {step:02d} | {input_value:.8f} | {output_value:.8f}")

    # 构造两条拟合曲线，分别对应全量样本拟合与均值曲线拟合
    rescale_func = np.poly1d(coefficients)
    mean_rescale_func = np.poly1d(mean_coefficients)

    ypred = rescale_func(x)
    mean_ypred = mean_rescale_func(x_avg)

    # 对数坐标下不允许出现 0，因此先做下界裁剪
    eps = 1e-12
    x_plot = np.maximum(x, eps)
    y_plot = np.maximum(y, eps)
    ypred_plot = np.maximum(ypred, eps)

    x_avg_plot = np.maximum(x_avg, eps)
    y_avg_plot = np.maximum(y_avg, eps)
    mean_ypred_plot = np.maximum(mean_ypred, eps)

    plt.clf()
    plt.figure(figsize=(8, 8))

    # 绿色：全量样本散点
    plt.plot(
        np.log(x_plot),
        np.log(y_plot),
        '*',
        label='log residual output diff values',
        color='green'
    )

    # 蓝色：全量样本拟合结果
    plt.plot(
        np.log(x_plot),
        np.log(ypred_plot),
        '.',
        label='log polyfit values',
        color='blue'
    )

    # 橙色：逐 timestep 平均值散点
    plt.plot(
        np.log(x_avg_plot),
        np.log(y_avg_plot),
        'o',
        label='log timestep mean values',
        color='orange'
    )

    # 红色：逐 timestep 平均值拟合结果
    plt.plot(
        np.log(x_avg_plot),
        np.log(mean_ypred_plot),
        '.',
        label='log mean polyfit values',
        color='red'
    )

    plt.xlabel('log input_diff')
    plt.ylabel('log residual_output_diff')
    plt.xlim(-5, 1)
    plt.ylim(-5, 1)
    plt.legend(loc=4)
    plt.title('4th order My Polynomial fitting')
    plt.tight_layout()
    plt.savefig(residual_plot_path)
    write_json_atomic(fit_curve_report_path, fit_curve_payload)
    print(f"\n拟合脚本 raw L1 曲线已保存: {fit_curve_report_path}")

else:
    print("⚠️ 警告：特征采集失败。")

print("=" * 60 + "\n")
