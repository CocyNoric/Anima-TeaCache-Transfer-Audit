import torch
from diffusers import ModularPipeline
from diffusers.guiders import ClassifierFreeGuidance
from pathlib import Path

# 集中配置模型、生成参数和输出路径。
script_dir = Path(__file__).resolve().parent
CONFIG = {
    "model_path": script_dir / "Anima-Base-v1.0-Diffusers",
    "output_dir": script_dir / "outputs",
    "device": "cuda",
    "torch_dtype": torch.bfloat16,
    "guidance_scale": 4.0,
    "num_inference_steps": 30,
    "seed": 42,
    "width": 864,
    "height": 1536,
    "prompt": (
        r"masterpiece, best quality, score_7, safe,very aesthetic, masterpiece, best quality, ultra-detailed,pale_skin,fair_skin, high contrast,huge filesize,hatsune miku,hiramado miku,kowareta sekai to utaenai miku,project sekai,vocaloid,1girl,absurdly long hair,baby's-breath,backlighting,bare shoulders,basil leaf,blue eyes,blue hair,blue theme,blurry,blurry background,bokeh,bouquet,closed mouth,daisy \(flower\),depth of field,detached sleeves,dot nose,double horizontal stripe,elbow gloves,eyelashes,falling petals,floating,floating hair,floating object,floating window,flower,gloves,gold trim,hair between eyes,hair ornament,hair ribbon,half-closed eyes,happy,head tilt,high collar,holding,holding bouquet,leaf,light particles,lily \(flower\),limited palette,long hair,neck ribbon,official alternate costume,official alternate hairstyle,olive,pale color,pastel colors,petals,ribbon,sidelocks,smile,solo,straight-on,straight hair,striped ribbon,twintails,upper body,very long hair,white flower,white gloves,white petals,white ribbon,white theme,wide sleeves,window,x hair ornament,yellow ribbon,yellow theme,dark,, (masterpiece, best quality, amazing quality, very aesthetic, extremely detailed, very detailed, absurdres, newest, highres, score_9, score_8,score_7,year2025),(anime screenshot:2),official art,Blurry up close,dynamic pose,dynamic angle, masterpiece, best, newest, absurdres, highres, highly detailed, quality, @Nyte Tyde, Motion Trail, Ghosting Effect, No lineart"
    ),
    "negative_prompt": "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration",
}

print("正在初始化 ModularPipeline...")
# 1. 载入管道框架本身，此时底层组件尚未真正加载到运行设备。
pipe = ModularPipeline.from_pretrained(
    CONFIG["model_path"]
)

print("正在载入底层组件权重...")
# 2. 显式加载底层组件，并指定推理精度。
#    Anima 官方通常建议使用 bfloat16 或 float16。
pipe.load_components(
    pretrained_model_name_or_path=str(CONFIG["model_path"]),
    torch_dtype=CONFIG["torch_dtype"],
    local_files_only=True,
)

# 下面这段调试代码用于查看组件构成，默认保持注释状态。
"""
print(pipe.components)

print("text_encoder:", pipe.components.get("text_encoder"))
print("tokenizer:", pipe.components.get("tokenizer"))
print("text_conditioner:", pipe.components.get("text_conditioner"))
print("transformer:", pipe.components.get("transformer"))
print("vae:", pipe.components.get("vae"))
"""

pipe = pipe.to(CONFIG["device"])
print(f"模型已成功加载至 {CONFIG['device']}")

pipe.guider.guidance_scale = CONFIG["guidance_scale"]

print("正在生成图像...")

# 新版流水线返回的是带有 images 列表等字段的结果对象。
output = pipe(
    prompt=CONFIG["prompt"],
    negative_prompt=CONFIG["negative_prompt"],
    num_inference_steps=CONFIG["num_inference_steps"],
    generator=torch.Generator(CONFIG["device"]).manual_seed(CONFIG["seed"]),
    width=CONFIG["width"],
    height=CONFIG["height"],
)

image = output.images[0]

# 创建输出目录。
output_dir = CONFIG["output_dir"]
output_dir.mkdir(parents=True, exist_ok=True)

# 自动寻找下一个未被占用的输出编号，避免覆盖历史结果。
seed = CONFIG["seed"]
index = 1
while (output_dir / f"output_{seed}_{index}.png").exists():
    index += 1

save_path = output_dir / f"output_{seed}_{index}.png"

image.save(save_path)

print(f"图像生成完毕并已保存为 {save_path}")