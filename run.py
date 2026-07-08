import torch
from diffusers import ModularPipeline
from diffusers.guiders import ClassifierFreeGuidance
from pathlib import Path

# 脚本目录与本地模型目录配置。
script_dir = Path(__file__).resolve().parent
local_model_path = script_dir / "Anima-Base-v1.0-Diffusers"

print("正在初始化 ModularPipeline...")
# 1. 载入管道框架本身，此时底层组件尚未真正加载到运行设备。
pipe = ModularPipeline.from_pretrained(
    local_model_path
)

print("正在载入底层组件权重...")
# 2. 显式加载底层组件，并指定推理精度。
#    Anima 官方通常建议使用 bfloat16 或 float16。
pipe.load_components(
    torch_dtype=torch.bfloat16,
    local_files_only=True)

# 下面这段调试代码用于查看组件构成，默认保持注释状态。
"""
print(pipe.components)

print("text_encoder:", pipe.components.get("text_encoder"))
print("tokenizer:", pipe.components.get("tokenizer"))
print("text_conditioner:", pipe.components.get("text_conditioner"))
print("transformer:", pipe.components.get("transformer"))
print("vae:", pipe.components.get("vae"))
"""

pipe = pipe.to("cuda")
print("模型已成功加载至 GPU")

# 3. 设置正向提示词与负向提示词，准备执行一次基础生成。
prompt = (
    r"newest, best quality, masterpiece, highres, absurdres, score_7," 
    r"1girl,solo,black short hair with two side up,pink-to-purple gradient eyes,blush,wearing a soft cream-colored apron over a sage green dress,a woven sun hat with a ribbon,holding a watering can,standing among shelves of blooming flowers,gentle peaceful smile,looking slightly down at a potted rose,foreground large out-of-focus hydrangea blooms and fallen petals heavily blurred with soft floral bokeh,middle ground the girl sharply detailed,her apron,flowers,and serene expression crisp,background a sunlit greenhouse with vines hanging from the ceiling dissolved into warm green haze,translucent layered garden vellum,overlapping faded flower and watering can sketches,soft morning sunlight,sage green,cream white,and soft lavender palette,translucent vellum paper collage style. A gentle flower shop girl tends to her blooming treasures,her two-side-up black hair peeking from under her sun hat. The blurred hydrangeas in front create a lush depth,while her sharp figure radiates quiet kindness,and the greenhouse fades into a sunlit dream. Layered vellum and floral sketches craft a serene,wholesome,and enchantingly peaceful atmosphere" 
    )
neg_prompt = (
    r"worst quality, low quality, score_1, score_2, score_3, "
    r"blurry, jpeg artifacts, sepia, bad anatomy, bad proportions, multiple fingers, "
    r"extra leg, third leg"
)

pipe.guider.guidance_scale = 4.5

print("正在生成图像...")

# 新版流水线返回的是带有 images 列表等字段的结果对象。
output = pipe(
    prompt=prompt,
    negative_prompt=neg_prompt,
    num_inference_steps=30,
    generator=torch.Generator("cuda").manual_seed(12123),
    width=864,
    height=1536
)

image = output.images[0]

# 创建输出目录。
output_dir = Path("./output")
output_dir.mkdir(parents=True, exist_ok=True)

# 自动寻找下一个未被占用的输出编号，避免覆盖历史结果。
index = 1
while (output_dir / f"output_{index}.png").exists():
    index += 1

save_path = output_dir / f"output_{index}.png"

image.save(save_path)

print(f"图像生成完毕并已保存为 {save_path}")