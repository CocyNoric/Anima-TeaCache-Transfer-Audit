from typing import Any, Dict, Optional, Tuple, Union
from diffusers import DiffusionPipeline
from diffusers.models import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, is_torch_version, logging, scale_lora_layers, unscale_lora_layers
import torch
import numpy as np

# 获取 Diffusers 的标准日志记录器，以便与库本身的日志风格保持一致
logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def teacache_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict: bool = True,
        controlnet_blocks_repeat: bool = False,
    ) -> Union[torch.FloatTensor, Transformer2DModelOutput]:
        """
        [`FluxTransformer2DModel`] 的前向传播方法。此方法加入了 TeaCache 缓存加速判断机制。

        参数:
            hidden_states (`torch.FloatTensor`，形状为 `(batch size, channel, height, width)`):
                输入的图像潜空间特征（Latent Hidden States）。
            encoder_hidden_states (`torch.FloatTensor`，形状为 `(batch size, sequence_len, embed_dims)`):
                输入的文本条件特征嵌入（由 Prompt 编码得到的向量）。
            pooled_projections (`torch.FloatTensor`，形状为 `(batch_size, projection_dim)`):
                输入的池化条件特征嵌入（结合全局信息的投影向量）。
            timestep (`torch.LongTensor`):
                当前去噪步骤的时间步长。
            img_ids (`torch.Tensor`):
                图像序列的二维坐标/位置编码 ID，用于指示图像特征在平面中的空间位置。
            txt_ids (`torch.Tensor`):
                文本序列的位置编码 ID，用于指示文本词元在句子中的位置顺序。
            guidance (`torch.Tensor`):
                引导系数/分类器自由引导（CFG）的调节比例，用于放大或缩小文本提示词的控制强度。
            joint_attention_kwargs (`dict`, *可选*):
                传递给注意力处理器的额外关键字参数字典（如 lora 缩放系数等，定义在 `self.processor`，详见 diffusers.models.attention_processor）。
            controlnet_block_samples (`list` of `torch.Tensor`, *可选*):
                由 ControlNet 产生的控制信号，将被作为残差直接叠加到双流 Transformer 块的输出中。
            controlnet_single_block_samples (`list` of `torch.Tensor`, *可选*):
                由 ControlNet 产生的控制信号，将被作为残差直接叠加到单流 Transformer 块的图像特征输出中。
            return_dict (`bool`, *可选*, 默认为 `True`):
                决定返回值格式，若为 True 则返回 [`~models.transformer_2d.Transformer2DModelOutput`] 对象，若为 False 则返回普通元组。
            controlnet_blocks_repeat (`bool`, *可选*, 默认为 `False`):
                对于某些 ControlNet 实现（如 XLabs ControlNet），当控制信号数量少于模型块数量时，是否循环重复使用残差样本。

        返回:
            若 `return_dict` 为 True，返回 [`~models.transformer_2d.Transformer2DModelOutput`] 对象，
            否则返回一个元组，其中第一个元素为最终输出的样本张量。
        """
        # 1. 解析 joint_attention_kwargs 字典中的 LoRA 缩放因子
        if joint_attention_kwargs is not None:
            joint_attention_kwargs = joint_attention_kwargs.copy()
            lora_scale = joint_attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        # 2. 如果开启了 PEFT 后端（如 Huggingface PEFT 库封装），则对所有 LoRA 层设置其 scale 因子进行加权
        if USE_PEFT_BACKEND:
            # 通过为每个 PEFT 层设置 `lora_scale` 参数，对 LoRA 层进行加权
            scale_lora_layers(self, lora_scale)
        else:
            # 否则，如果是传统的手动 LoRA 处理方式，若检测到传入了 scale，给出警告表示其不可用
            if joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )

        # 3. 将输入的图像潜空间隐藏状态投影到 Transformer 的隐空间嵌入维度中
        hidden_states = self.x_embedder(hidden_states)

        # 4. 对时间步 timestep 进行必要的数据类型转换，并乘以 1000（FLUX 系列模型位置与时间编码器的常用标度）
        timestep = timestep.to(hidden_states.dtype) * 1000
        # 如果存在引导张量，也以相同的方式转换为对应的数据类型并乘以 1000
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        else:
            guidance = None

        # 5. 生成综合的时间和文本编码向量 temb，作为各 Transformer 块的调制输入
        temb = (
            self.time_text_embed(timestep, pooled_projections)
            if guidance is None
            else self.time_text_embed(timestep, guidance, pooled_projections)
        )
        # 将文本编码器输出的特征通过 context 映射层投射至上下文嵌入空间中，便于后续跨模态交互
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        # 6. 兼容性检查：如果 txt_ids 或 img_ids 是三维张量，则发出警告并降为二维（移除 batch 维度），因为三维输入已被废弃
        if txt_ids.ndim == 3:
            logger.warning(
                "Passing `txt_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            logger.warning(
                "Passing `img_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            img_ids = img_ids[0]

        # 7. 拼接文本和图像位置 ID，通过 pos_embed 生成对应的旋转位置编码 RoPE
        ids = torch.cat((txt_ids, img_ids), dim=0)
        image_rotary_emb = self.pos_embed(ids)

        # 8. 如果参数中传入了 IP-Adapter 图像嵌入，将其输入至对应的映射层，并在参数字典中更新为 ip_hidden_states
        if joint_attention_kwargs is not None and "ip_adapter_image_embeds" in joint_attention_kwargs:
            ip_adapter_image_embeds = joint_attention_kwargs.pop("ip_adapter_image_embeds")
            ip_hidden_states = self.encoder_hid_proj(ip_adapter_image_embeds)
            joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})

        # 9. TeaCache 加速判断阶段：计算特征相对变化量，评估是否可以跳过本次去噪计算
        # 如果启用了 TeaCache 加速机制，则通过计算当前步骤与上一步骤输入特征的变化量，
        # 来决定是否可以复用上一步计算得到的模型残差（Residual），从而跳过当前步骤中复杂的 Transformer 计算。
        if self.enable_teacache:
            inp = hidden_states.clone()
            temb_ = temb.clone()
            # 获取第一个 Transformer 块 of transformer_blocks 的归一化与调制输出，用作表征当前步骤输入特征的代表
            modulated_inp, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.transformer_blocks[0].norm1(inp, emb=temb_)
            # 第一步（cnt 为 0）和最后一步必须进行完整的前向计算，以确保图像生成的起点和终点质量
            if self.cnt == 0 or self.cnt == self.num_steps-1:
                should_calc = True
                self.accumulated_rel_l1_distance = 0
            else: 
                # 使用多项式拟合参数来重新缩放 L1 距离，使其在各步骤中具有一致的评估标准
                coefficients = [4.98651651e+02, -2.83781631e+02,  5.58554382e+01, -3.82021401e+00, 2.64230861e-01]
                rescale_func = np.poly1d(coefficients)
                # 计算当前步骤输入特征与上一步骤输入特征的相对 L1 距离，并累加到总变化量中
                current_rel_l1 = ((modulated_inp - self.previous_modulated_input).abs().mean() / self.previous_modulated_input.abs().mean()).cpu().item()
                self.accumulated_rel_l1_distance += rescale_func(current_rel_l1)
                # 如果累积的变化量（相对 L1 距离）低于设定的阈值，则认为当前步骤的特征变化极小，可以跳过计算并直接复用旧的残差
                if self.accumulated_rel_l1_distance < self.rel_l1_thresh:
                    should_calc = False
                else:
                    # 变化量超出阈值，必须进行完整的 Transformer 计算，并重置累积距离
                    should_calc = True
                    self.accumulated_rel_l1_distance = 0
            # 保存当前调制后的输入，供下一步计算相对距离时使用
            self.previous_modulated_input = modulated_inp 
            # 更新当前执行的推理步骤计数器
            self.cnt += 1 
            # 如果达到总推理步数，则重置计数器，准备下一次图像生成
            if self.cnt == self.num_steps:
                self.cnt = 0           
        
        # 10. 执行计算阶段：复用残差或重新计算特征
        if self.enable_teacache:
            if not should_calc:
                # 如果满足跳过计算的条件，直接复用上一步计算并保存的残差 previous_residual，避免耗时的神经网络前向传播
                hidden_states += self.previous_residual
            else:
                # 否则，克隆一份当前的隐藏状态，用于之后计算本次前向传播所产生的残差
                ori_hidden_states = hidden_states.clone()
                # 依次通过双流 Transformer 块 (transformer_blocks)
                for index_block, block in enumerate(self.transformer_blocks):
                    # 如果启用了梯度检查点且当前处于梯度模式，则使用 checkpoint 机制来节省显存
                    if torch.is_grad_enabled() and self.gradient_checkpointing:

                        def create_custom_forward(module, return_dict=None):
                            def custom_forward(*inputs):
                                if return_dict is not None:
                                    return module(*inputs, return_dict=return_dict)
                                else:
                                    return module(*inputs)

                            return custom_forward

                        ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                        encoder_hidden_states, hidden_states = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            hidden_states,
                            encoder_hidden_states,
                            temb,
                            image_rotary_emb,
                            **ckpt_kwargs,
                        )

                    else:
                        encoder_hidden_states, hidden_states = block(
                            hidden_states=hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            temb=temb,
                            image_rotary_emb=image_rotary_emb,
                            joint_attention_kwargs=joint_attention_kwargs,
                        )

                    # ControlNet 注入双流块的残差（控制信号）
                    if controlnet_block_samples is not None:
                        interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
                        interval_control = int(np.ceil(interval_control))
                        # 针对 XLabs ControlNet 块的特殊处理，如果设置了 blocks_repeat，则按模长重复应用残差样本
                        if controlnet_blocks_repeat:
                            hidden_states = (
                                hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
                            )
                        else:
                            hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]
                # 将文本编码器的隐藏状态与图像的隐藏状态在序列长度（dim=1）维度上进行拼接，以输入后续的单流块
                hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

                # 依次通过单流 Transformer 块 (single_transformer_blocks)
                for index_block, block in enumerate(self.single_transformer_blocks):
                    # 如果启用了梯度检查点且当前处于梯度模式，则使用 checkpoint 机制来节省显存
                    if torch.is_grad_enabled() and self.gradient_checkpointing:

                        def create_custom_forward(module, return_dict=None):
                            def custom_forward(*inputs):
                                if return_dict is not None:
                                    return module(*inputs, return_dict=return_dict)
                                else:
                                    return module(*inputs)

                            return custom_forward

                        ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                        hidden_states = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            hidden_states,
                            temb,
                            image_rotary_emb,
                            **ckpt_kwargs,
                        )

                    else:
                        hidden_states = block(
                            hidden_states=hidden_states,
                            temb=temb,
                            image_rotary_emb=image_rotary_emb,
                            joint_attention_kwargs=joint_attention_kwargs,
                        )

                    # ControlNet 注入单流块的残差（控制信号）
                    if controlnet_single_block_samples is not None:
                        interval_control = len(self.single_transformer_blocks) / len(controlnet_single_block_samples)
                        interval_control = int(np.ceil(interval_control))
                        hidden_states[:, encoder_hidden_states.shape[1] :, ...] = (
                            hidden_states[:, encoder_hidden_states.shape[1] :, ...]
                            + controlnet_single_block_samples[index_block // interval_control]
                        )

                # 分离出图像部分的隐藏状态
                hidden_states = hidden_states[:, encoder_hidden_states.shape[1] :, ...]
                # 计算并保存当前完整计算所产生的残差（计算完毕后的特征与原始特征之差），用于后续步骤复用
                self.previous_residual = hidden_states - ori_hidden_states
        else:
            # 不启用 TeaCache 加速时，执行完整且标准的 FLUX Transformer 前向传播过程
            
            # 依次通过双流 Transformer 块 (transformer_blocks)
            for index_block, block in enumerate(self.transformer_blocks):
                if torch.is_grad_enabled() and self.gradient_checkpointing:

                    def create_custom_forward(module, return_dict=None):
                        def custom_forward(*inputs):
                            if return_dict is not None:
                                return module(*inputs, return_dict=return_dict)
                            else:
                                return module(*inputs)

                        return custom_forward

                    ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                    encoder_hidden_states, hidden_states = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        hidden_states,
                        encoder_hidden_states,
                        temb,
                        image_rotary_emb,
                        **ckpt_kwargs,
                    )

                else:
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=temb,
                        image_rotary_emb=image_rotary_emb,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )

                # ControlNet 注入双流块的残差（控制信号）
                if controlnet_block_samples is not None:
                    interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
                    interval_control = int(np.ceil(interval_control))
                    # 针对 XLabs ControlNet 块的特殊处理，如果设置了 blocks_repeat，则按模长重复应用残差样本
                    if controlnet_blocks_repeat:
                        hidden_states = (
                            hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
                        )
                    else:
                        hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]
            
            # 将文本编码器的隐藏状态与图像的隐藏状态在序列长度（dim=1）维度上进行拼接，以输入后续的单流块
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

            # 依次通过单流 Transformer 块 (single_transformer_blocks)
            for index_block, block in enumerate(self.single_transformer_blocks):
                if torch.is_grad_enabled() and self.gradient_checkpointing:

                    def create_custom_forward(module, return_dict=None):
                        def custom_forward(*inputs):
                            if return_dict is not None:
                                return module(*inputs, return_dict=return_dict)
                            else:
                                return module(*inputs)

                        return custom_forward

                    ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                    hidden_states = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        hidden_states,
                        temb,
                        image_rotary_emb,
                        **ckpt_kwargs,
                    )

                else:
                    hidden_states = block(
                        hidden_states=hidden_states,
                        temb=temb,
                        image_rotary_emb=image_rotary_emb,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )

                # ControlNet 注入单流块的残差（控制信号）
                if controlnet_single_block_samples is not None:
                    interval_control = len(self.single_transformer_blocks) / len(controlnet_single_block_samples)
                    interval_control = int(np.ceil(interval_control))
                    hidden_states[:, encoder_hidden_states.shape[1] :, ...] = (
                        hidden_states[:, encoder_hidden_states.shape[1] :, ...]
                        + controlnet_single_block_samples[index_block // interval_control]
                    )

            # 分离出图像部分的隐藏状态
            hidden_states = hidden_states[:, encoder_hidden_states.shape[1] :, ...]

        # 11. 最终后处理与投影输出
        # 对最终的隐藏状态进行归一化和线性投影输出
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)

        # 12. 后处理：PEFT 缩放复原
        if USE_PEFT_BACKEND:
            # 在前向传播结束后，还原/移除每个 PEFT 层的 `lora_scale` 缩放，避免影响其他操作
            unscale_lora_layers(self, lora_scale)

        # 13. 返回计算得到的输出结果
        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)


# 动态替换/打补丁 (Monkey Patch) FluxTransformer2DModel 的 forward 方法为 teacache_forward
FluxTransformer2DModel.forward = teacache_forward

# 设置推理与生成参数
num_inference_steps = 28  # 去噪推理步数
seed = 42                 # 随机数种子，用于固定生成结果
prompt = "An image of a squirrel in Picasso style"  # 提示词：毕加索风格 of 松鼠图片

# 从 Hugging Face 加载 FLUX.1-dev 预训练管道，并指定使用 float16 半精度以节省显存
pipeline = DiffusionPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.float16)
pipeline.enable_model_cpu_offload()  # 通过将模型在推理间隙移至 CPU 内存来节省显存。如果显存非常充足，可注释此行以提高速度

# 初始化并配置 TeaCache 相关的核心参数以加速图像生成
pipeline.transformer.__class__.enable_teacache = True  # 启用 TeaCache 加速
pipeline.transformer.__class__.cnt = 0                  # 初始化当前推理步数计数器
pipeline.transformer.__class__.num_steps = num_inference_steps  # 配置总推理步数
pipeline.transformer.__class__.rel_l1_thresh = 0.6      # 相对 L1 距离阈值。值越大加速越明显，但可能会轻微影响图像细节质量。
# 阈值对应加速倍数参考：0.25 对应约 1.5x 加速，0.4 对应约 1.8x 加速，0.6 对应约 2.0x 加速，0.8 对应约 2.25x 加速
pipeline.transformer.__class__.accumulated_rel_l1_distance = 0  # 初始化累积的相对 L1 变化距离
pipeline.transformer.__class__.previous_modulated_input = None   # 初始化上一步骤的调制输入特征缓存
pipeline.transformer.__class__.previous_residual = None          # 初始化上一步骤的模型残差缓存

# 将模型流水线部署至 GPU 设备进行推理
pipeline.to("cuda")

# 运行 Diffusion 流水线生成图像
img = pipeline(
    prompt, 
    num_inference_steps=num_inference_steps,
    generator=torch.Generator("cpu").manual_seed(seed)
    ).images[0]

# 保存输出的图像，图像命名格式为：TeaCache_<提示词>.png
img.save("{}.png".format('TeaCache_' + prompt))