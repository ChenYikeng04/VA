# VisionPI 训练

从 HIVE-Bench 根目录运行：

```bash
bash Bench/Robotwin/train_files/run_vision_pi_robotwin.sh

# 每层 cross-attention（默认）
INTERLEAVE_SELF_ATTENTION=false bash Bench/Robotwin/train_files/run_vision_pi_robotwin.sh

# 奇数 block cross、偶数 block 双向 self-attention
INTERLEAVE_SELF_ATTENTION=true bash Bench/Robotwin/train_files/run_vision_pi_robotwin.sh
```

`INTERLEAVE_SELF_ATTENTION` 只接受 true/false（不区分大小写），通过原有 CLI 配置合并机制传给动作专家。
两种模式分别保存到脚本 `run_root_dir` 下的 `${vision_model}_cross` 和 `${vision_model}_interleave`。
当前脚本固定使用 GPU 0,1,2,3 和四个进程；更换 encoder 或解除视觉冻结时，修改脚本顶部的
`vision_model` 或 `freeze_module_list`，学习率仍在 YAML 中配置。
可通过 `NUM_TRAJECTORIES`（或第一个位置参数）、`TRAJECTORY_SUBSET_SEED`、`DATA_MIX` 覆盖数据设置。

当前 YAML 的 mixture 为 `robotwin_all`，不使用任务文本。
单任务实验可在 `mixtures.py` 添加独立 mixture，然后通过 `DATA_MIX` 选择。

## 结构与维度

- 与 GR00T 动作头一致，DiT 输入为 `[32 future tokens; 16 action tokens]`，每层传递完整的 48-token 序列。
  Future embeddings 使用相同的正态初始化，位置 embedding 只加到 action tokens。
- 专家层数自动读取 encoder 深度；`num_layers` 的显式值必须与之相等。
- `interleave_self_attention=false`：第 i 个动作 block 查询第 i 层视觉 patch tokens。
- `interleave_self_attention=true`：从 1 编号的奇数 block 查询同索引视觉层；偶数 block 对整个
  `[future; action]` 序列做双向 self-attention，不加 causal mask 或其他 attention mask。
  总深度不变，偶数视觉层不被直接查询，不将前半部分视觉层重新编号或把专家扩为双倍深度。
- DiT-B 内部宽度为 768，视觉条件保留原生维度，由各层 K/V 投影完成维度对齐。
- DINOv2 使用全部 Transformer block 的原始输出，排除 embedding/CLS/register。
- V-JEPA 2.1 使用全部 block 的原始输出，不把四阶段输出重复为全深度。
- VGGT-Ω 的一个视觉层定义为 frame/inter-frame 组合层，当前为 24 层、2048 维。
  每个相机独立编码；PI 调用临时缓存全部层，结束后恢复原缓存设置。
- 每层视觉条件通过动作头内独立、可训练的 `vision_condition_norms`；DINOv2 和 V-JEPA
  从预训练末端 LN 复制参数及 eps，VGGT-Ω 使用标准初始化的 2048 维 LN。
  新 LN 在 encoder 的 no_grad 作用域外执行，使用现有 action_model 学习率；交替模式只监督被查询层。
- 不使用文本或 state query。全 cross 模式中 future 与 action tokens 不交换信息，future embeddings
  不获得有效的动作监督梯度；交替模式通过 self-attention 使两部分产生交互。
- 先解码完整序列，再截取最后 16 个 action tokens 计算 loss 或更新 Euler 动作。
  每个 Euler 步重新使用可学习的初始 future embeddings，不跨步保存其 hidden states。
- 保留 HIVE 的 DiT 输出时间调制、flow-matching velocity loss 和 Euler 推理。

视觉/文本编码沿用训练器外层混合精度；视觉条件 LN 和动作头仿照 CLIPGR00T 使用 FP32 autocast。
动作标签、噪声、连续时间、flow 插值/target 和 Euler 动作状态均保持 FP32，
不随 DeepSpeed 的参数存储 dtype 降为 BF16。训练和推理共用该路径，不增加精度或归一化开关。

配置默认输出 16×14 action chunk；修改 horizon 时必须同步调整数据采样窗口。
不同 encoder 深度会带来不同的动作专家参数量，实验对比应同时报告深度和参数量。
全深度视觉条件占用更多显存，按 GPU 容量调整 batch size 和 repeated_diffusion_steps。
YAML 默认 `enable_gradient_checkpointing=false`，保留原有 checkpoint 分支，后续仍可显式启用。
该开关也控制微调时 DINOv2 和 V-JEPA 2.1 的视觉 checkpoint 接口；VGGT-Ω 视觉 aggregator 暂不启用 checkpoint。
增加 query tokens 并关闭 checkpoint 后显存可能明显上升，不应沿用之前版本的显存估计。

## 扩展接口

视觉 wrapper 实现 `get_layerwise_metadata()`、`forward_intermediates(pixel_values)` 和 `get_output_norm()` 即可接入。
完整层的原始输出按浅到深排列，每层为 `[B*views, patches, feature_dim]`；
`get_output_norm()` 提供用于复制初始化的 LN 模板，原 `forward()` 仍返回原生最终层特征。
metadata 至少包含 `num_layers`、`feature_dim`、`layer_definition`。
首版支持 DINOv2（HF 与现有 Torch Hub wrapper）、V-JEPA 2.1 Base/Large/Giant 和 VGGT-Ω patch 模式。

训练器和部署接口保持原格式：`forward` 返回 `action_loss`，`predict_action` 返回 `normalized_actions`。
新 checkpoint 通过已有 `baseframework.from_pretrained()` 加载；旧 GR00T 权重不能直接作为完整 PI 权重严格加载。
新增 future embeddings 后，旧的无 future tokens 的 PI checkpoint 也不能直接严格加载。
新增独立视觉 LN 后，原先共享冻结末端 LN 的 PI checkpoint 缺少这些参数，不能直接严格加载新结构。
两种 attention 模式分别保存配置与权重；视觉宽度与动作宽度不同时，切换模式会改变部分 K/V 权重尺寸，
即使尺寸相同，attention 语义也不同，不默认支持跨模式续训。

## VisionCLIPPI 多任务训练

`VisionCLIPPI` 继承 `VisionPI`，在每层视觉条件后追加冻结 CLIP 的完整文本 tokens；
不是只向最后一层追加文本，也不把文本放进 `[future; action]` query 序列。
文本编码、投影每批只执行一次，所有层共享 `text_projector`。文本与视觉宽度相同时使用 Identity，
否则使用 Linear 对齐文本宽度；不添加视觉 projector。

```bash
# 默认 DINOv2 + CLIP，每层 cross
bash Bench/Robotwin/train_files/run_vision_clip_pi_robotwin.sh

# 交替 cross / 双向 self
INTERLEAVE_SELF_ATTENTION=true bash Bench/Robotwin/train_files/run_vision_clip_pi_robotwin.sh

# 更换视觉或文本 encoder
VISION_MODEL=vjepa2.1_base CLIP_MODEL=openai/clip-vit-base-patch32 bash Bench/Robotwin/train_files/run_vision_clip_pi_robotwin.sh
VISION_MODEL=vggt_omega bash Bench/Robotwin/train_files/run_vision_clip_pi_robotwin.sh
```

脚本固定使用四张 GPU、四个进程，端口为 29508，输出根目录为 `playground/Checkpoints/CLIPPI/RoboTwin`；
run_id 包含视觉模型、文本模型和 attention 模式，模型 ID 中的 `/` 替换为 `_`。
`NUM_TRAJECTORIES`、第一个位置参数、`TRAJECTORY_SUBSET_SEED`、`DATA_MIX` 与纯视觉脚本含义一致。

- 样本优先使用非空 `lang`，兼容 `language`；缺失、空文本或非字符串明确报错。
  现有数据加载器和 RoboTwin 客户端已提供文本字段，无需修改数据或部署协议。
- 文本 encoder 始终冻结并保持 eval，文本编码使用 no_grad，但 projector 位于其外以保留梯度。
  默认冻结列表为 `text_encoder,vision_encoder`；微调视觉时需同步修改脚本和 YAML 的冻结列表。
- Cross-attention 的 K/V 为 `[对应视觉层; 文本tokens]`，padding 使用 additive mask 屏蔽；
  self block 不接收此 mask，仍覆盖完整 `[future; action]` 序列且不加 causal mask。
- 默认 32 future + 16 action tokens、动作专家深度对齐视觉 encoder、checkpoint=false，
  其他训练设置与当前 VisionPI 一致；文本增加的条件长度和模型权重会进一步增加显存占用。
- 新 checkpoint 保存文本 encoder、projector 及原 PI 权重，通过现有框架注册和加载流程恢复。
  多任务和纯视觉 checkpoint 不能直接互换严格加载，两种 attention 模式也应分别保存。
