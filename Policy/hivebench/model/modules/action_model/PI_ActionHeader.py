"""VisionPI flow-matching head with layer-aligned visual cross-attention."""

from copy import deepcopy
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from torch.utils.checkpoint import checkpoint

from .GR00T_ActionHeader import ActionEncoder, DiTConfig, MLP
from .flow_matching_head.cross_attention_dit import DiT


class LayerwiseDiT(DiT):
    """Cross block 查询同索引条件，按 interleave_order 交替执行双向 self-attention。"""

    def __init__(self, **kwargs):
        if not isinstance(kwargs.get("num_layers"), int) or kwargs["num_layers"] <= 0:
            raise ValueError("VisionPI num_layers must be the positive encoder depth.")
        if not kwargs.get("cross_attention_dim"):
            raise ValueError("VisionPI requires the encoder's native cross_attention_dim.")
        super().__init__(**kwargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: List[torch.Tensor],
        timestep: Optional[torch.LongTensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask=None,
    ):
        if (
            not isinstance(encoder_hidden_states, (list, tuple))
            or len(encoder_hidden_states) != len(self.transformer_blocks)
        ):
            raise ValueError("VisionPI needs exactly one condition tensor per action block.")
        temb = self.timestep_encoder(timestep)
        hidden_states = hidden_states.contiguous()
        all_hidden_states = [hidden_states] if return_all_hidden_states else None
        for index, block in enumerate(self.transformer_blocks):
            if self._uses_self_attention(index):
                # 对完整 [future; action] 做双向 self-attention，不加 mask。
                inputs = (hidden_states, None, None, None, temb)
            else:
                # 不压缩视觉层索引；cross block 查询同索引条件。
                memory = encoder_hidden_states[index]
                if (
                    memory.ndim != 3 or memory.shape[0] != hidden_states.shape[0]
                    or memory.shape[-1] != block.cross_attention_dim
                ):
                    raise ValueError(f"Visual layer {index} has incompatible shape {tuple(memory.shape)}.")
                inputs = (hidden_states, None, memory.contiguous(), encoder_attention_mask, temb)
            # 参数顺序沿用 BasicTransformerBlock；直接绑定当前 block，避免 checkpoint 闭包错层。
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden_states = checkpoint(block, *inputs, use_reentrant=False)
            else:
                hidden_states = block(*inputs)
            if all_hidden_states is not None:
                all_hidden_states.append(hidden_states)

        # 保留 HIVE DiT 原有的末端时间调制和输出投影。
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        output = self.proj_out_2(hidden_states)
        return (output, all_hidden_states) if return_all_hidden_states else output


class PIFlowmatchingActionHead(nn.Module):
    def __init__(self, full_config, vision_norm):
        super().__init__()
        config = full_config.framework.action_model
        self.config = config
        self.hidden_size = config.hidden_size
        self.full_config = full_config
        # 拷贝 preset，避免一个模型的配置修改污染后续构建的其他模型。
        diffusion_cfg = {**DiTConfig[config.action_model_type], **config.diffusion_model_cfg}
        self.input_embedding_dim = diffusion_cfg["input_embedding_dim"]
        if diffusion_cfg["num_attention_heads"] * diffusion_cfg["attention_head_dim"] != self.input_embedding_dim:
            raise ValueError("Action embedding width must equal num_attention_heads * attention_head_dim.")
        self.model = LayerwiseDiT(**diffusion_cfg)
        # 复制而非共享 encoder 的输出 LN，冻结视觉时仍可逐层训练。
        self.vision_condition_norms = nn.ModuleList([
            deepcopy(vision_norm).requires_grad_(True)
            for _ in range(diffusion_cfg["num_layers"])
        ])
        self.action_dim = config.action_dim
        self.action_horizon = config.future_action_window_size + 1
        if config.get("action_horizon", self.action_horizon) != self.action_horizon:
            raise ValueError("action_horizon must equal future_action_window_size + 1.")
        if config.get("past_action_window_size", 0) != 0:
            raise ValueError("VisionPI currently predicts a future chunk with past_action_window_size=0.")
        if config.get("state_dim", None):
            raise ValueError("VisionPI does not use independent state query tokens; set state_dim=null.")
        self.num_inference_timesteps = config.num_inference_timesteps
        if self.action_dim <= 0 or self.action_horizon <= 0 or self.num_inference_timesteps <= 0:
            raise ValueError("Action dimensions, horizon and inference timesteps must be positive.")
        self.action_encoder = ActionEncoder(self.action_dim, self.input_embedding_dim)
        self.action_decoder = MLP(self.model.config.output_dim, self.hidden_size, self.action_dim)
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        if config.add_pos_embed:
            if config.max_seq_len < self.action_horizon:
                raise ValueError("max_seq_len must cover the action horizon.")
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        if not 0 < config.noise_s <= 1 or self.num_timestep_buckets <= 0:
            raise ValueError("noise_s must be in (0, 1] and num_timestep_buckets must be positive.")

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device=device, dtype=dtype).clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def _predict_velocity(
        self, features: List[torch.Tensor], actions: torch.Tensor, timesteps: torch.Tensor,
        encoder_attention_mask=None,
    ):
        action_features = self.action_encoder(actions, timesteps)
        if self.config.add_pos_embed:
            pos_ids = torch.arange(actions.shape[1], dtype=torch.long, device=actions.device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs
        # 与 GR00T 一样只在进入 DiT 前拼接；全 cross 时 future 与 action 不交换信息。
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(actions.shape[0], -1, -1)
        sa_embs = torch.cat((future_tokens, action_features), dim=1)
        model_output = self.model(
            hidden_states=sa_embs, encoder_hidden_states=features, timestep=timesteps,
            encoder_attention_mask=encoder_attention_mask,
        )
        pred = self.action_decoder(model_output)
        # Future 输出不参与 velocity loss 或 Euler 更新，只保留最后的 action chunk。
        return pred[:, -actions.shape[1]:]

    def forward(self, vision_features: List[torch.Tensor], actions: torch.Tensor, state=None, encoder_attention_mask=None):
        if state is not None:
            raise ValueError("The PI action head does not support state.")
        if actions.ndim != 3 or actions.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(
                f"Expected actions [B, {self.action_horizon}, {self.action_dim}], got {tuple(actions.shape)}."
            )
        # 参数可由 DeepSpeed 以 BF16 保存，flow 数据路径仍保持 FP32。
        actions = actions.float()
        noise = torch.randn_like(actions)
        time = self.sample_time(actions.shape[0], actions.device, actions.dtype)
        noisy_actions = (1 - time[:, None, None]) * noise + time[:, None, None] * actions
        timesteps = (time * self.num_timestep_buckets).long()
        pred_velocity = self._predict_velocity(vision_features, noisy_actions, timesteps, encoder_attention_mask)
        return (pred_velocity.float() - (actions - noise).float()).square().mean()

    @torch.no_grad()
    def predict_action(self, vision_features: List[torch.Tensor], state=None, encoder_attention_mask=None):
        if state is not None:
            raise ValueError("The PI action head does not support state.")
        reference = vision_features[0]
        actions = torch.randn(
            reference.shape[0], self.action_horizon, self.action_dim,
            device=reference.device, dtype=torch.float32,
        )
        dt = 1.0 / self.num_inference_timesteps
        # 所有 Euler 步复用同一次图像编码得到的完整层特征。
        for step in range(self.num_inference_timesteps):
            timestep = int(step / self.num_inference_timesteps * self.num_timestep_buckets)
            timesteps = torch.full((actions.shape[0],), timestep, device=actions.device, dtype=torch.long)
            actions = actions + dt * self._predict_velocity(vision_features, actions, timesteps, encoder_attention_mask)
        return actions


def get_action_model(config, vision_norm):
    return PIFlowmatchingActionHead(full_config=config, vision_norm=vision_norm)
