"""Loop-CoT: growing action groups with joint future-vision supervision."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from torch.utils.checkpoint import checkpoint

from .GR00T_ActionHeader import ActionEncoder, DiTConfig, MLP
from .LoopedGR00T_ActionHeader import LoopedDiT


def build_group_attention_mask(action_group_ids, global_token_count, device, dtype):
    """Action attention is group-causal, with global tokens visible to the latest group."""
    length = global_token_count + action_group_ids.numel()
    allowed = torch.ones(length, length, device=device, dtype=torch.bool)
    allowed[global_token_count:, :global_token_count] = (
        action_group_ids == action_group_ids[-1]
    )[:, None]
    allowed[global_token_count:, global_token_count:] = (
        action_group_ids[:, None] >= action_group_ids[None, :]
    )
    return torch.zeros(length, length, device=device, dtype=dtype).masked_fill(
        ~allowed, float("-inf")
    )[None, None]


def build_group_position(action_group_ids, global_token_count, hidden_size, scale):
    frequencies = torch.exp(
        torch.arange(0, hidden_size, 2, device=action_group_ids.device, dtype=torch.float32)
        * (-math.log(10000.0) / hidden_size)
    )
    phase = (action_group_ids.float() - 1)[:, None] * frequencies
    # Subtract SinPE(0), then normalize only the nonzero group encodings.
    position = torch.stack((phase.sin(), phase.cos() - 1), dim=-1).flatten(1)[:, :hidden_size]
    position = position / position.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8) * scale
    return F.pad(position, (0, 0, global_token_count, 0))[None]


class LoopCoTAttnProcessor:
    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None,
        attention_mask=None, group_position=None, history_slice=None,
    ):
        batch = hidden_states.shape[0]
        memory = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query_input = hidden_states
        if group_position is not None:
            query_input = hidden_states + group_position.to(hidden_states.dtype)
        key_input = query_input if encoder_hidden_states is None else memory
        if history_slice is not None:
            query_input = torch.cat(
                (query_input[:, :history_slice.start], query_input[:, history_slice.stop:]), dim=1,
            )
        query, key, value = attn.to_q(query_input), attn.to_k(key_input), attn.to_v(memory)
        head_dim = query.shape[-1] // attn.heads
        query, key, value = (
            tensor.view(batch, -1, attn.heads, head_dim).transpose(1, 2)
            for tensor in (query, key, value)
        )
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=query.device, dtype=query.dtype)
        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, is_causal=False,
        )
        output = output.transpose(1, 2).reshape(batch, query_input.shape[1], -1)
        return attn.to_out[1](attn.to_out[0](output))


class LoopCoTTransformerBlock(nn.Module):
    def __init__(self, block, global_token_count):
        super().__init__()
        self.global_token_count = global_token_count
        self.norm_type = block.norm_type
        self.norm1, self.attn1 = block.norm1, block.attn1
        self.norm3, self.ff = block.norm3, block.ff
        self.final_dropout, self.pos_embed = block.final_dropout, block.pos_embed
        self.attn1.set_processor(LoopCoTAttnProcessor())

    def forward(
        self, hidden_states, attention_mask, encoder_hidden_states,
        encoder_attention_mask, temb, group_position, history=None,
    ):
        hidden = hidden_states
        history_slice = None
        if history is not None:
            s = self.global_token_count
            history_slice = slice(s, s + history.shape[1])
            raw_history = getattr(self.attn1.processor, "raw_history", False)
            if not raw_history:
                hidden = torch.cat((hidden[:, :s], history, hidden[:, s:]), dim=1)
        hidden = (
            self.norm1(hidden, temb) if self.norm_type == "ada_norm" else self.norm1(hidden)
        )
        if self.pos_embed is not None:
            hidden = self.pos_embed(hidden)
        if history is not None:
            if raw_history:
                # Preserve the magnitude of action updates by bypassing AdaLN.
                hidden = torch.cat((hidden[:, :s], history.to(hidden.dtype), hidden[:, s:]), dim=1)
            else:
                rms = torch.linalg.vector_norm(hidden.detach(), dim=-1, keepdim=True, dtype=torch.float32)
                group_position = group_position * (rms * hidden.shape[-1] ** -0.5)
        is_self = encoder_hidden_states is None
        output = self.attn1(
            hidden, encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask if is_self else encoder_attention_mask,
            group_position=group_position if is_self else None,
            history_slice=history_slice,
        )
        if self.final_dropout is not None:
            output = self.final_dropout(output)
        hidden = hidden_states + output
        return hidden + self.ff(self.norm3(hidden))


class LoopCoTDiT(LoopedDiT):
    def __init__(self, global_token_count, action_horizon, group_pe_scale, **kwargs):
        super().__init__(**kwargs)
        self.global_token_count = global_token_count
        self.action_horizon = action_horizon
        self.group_pe_scale = group_pe_scale
        self.transformer_blocks = nn.ModuleList(
            LoopCoTTransformerBlock(block, global_token_count) for block in self.transformer_blocks
        )

    def _run_blocks(self, hidden, start, stop, condition, temb, mask, action_group_ids):
        self_mask = build_group_attention_mask(
            action_group_ids, self.global_token_count, hidden.device, hidden.dtype,
        )
        position = build_group_position(
            action_group_ids, self.global_token_count, self.inner_dim, self.group_pe_scale,
        ).to(hidden.dtype)
        return self._apply_blocks(hidden, start, stop, condition, temb, mask, self_mask, position)

    def _apply_blocks(self, hidden, start, stop, condition, temb, mask, self_mask, position, history=None):
        for index in range(start, stop):
            is_self = self._uses_self_attention(index)
            inputs = (
                hidden, self_mask if is_self else None,
                None if is_self else condition, None if is_self else mask,
                temb, position if is_self else None, history if is_self else None,
            )
            block = self.transformer_blocks[index]
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(block, *inputs, use_reentrant=False)
            else:
                hidden = block(*inputs)
        return hidden

    def _decode(self, hidden, condition, temb, mask, action_group_ids):
        compact = torch.cat((hidden[:, :self.global_token_count], hidden[:, -self.action_horizon:]), dim=1)
        hidden = self._run_blocks(
            compact, self.pre + self.core, len(self.transformer_blocks), condition,
            temb, mask, action_group_ids[-self.action_horizon:],
        )
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        return self.norm_out(hidden) * (1 + scale[:, None]) + shift[:, None]

    def forward(
        self, hidden_states, encoder_hidden_states, timestep,
        encoder_attention_mask=None, return_exits=False, num_loops=None,
    ):
        loops = self.num_loops if num_loops is None else num_loops
        if loops < 1:
            raise ValueError("num_loops must be positive.")
        group_ids = torch.ones(self.action_horizon, device=hidden_states.device, dtype=torch.long)
        temb = self.timestep_encoder(timestep)
        condition = encoder_hidden_states.contiguous()
        hidden = self._run_blocks(
            hidden_states, 0, self.pre, condition, temb, encoder_attention_mask, group_ids,
        )
        outputs = []
        for index in range(loops):
            hidden = self._run_blocks(
                hidden, self.pre, self.pre + self.core, condition, temb, encoder_attention_mask, group_ids,
            )
            if return_exits or index == loops - 1:
                outputs.append(self._decode(hidden, condition, temb, encoder_attention_mask, group_ids))
            if index < loops - 1:
                # Preserve the full core history; coda readouts never feed back.
                hidden = torch.cat((hidden, hidden[:, -self.action_horizon:]), dim=1)
                group_ids = torch.cat((group_ids, group_ids.new_full((self.action_horizon,), index + 2)))
        return outputs if return_exits else outputs[-1]


class LoopCoTFlowmatchingActionHead(nn.Module):
    def __init__(self, full_config):
        super().__init__()
        config = full_config.framework.action_model
        self.config = config
        if config.state_dim != 0 or config.attention_modulation != "none":
            raise ValueError("Loop-CoT uses state_dim=0 and attention_modulation=none.")
        diffusion_cfg = {**DiTConfig[config.action_model_type], **config.diffusion_model_cfg}
        width = diffusion_cfg["input_embedding_dim"]
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        self.deep_supervision = config.deep_supervision
        self.num_future_visual_tokens = config.num_future_visual_tokens
        self.model = LoopCoTDiT(
            global_token_count=config.num_target_vision_tokens + self.num_future_visual_tokens,
            action_horizon=self.action_horizon, group_pe_scale=config.group_pe_scale,
            loop_split=tuple(config.loop_split), num_loops=config.num_loops,
            attention_modulation=config.attention_modulation, **diffusion_cfg,
        )
        self.model.gradient_checkpointing = full_config.trainer.get("enable_gradient_checkpointing", False)
        self.action_encoder = ActionEncoder(self.action_dim, width)
        self.action_decoder = MLP(self.model.config.output_dim, config.hidden_size, self.action_dim)
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, width)
        self.future_view_embedding = nn.Embedding(self.num_future_visual_tokens, width)
        self.visual_type_embedding = nn.Parameter(torch.empty(width))
        self.future_visual_decoder = nn.Linear(width, config.future_visual_dim)
        for parameter in (self.future_tokens.weight, self.future_view_embedding.weight, self.visual_type_embedding):
            nn.init.normal_(parameter, std=0.02)
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, width)
            nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets

    def _build_input_tokens(self, actions, timesteps, visual_noise):
        features = self.action_encoder(actions, timesteps)
        if self.config.add_pos_embed:
            positions = torch.arange(self.action_horizon, device=actions.device)
            features = features + self.position_embedding(positions)[None].to(features.dtype)
        future = self.future_tokens.weight[None].expand(actions.shape[0], -1, -1).to(features.dtype)
        visual = (
            visual_noise * self.config.future_visual_noise_std
            + self.future_view_embedding.weight[None] + self.visual_type_embedding
        ).to(features.dtype)
        return torch.cat((future, visual, features), dim=1)

    def _predict_velocity(
        self, condition, actions, timesteps, visual_noise,
        encoder_attention_mask=None, return_exits=False, num_loops=None, predict_visual=False,
    ):
        hidden = self.model(
            self._build_input_tokens(actions, timesteps, visual_noise), condition, timesteps,
            encoder_attention_mask=encoder_attention_mask, return_exits=return_exits, num_loops=num_loops,
        )

        def decode(exit_hidden):
            actions = self._decode_actions(exit_hidden)
            return (actions, self._decode_future_visual(exit_hidden)) if predict_visual else actions

        return [decode(exit_hidden) for exit_hidden in hidden] if return_exits else decode(hidden)

    def _decode_actions(self, coda_hidden):
        return self.action_decoder(self.model.proj_out_2(coda_hidden[:, -self.action_horizon:]))

    def _decode_future_visual(self, coda_hidden):
        start = self.future_tokens.num_embeddings
        return self.future_visual_decoder(coda_hidden[:, start:start + self.num_future_visual_tokens])

    def _sample_visual_noise(self, batch_size, device):
        return torch.randn(batch_size, self.num_future_visual_tokens, self.model.inner_dim, device=device)

    def forward(self, condition, actions, future_targets, future_valid, encoder_attention_mask=None):
        actions = actions.float()
        noise = torch.randn_like(actions)
        sample = self.beta_dist.sample((actions.shape[0],)).to(actions.device).clamp(max=self.config.noise_s)
        time = ((self.config.noise_s - sample) / self.config.noise_s)[:, None, None]
        noisy_actions = (1 - time) * noise + time * actions
        velocity_target = actions - noise
        timesteps = (time[:, 0, 0] * self.num_timestep_buckets).long()
        visual_noise = self._sample_visual_noise(actions.shape[0], actions.device)
        predictions = self._predict_velocity(
            condition, noisy_actions, timesteps, visual_noise, encoder_attention_mask,
            return_exits=self.deep_supervision, predict_visual=True,
        )
        exits = predictions if self.deep_supervision else [predictions]
        target = F.layer_norm(future_targets.detach().float(), (self.config.future_visual_dim,))
        valid = future_valid.float()
        denominator = valid.sum().clamp_min(1)
        action_losses, visual_losses, metrics = [], [], {}
        for index, (action_prediction, visual_prediction) in enumerate(exits):
            action_prediction, visual_prediction = action_prediction.float(), visual_prediction.float()
            action_loss = F.mse_loss(action_prediction, velocity_target)
            visual_error = (F.layer_norm(visual_prediction, target.shape[-1:]) - target).square().mean(-1)
            visual_loss = (visual_error * valid).sum() / denominator
            action_losses.append(action_loss)
            visual_losses.append(visual_loss)
            exit_number = index + 1 if self.deep_supervision else self.model.num_loops
            metrics[f"exit_{exit_number}/action_loss"] = action_loss.detach()
            metrics[f"exit_{exit_number}/future_visual_loss"] = visual_loss.detach()
            view_losses = (visual_error * valid).sum(0) / valid.sum(0).clamp_min(1)
            for view in range(self.num_future_visual_tokens):
                metrics[f"exit_{exit_number}/view_{view}_loss"] = view_losses[view].detach()

        def aggregate(losses):
            final = losses[-1]
            if len(losses) > 1:
                final = final + self.config.intermediate_loss_weight * torch.stack(losses[:-1]).mean()
            return final

        action_loss, visual_loss = aggregate(action_losses), aggregate(visual_losses)
        return {
            "loss_total": action_loss + visual_loss, "action_loss": action_loss,
            "future_visual_loss": visual_loss, "loss_metrics": metrics,
        }

    @torch.no_grad()
    def predict_action(self, condition, encoder_attention_mask=None, num_loops=None):
        actions = torch.randn(
            condition.shape[0], self.action_horizon, self.action_dim, device=condition.device,
        )
        visual_noise = self._sample_visual_noise(condition.shape[0], condition.device)
        for step in range(self.num_inference_timesteps):
            timestep = int(step / self.num_inference_timesteps * self.num_timestep_buckets)
            timesteps = torch.full((actions.shape[0],), timestep, device=actions.device, dtype=torch.long)
            velocity = self._predict_velocity(
                condition, actions, timesteps, visual_noise, encoder_attention_mask, num_loops=num_loops,
            )
            actions = actions + velocity.float() / self.num_inference_timesteps
        return actions
