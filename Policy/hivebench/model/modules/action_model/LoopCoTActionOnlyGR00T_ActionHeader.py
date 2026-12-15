"""Loop-CoT action prediction without future visual tokens or visual supervision."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

from .GR00T_ActionHeader import ActionEncoder, DiTConfig, MLP
from .LoopCoTGR00T_ActionHeader import LoopCoTAttnProcessor, LoopCoTDiT


class HistoryAttnProcessor(nn.Module):
    """Normalize active and history keys separately, then gate history per head."""

    def __init__(self, heads):
        super().__init__()
        self.history_alpha = nn.Parameter(torch.zeros(heads))
        self.first_round = LoopCoTAttnProcessor()

    # Diffusers filters attention kwargs using the __call__ signature.
    def __call__(self, attn, hidden_states, group_position=None, history_slice=None, **kwargs):
        if history_slice is None:
            return self.first_round(attn, hidden_states, **kwargs)
        return super().__call__(attn, hidden_states, group_position, history_slice)

    def forward(self, attn, hidden, group_position, history_slice):
        # The block packs [future, history, actions]. Only actions query history.
        s, e = history_slice.start, history_slice.stop
        history, actions = hidden[:, s:e], hidden[:, e:]
        active = torch.cat((hidden[:, :s], actions), dim=1)
        position = group_position.to(hidden.dtype)

        def project(layer, extra):
            packed = layer(torch.cat((active, extra), dim=1))
            heads = packed.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
            return heads.split((active.shape[1], extra.shape[1]), dim=2)

        # Only the history query and key carry group positions.
        q, q_hist = project(attn.to_q, actions + position[:, e:])
        k, k_hist = project(attn.to_k, history + position[:, s:e])
        v, v_hist = project(attn.to_v, history)
        main = F.scaled_dot_product_attention(q, k, v)
        past = F.scaled_dot_product_attention(q_hist, k_hist, v_hist)
        gate = self.history_alpha.float().tanh().to(main.dtype).view(1, -1, 1, 1)
        output = torch.cat((main[:, :, :s], main[:, :, s:] + gate * past), dim=2)
        return attn.to_out[1](attn.to_out[0](output.transpose(1, 2).flatten(2)))


class LoopCoTActionOnlyDiT(LoopCoTDiT):
    def __init__(self, *args, history_attention=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.history_attention = history_attention
        if history_attention:
            for i in range(self.pre, self.pre + self.core):
                if self._uses_self_attention(i):
                    attn = self.transformer_blocks[i].attn1
                    attn.set_processor(HistoryAttnProcessor(attn.heads))

    def _build_group_position(self, action_group_ids):
        channels = torch.arange(0, self.inner_dim, 2, device=action_group_ids.device, dtype=torch.float32)
        frequencies = 16.0 ** (-channels / self.inner_dim)
        phase = 4.0 * (action_group_ids[:, None] - 1) * frequencies
        position = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :self.inner_dim]
        position = position.masked_fill(action_group_ids[:, None] == 1, 0)
        position = F.normalize(position, dim=-1) * (self.inner_dim ** 0.5 * self.group_pe_scale)
        return F.pad(position, (0, 0, self.global_token_count, 0))[None]

    def _run_blocks(self, hidden, start, stop, condition, temb, mask, action_group_ids, history=None):
        position = self._build_group_position(action_group_ids) if history is not None else None
        self_mask = None
        if history is not None and not self.history_attention:
            future_count = self.global_token_count
            query_length = hidden.shape[1]
            history_length = history.shape[1]
            self_mask = hidden.new_zeros((1, 1, query_length, query_length + history_length))
            self_mask[..., :future_count, future_count:future_count + history_length] = -torch.inf
        return self._apply_blocks(hidden, start, stop, condition, temb, mask, self_mask, position, history)

    def forward(
        self, hidden_states, encoder_hidden_states, timestep,
        encoder_attention_mask=None, return_exits=False, num_loops=None,
    ):
        loops = self.num_loops if num_loops is None else num_loops
        if loops < 1:
            raise ValueError("num_loops must be positive.")
        horizon = self.action_horizon
        group_ids = torch.ones(horizon, device=hidden_states.device, dtype=torch.long)
        temb = self.timestep_encoder(timestep)
        condition = encoder_hidden_states.contiguous()
        active = self._run_blocks(
            hidden_states, 0, self.pre, condition, temb, encoder_attention_mask, group_ids,
        )
        history = None
        outputs = []
        for index in range(loops):
            active = self._run_blocks(
                active, self.pre, self.pre + self.core, condition,
                temb, encoder_attention_mask, group_ids, history,
            )
            if return_exits or index == loops - 1:
                outputs.append(self._decode(active, condition, temb, encoder_attention_mask, group_ids))
            if index < loops - 1:
                snapshot = active[:, -horizon:]
                history = snapshot if history is None else torch.cat((history, snapshot), dim=1)
                group_ids = torch.cat((group_ids, group_ids.new_full((horizon,), index + 2)))
        return outputs if return_exits else outputs[-1]


class LoopCoTActionOnlyFlowmatchingActionHead(nn.Module):
    def __init__(self, full_config, *, history_attention=False):
        super().__init__()
        config = full_config.framework.action_model
        self.config = config
        diffusion_cfg = {**DiTConfig[config.action_model_type], **config.diffusion_model_cfg}
        width = diffusion_cfg["input_embedding_dim"]
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        self.deep_supervision = config.deep_supervision
        self.model = LoopCoTActionOnlyDiT(
            global_token_count=config.num_target_vision_tokens, history_attention=history_attention,
            action_horizon=self.action_horizon, group_pe_scale=config.group_pe_scale,
            loop_split=tuple(config.loop_split), num_loops=config.num_loops,
            attention_modulation=config.attention_modulation, **diffusion_cfg,
        )
        self.model.gradient_checkpointing = full_config.trainer.get("enable_gradient_checkpointing", False)
        self.action_encoder = ActionEncoder(self.action_dim, width)
        self.action_decoder = MLP(self.model.config.output_dim, config.hidden_size, self.action_dim)
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, width)
        nn.init.normal_(self.future_tokens.weight, std=0.02)
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, width)
            nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets

    def _build_input_tokens(self, actions, timesteps):
        features = self.action_encoder(actions, timesteps)
        if self.config.add_pos_embed:
            positions = torch.arange(self.action_horizon, device=actions.device)
            features = features + self.position_embedding(positions)[None].to(features.dtype)
        future = self.future_tokens.weight[None].expand(actions.shape[0], -1, -1).to(features.dtype)
        return torch.cat((future, features), dim=1)

    def _predict_velocity(
        self, condition, actions, timesteps, encoder_attention_mask=None,
        return_exits=False, num_loops=None,
    ):
        hidden = self.model(
            self._build_input_tokens(actions, timesteps), condition, timesteps,
            encoder_attention_mask=encoder_attention_mask, return_exits=return_exits, num_loops=num_loops,
        )
        if return_exits:
            return [self._decode_actions(exit_hidden) for exit_hidden in hidden]
        return self._decode_actions(hidden)

    def _decode_actions(self, coda_hidden):
        return self.action_decoder(self.model.proj_out_2(coda_hidden[:, -self.action_horizon:]))

    def forward(self, condition, actions, encoder_attention_mask=None):
        noise = torch.randn_like(actions)
        sample = self.beta_dist.sample((actions.shape[0],)).to(
            device=actions.device, dtype=actions.dtype,
        ).clamp(max=self.config.noise_s)
        time = ((self.config.noise_s - sample) / self.config.noise_s)[:, None, None]
        noisy_actions = (1 - time) * noise + time * actions
        velocity_target = actions - noise
        timesteps = (time[:, 0, 0] * self.num_timestep_buckets).long()
        predictions = self._predict_velocity(
            condition, noisy_actions, timesteps, encoder_attention_mask, return_exits=self.deep_supervision,
        )
        exits = predictions if self.deep_supervision else [predictions]
        losses, metrics = [], {}
        for index, prediction in enumerate(exits):
            loss = ((prediction - velocity_target) ** 2).mean()
            losses.append(loss)
            exit_number = index + 1 if self.deep_supervision else self.model.num_loops
            metrics[f"exit_{exit_number}/action_loss"] = loss.detach()
        action_loss = losses[-1]
        if len(losses) > 1:
            action_loss = action_loss + self.config.intermediate_loss_weight * torch.stack(losses[:-1]).mean()
        return {"loss_total": action_loss, "action_loss": action_loss, "loss_metrics": metrics}

    @torch.no_grad()
    def predict_action(self, condition, encoder_attention_mask=None, num_loops=None):
        actions = torch.randn(
            condition.shape[0], self.action_horizon, self.action_dim,
            device=condition.device, dtype=condition.dtype,
        )
        for step in range(self.num_inference_timesteps):
            timestep = int(step / self.num_inference_timesteps * self.num_timestep_buckets)
            timesteps = torch.full((actions.shape[0],), timestep, device=actions.device, dtype=torch.long)
            velocity = self._predict_velocity(
                condition, actions, timesteps, encoder_attention_mask, num_loops=num_loops,
            )
            actions = actions + velocity / self.num_inference_timesteps
        return actions
