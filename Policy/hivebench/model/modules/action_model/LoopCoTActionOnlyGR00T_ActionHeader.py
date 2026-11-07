"""Loop-CoT action prediction without future visual tokens or visual supervision."""

import torch
from torch import nn
from torch.distributions import Beta

from .GR00T_ActionHeader import ActionEncoder, DiTConfig, MLP
from .LoopCoTGR00T_ActionHeader import LoopCoTDiT


class LoopCoTActionOnlyFlowmatchingActionHead(nn.Module):
    def __init__(self, full_config):
        super().__init__()
        config = full_config.framework.action_model
        self.config = config
        diffusion_cfg = {**DiTConfig[config.action_model_type], **config.diffusion_model_cfg}
        width = diffusion_cfg["input_embedding_dim"]
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        self.deep_supervision = config.deep_supervision
        self.model = LoopCoTDiT(
            global_token_count=config.num_target_vision_tokens,
            action_horizon=self.action_horizon, group_pe_scale=config.group_pe_scale,
            loop_split=tuple(config.loop_split), num_loops=config.num_loops,
            attention_modulation=config.attention_modulation,
            future_token_access=config.future_token_access, **diffusion_cfg,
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
