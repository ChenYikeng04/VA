"""GR00T flow matching with shared core blocks and Final + Mean supervision."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from torch.utils.checkpoint import checkpoint

from .flow_matching_head.cross_attention_dit import DiT
from .GR00T_ActionHeader import MLP, ActionEncoder, DiTConfig
from .loopcd_guidance import compute_adaptive_strength, resolve_loopcd_options
from .looped_correction_loss import compute_correction_loss


def _exclusive_self_attention(output, value):
    value_hat = F.normalize(value.float(), dim=-1)
    output_fp32 = output.float()
    projection = (output_fp32 * value_hat).sum(dim=-1, keepdim=True)
    return (output_fp32 - projection * value_hat).to(output.dtype)


class ModulatedAttnProcessor(nn.Module):
    """Head-wise gate or XSA, applied before concatenation and output projection."""

    def __init__(self, dim, heads, mode):
        super().__init__()
        if mode not in ("gated", "xsa"):
            raise ValueError("Processor mode must be 'gated' or 'xsa'.")
        self.mode = mode
        if mode == "gated":
            self.gate = nn.Linear(dim, heads)
            nn.init.zeros_(self.gate.bias)

    def forward(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None):
        if self.mode == "xsa" and encoder_hidden_states is not None:
            raise ValueError("XSA requires self-attention, not cross-attention.")
        batch, length, _ = hidden_states.shape
        memory = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, memory.shape[1], batch)
            attention_mask = attention_mask.view(batch, attn.heads, -1, attention_mask.shape[-1])

        query, key, value = attn.to_q(hidden_states), attn.to_k(memory), attn.to_v(memory)
        head_dim = query.shape[-1] // attn.heads
        query, key, value = (
            tensor.view(batch, -1, attn.heads, head_dim).transpose(1, 2)
            for tensor in (query, key, value)
        )
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)
        if self.mode == "gated":
            gates = self.gate(hidden_states).sigmoid().transpose(1, 2).unsqueeze(-1)
            output = output * gates
        else:
            output = _exclusive_self_attention(output, value)
        output = output.transpose(1, 2).reshape(batch, length, -1).to(query.dtype)
        return attn.to_out[1](attn.to_out[0](output))


def _heads(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


class ActionGuidedQuery(nn.Module):
    """Use the preceding self-attention's G→A weights to steer visual queries."""

    def __init__(self, attn, config):
        super().__init__()
        self.base = attn.processor
        self.alpha = nn.Parameter(torch.zeros(attn.heads))
        self.actions = config.action_horizon
        self.future = slice(-self.actions - config.num_target_vision_tokens, -self.actions)
        self.centered = config.agvq_query_mode == "centered"
        self.visual_only = config.agvq_visual_only

    def route(self, block, hidden, temb):
        # Recompute only G rows, keeping the original self-attention on fused SDPA.
        attn = block.attn1
        x = block.norm1(hidden, temb) if block.norm_type == "ada_norm" else block.norm1(hidden)
        if block.pos_embed is not None:
            x = block.pos_embed(x)
        q = _heads(attn.to_q(x[:, self.future]), attn.heads)
        k = _heads(attn.to_k(x), attn.heads)
        weights = ((q @ k.transpose(-2, -1)) * attn.scale).float().softmax(-1)
        return F.normalize(weights[..., -self.actions:].mean(1), p=1, dim=-1)

    def forward(self, attn, hidden_states, encoder_hidden_states, attention_mask=None):
        if torch.is_tensor(encoder_hidden_states):
            return self.base(attn, hidden_states, encoder_hidden_states, attention_mask)

        memory, route, n_visual = encoder_hidden_states
        q = _heads(attn.to_q(hidden_states), attn.heads)
        k = _heads(attn.to_k(memory), attn.heads)
        v = _heads(attn.to_v(memory), attn.heads)
        actions = q[:, :, -self.actions:]
        if self.centered:
            actions = actions - actions.mean(2, keepdim=True)
        g = q[:, :, self.future]
        delta = route[:, None].to(q.dtype) @ actions
        guided = g + self.alpha.float().tanh().to(q.dtype)[None, :, None, None] * delta

        sdpa = F.scaled_dot_product_attention
        if self.visual_only:
            out = sdpa(q, k, v, attn_mask=attention_mask)
            # An image indicator as V gives the original visual mass without materializing QKᵀ.
            indicator = v.new_zeros(v.shape[-2:])
            indicator[:n_visual] = 1
            mass = sdpa(g, k, indicator.expand_as(v), attn_mask=attention_mask)[..., :1]
            kv = k[:, :, :n_visual], v[:, :, :n_visual]
            image_mask = None if attention_mask is None else attention_mask[..., :n_visual]
            change = sdpa(guided, *kv, attn_mask=image_mask) - sdpa(g, *kv, attn_mask=image_mask)
            out = out.clone()
            out[:, :, self.future] += mass * change
        else:
            q = q.clone()
            q[:, :, self.future] = guided
            out = sdpa(q, k, v, attn_mask=attention_mask)

        return attn.to_out[1](attn.to_out[0](out.transpose(1, 2).flatten(2)))


class LoopedDiT(DiT):
    def __init__(self, loop_split, num_loops=4, attention_modulation="gated", agvq=None, **kwargs):
        super().__init__(**kwargs)
        if len(loop_split) != 3 or any(not isinstance(n, int) or n <= 0 for n in loop_split):
            raise ValueError("loop_split must contain three positive block counts.")
        if sum(loop_split) != len(self.transformer_blocks):
            raise ValueError("loop_split must sum to diffusion_model_cfg.num_layers.")
        if self.config.interleave_self_attention and any(n % 2 for n in loop_split):
            raise ValueError("Interleaved stages must contain complete cross/self pairs.")
        if not isinstance(num_loops, int) or num_loops < 1:
            raise ValueError("num_loops must be a positive integer.")
        modes = {
            "gated": ("gated", "gated"),
            "xsa_self_gated_cross": ("xsa", "gated"),
            "xsa_self": ("xsa", None),
            "none": (None, None),
        }
        if attention_modulation not in modes:
            raise ValueError(f"attention_modulation must be one of {tuple(modes)}.")
        self.pre, self.core, self.post = loop_split
        self.num_loops = num_loops
        self_mode, cross_mode = modes[attention_modulation]
        core_indices = range(self.pre, self.pre + self.core)
        if self_mode == "xsa" and not any(self._uses_self_attention(i) for i in core_indices):
            raise ValueError("XSA mode requires a self-attention block in the core.")
        for index in core_indices:
            mode = self_mode if self._uses_self_attention(index) else cross_mode
            if mode is not None:
                self.transformer_blocks[index].attn1.set_processor(
                    ModulatedAttnProcessor(self.inner_dim, self.config.num_attention_heads, mode)
                )

        self.agvq_start_loop = None
        if agvq is not None:
            if self.core < 4 or not self._uses_self_attention(self.pre + 1) or cross_mode:
                raise ValueError("AGVQ requires two Cross/Self pairs with standard cross-attention.")
            self.agvq_start_loop = agvq.agvq_start_loop
            cross = self.transformer_blocks[self.pre + 2].attn1
            cross.set_processor(ActionGuidedQuery(cross, agvq))

    def _run_blocks(self, hidden, start, stop, condition, temb, mask, loop=0, num_visual_tokens=None):
        guided = self.agvq_start_loop is not None and loop >= self.agvq_start_loop
        for index in range(start, stop):
            is_self = self._uses_self_attention(index)
            block = self.transformer_blocks[index]
            memory = None if is_self else condition
            if guided and index == self.pre + 1:
                processor = self.transformer_blocks[index + 1].attn1.processor
                route = processor.route(block, hidden, temb)
            elif guided and index == self.pre + 2:
                memory = (condition, route, num_visual_tokens)
            inputs = (hidden, None, memory, None if is_self else mask, temb)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(block, *inputs, use_reentrant=False)
            else:
                hidden = block(*inputs)
        return hidden

    def _decode(self, hidden, condition, temb, mask):
        hidden = self._run_blocks(
            hidden, self.pre + self.core, len(self.transformer_blocks), condition, temb, mask,
        )
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        hidden = self.norm_out(hidden) * (1 + scale[:, None]) + shift[:, None]
        return self.proj_out_2(hidden)

    def forward(
        self, hidden_states, encoder_hidden_states, timestep,
        encoder_attention_mask=None, return_exits=False, num_loops=None, num_visual_tokens=None,
    ):
        loops = self.num_loops if num_loops is None else num_loops
        if not isinstance(loops, int) or loops < 1:
            raise ValueError("num_loops must be a positive integer.")
        temb = self.timestep_encoder(timestep)
        condition = encoder_hidden_states.contiguous()
        hidden = self._run_blocks(
            hidden_states.contiguous(), 0, self.pre, condition, temb, encoder_attention_mask,
        )
        predictions = []
        for index in range(loops):
            hidden = self._run_blocks(
                hidden, self.pre, self.pre + self.core, condition, temb, encoder_attention_mask,
                loop=index + 1, num_visual_tokens=num_visual_tokens,
            )
            if return_exits or index == loops - 1:
                predictions.append(self._decode(hidden, condition, temb, encoder_attention_mask))
        return predictions if return_exits else predictions[-1]

    def collect_loop_states(
        self, hidden_states, encoder_hidden_states, timestep, reference_loop,
        encoder_attention_mask=None, num_loops=None, num_visual_tokens=None,
    ):
        """Collect complete core exits without running post or changing the recurrence."""
        loops = self.num_loops if num_loops is None else num_loops
        if not 1 <= reference_loop < loops:
            raise ValueError("Expected 1 <= reference_loop < num_loops.")
        temb = self.timestep_encoder(timestep)
        condition = encoder_hidden_states.contiguous()
        hidden = self._run_blocks(
            hidden_states.contiguous(), 0, self.pre, condition, temb, encoder_attention_mask,
        )
        for index in range(loops):
            hidden = self._run_blocks(
                hidden, self.pre, self.pre + self.core, condition, temb, encoder_attention_mask,
                loop=index + 1, num_visual_tokens=num_visual_tokens,
            )
            if index + 1 == reference_loop:
                reference = hidden.clone()
        return hidden, reference, temb


class LoopedFlowmatchingActionHead(nn.Module):
    def __init__(self, full_config):
        super().__init__()
        config = full_config.framework.action_model
        self.config = config
        diffusion_cfg = {**DiTConfig[config.action_model_type], **config.diffusion_model_cfg}
        width = diffusion_cfg["input_embedding_dim"]
        self.model = LoopedDiT(
            loop_split=tuple(config.loop_split), num_loops=config.num_loops,
            attention_modulation=config.attention_modulation,
            agvq=config if config.get("action_guided_query", False) else None, **diffusion_cfg,
        )
        self.model.gradient_checkpointing = bool(full_config.trainer.get("enable_gradient_checkpointing", False))
        self.deep_supervision = bool(config.deep_supervision)
        self.action_dim = config.action_dim
        self.action_horizon = config.future_action_window_size + 1
        self.num_inference_timesteps = config.num_inference_timesteps
        if config.action_horizon != self.action_horizon:
            raise ValueError("action_horizon must equal future_action_window_size + 1.")
        if min(self.action_dim, self.action_horizon, self.num_inference_timesteps) <= 0:
            raise ValueError("Action dimensions and inference steps must be positive.")
        # An explicit 'none' logs the same diagnostics as S1/S2. Legacy configs skip them.
        self.correction_mode = config.get("correction_mode")
        if self.correction_mode is not None:
            self.correction_weight = config.get("correction_weight", 0.5)
            self.correction_segment_size = config.get("correction_segment_size", 4)
            if self.correction_mode not in ("none", "s1", "s2"):
                raise ValueError("correction_mode must be 'none', 's1' or 's2'.")
            if not self.deep_supervision or self.model.num_loops < 2:
                raise ValueError("Correction supervision requires deep supervision and at least two loops.")
            size = self.correction_segment_size
            if self.action_dim != 14 or not isinstance(size, int) or size <= 0 or self.action_horizon % size:
                raise ValueError("Expected 14 action dimensions and a positive segment size dividing the horizon.")
            if self.correction_weight < 0:
                raise ValueError("correction_weight must be nonnegative.")

        self.state_encoder = MLP(config.state_dim, config.hidden_size, width) if config.state_dim else None
        self.action_encoder = ActionEncoder(config.action_dim, width)
        self.action_decoder = MLP(self.model.config.output_dim, config.hidden_size, config.action_dim)
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, width)
        nn.init.normal_(self.future_tokens.weight, std=0.02)
        if config.add_pos_embed:
            if config.max_seq_len < self.action_horizon:
                raise ValueError("max_seq_len must cover the action horizon.")
            self.position_embedding = nn.Embedding(config.max_seq_len, width)
            nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device=device, dtype=dtype).clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def _predict_velocity(
        self, condition, actions, timesteps, state_features, mask=None, return_exits=False, num_loops=None,
        num_visual_tokens=None,
    ):
        features = self.action_encoder(actions, timesteps)
        if self.config.add_pos_embed:
            positions = torch.arange(actions.shape[1], device=actions.device)
            features = features + self.position_embedding(positions)[None]
        future = self.future_tokens.weight[None].expand(actions.shape[0], -1, -1)
        tokens = [future, features] if state_features is None else [state_features, future, features]
        outputs = self.model(
            torch.cat(tokens, dim=1), condition, timesteps,
            encoder_attention_mask=mask, return_exits=return_exits, num_loops=num_loops,
            num_visual_tokens=num_visual_tokens,
        )
        if return_exits:
            return [self.action_decoder(output)[:, -actions.shape[1]:] for output in outputs]
        return self.action_decoder(outputs)[:, -actions.shape[1]:]

    def forward(
        self, vl_embs, actions, state=None, encoder_attention_mask=None, num_visual_tokens=None,
        *, return_loss_metrics=False,
    ):
        if actions.ndim != 3 or actions.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(f"Expected actions [B, {self.action_horizon}, {self.action_dim}].")
        noise = torch.randn_like(actions)
        time = self.sample_time(actions.shape[0], actions.device, actions.dtype)[:, None, None]
        noisy_actions = (1 - time) * noise + time * actions
        velocity = actions - noise
        timesteps = (time[:, 0, 0] * self.num_timestep_buckets).long()
        state_features = self.state_encoder(state) if state is not None else None
        predictions = self._predict_velocity(
            vl_embs, noisy_actions, timesteps, state_features, encoder_attention_mask,
            return_exits=self.deep_supervision, num_visual_tokens=num_visual_tokens,
        )
        if not self.deep_supervision:
            predictions = [predictions]
        losses = [((pred - velocity) ** 2).mean() for pred in predictions]
        action_loss = losses[-1] + torch.stack(losses[:-1]).mean() if len(losses) > 1 else losses[0]
        total_loss = action_loss
        metrics = {}
        if self.correction_mode is not None:
            correction, metrics = compute_correction_loss(
                predictions, velocity, self.correction_mode, self.correction_segment_size,
            )
            weighted = self.correction_weight * correction
            if self.correction_mode != "none" and self.correction_weight:
                total_loss = action_loss + weighted
            metrics["correction/loss"] = correction.detach()
            metrics["correction/weighted_loss"] = weighted.detach()

        if not return_loss_metrics:
            return total_loss

        # Without deep supervision only the final exit was decoded.
        first_exit = 1 if self.deep_supervision else self.model.num_loops
        for i, loss in enumerate(losses, start=first_exit):
            metrics[f"exit_{i}/action_loss"] = loss.detach()
        return {"loss_total": total_loss, "action_loss": action_loss, "loss_metrics": metrics}

    def _predict_velocity_loopcd(
        self, condition, actions, timesteps, state_features, mask, num_loops, options, num_visual_tokens=None,
    ):
        features = self.action_encoder(actions, timesteps)
        if self.config.add_pos_embed:
            positions = torch.arange(actions.shape[1], device=actions.device)
            features = features + self.position_embedding(positions)[None]
        future = self.future_tokens.weight[None].expand(actions.shape[0], -1, -1)
        tokens = [future, features] if state_features is None else [state_features, future, features]
        condition = condition.contiguous()
        final, reference, temb = self.model.collect_loop_states(
            torch.cat(tokens, dim=1), condition, timesteps, options["loopcd_reference_loop"], mask, num_loops,
            num_visual_tokens=num_visual_tokens,
        )

        def decode(hidden):
            return self.action_decoder(self.model._decode(hidden, condition, temb, mask))[:, -actions.shape[1]:]

        strength = options["loopcd_strength"]
        hidden_mode = options["loopcd_mode"] == "hidden"
        if hidden_mode and options["loopcd_strength_type"] == "fixed":
            return decode(final + strength * (final - reference))
        v_final, v_reference = decode(final), decode(reference)
        if options["loopcd_strength_type"] == "adaptive":
            strength = compute_adaptive_strength(
                v_final, v_reference, options["loopcd_strength_max"], options["loopcd_adaptive_scale"],
            ).to(final.dtype if hidden_mode else v_final.dtype)
        if hidden_mode:
            return decode(final + strength * (final - reference))
        return v_final + strength * (v_final - v_reference)

    def _predict_action_loopcd(self, vl_embs, state, mask, num_loops, options, num_visual_tokens=None):
        actions = torch.randn(
            vl_embs.shape[0], self.action_horizon, self.action_dim,
            device=vl_embs.device, dtype=vl_embs.dtype,
        )
        state_features = self.state_encoder(state) if state is not None else None
        dt = 1.0 / self.num_inference_timesteps
        for step in range(self.num_inference_timesteps):
            timestep = int(step / self.num_inference_timesteps * self.num_timestep_buckets)
            timesteps = torch.full((actions.shape[0],), timestep, device=actions.device, dtype=torch.long)
            velocity = self._predict_velocity_loopcd(
                vl_embs, actions, timesteps, state_features, mask, num_loops, options, num_visual_tokens,
            )
            actions = actions + dt * velocity
        return actions

    @torch.no_grad()
    def predict_action(
        self, vl_embs, state=None, encoder_attention_mask=None, num_loops=None, num_visual_tokens=None, **loopcd_options,
    ):
        loops = self.model.num_loops if num_loops is None else num_loops
        options = resolve_loopcd_options(loops, **loopcd_options)
        if options is not None:
            return self._predict_action_loopcd(vl_embs, state, encoder_attention_mask, loops, options, num_visual_tokens)
        actions = torch.randn(
            vl_embs.shape[0], self.action_horizon, self.action_dim,
            device=vl_embs.device, dtype=vl_embs.dtype,
        )
        state_features = self.state_encoder(state) if state is not None else None
        dt = 1.0 / self.num_inference_timesteps
        for step in range(self.num_inference_timesteps):
            timestep = int(step / self.num_inference_timesteps * self.num_timestep_buckets)
            timesteps = torch.full((actions.shape[0],), timestep, device=actions.device, dtype=torch.long)
            velocity = self._predict_velocity(
                vl_embs, actions, timesteps, state_features, encoder_attention_mask, num_loops=num_loops,
                num_visual_tokens=num_visual_tokens,
            )
            actions = actions + dt * velocity
        return actions
