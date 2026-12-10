import torch
import torch.nn as nn
from typing import Dict, List

from transformers import CLIPTextModel, CLIPTokenizer

from hivebench.model.framework.base_framework import baseframework
from hivebench.model.framework.share_tools import (
    prepare_vision_images, resolve_action_train_dtype, unpack_vision_batch, vision_batch_field,
)
from hivebench.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead, get_action_model
from hivebench.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register('VisionCLIPGR00T')
class VisionCLIPGR00T(baseframework):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._action_train_dtype = resolve_action_train_dtype(config.framework.action_model)

        self.vision_model_name = config.framework.get('vision_model', 'facebook/dinov3-vitb16-pretrain-lvd1689m')
        self.clip_model_name = config.framework.get('clip_model', config.framework.get('text_model', 'openai/clip-vit-base-patch32'))

        # Reuse VisionGR00T's encoder factory so every supported vision backbone
        # shares its own preprocessing and returns [B, N, D] patch tokens.
        # Keep the existing full DINOv3 model id working with its register-token
        # aware wrapper; all other names/IDs follow VisionGR00T exactly.
        from hivebench.model.framework.VisionGR00T import _build_vision_encoder
        encoder_name = self.vision_model_name
        if encoder_name == 'facebook/dinov3-vitb16-pretrain-lvd1689m':
            encoder_name = 'dinov3'
        print(f"Initializing vision backbone: {self.vision_model_name}")
        self.vision_encoder = _build_vision_encoder(encoder_name)

        print(f"Initializing CLIP text encoder: {self.clip_model_name}")
        self.text_tokenizer = CLIPTokenizer.from_pretrained(self.clip_model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(self.clip_model_name)

        self.vision_dim = self.vision_encoder.num_channels
        self.text_dim = self.text_encoder.config.hidden_size
        self.text_projector = nn.Identity() if self.text_dim == self.vision_dim else nn.Linear(self.text_dim, self.vision_dim)

        self.config.framework.action_model.hidden_size = self.vision_dim
        if hasattr(self.config.framework.action_model, 'diffusion_model_cfg'):
            self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.vision_dim

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)
        self.future_action_window_size = self.config.framework.action_model.future_action_window_size
        self.past_action_window_size = self.config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

    def _encode_images(self, batch_images) -> torch.Tensor:
        image_tensors = self.vision_encoder.prepare_dino_input(batch_images)
        patch_tokens = self.vision_encoder(image_tensors)
        patches_per_sample = len(batch_images[0]) * patch_tokens.shape[1]
        return patch_tokens.reshape(len(batch_images), patches_per_sample, self.vision_dim)

    def _encode_text(self, instructions: List[str], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        text_inputs = self.text_tokenizer(
            instructions,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        text_inputs = {key: value.to(device=device) for key, value in text_inputs.items()}
        text_outputs = self.text_encoder(**text_inputs)
        text_hidden = self.text_projector(text_outputs.last_hidden_state)
        text_hidden = text_hidden.to(dtype=dtype)
        return text_hidden

    def _build_last_hidden(self, batch_images, instructions: List[str]) -> torch.Tensor:
        image_hidden = self._encode_images(batch_images)
        text_hidden = self._encode_text(instructions, image_hidden.device, image_hidden.dtype)
        last_hidden = torch.cat([image_hidden, text_hidden], dim=1)
        return last_hidden

    def forward(self, examples=None, **kwargs) -> Dict:
        batch_images, instructions, batch = unpack_vision_batch(examples)
        last_hidden = self._build_last_hidden(batch_images, instructions)

        with torch.autocast("cuda", dtype=self._action_train_dtype):
            actions = torch.as_tensor(
                vision_batch_field(batch, "action"), device=last_hidden.device, dtype=last_hidden.dtype,
            )
            actions_target = actions[:, -(self.future_action_window_size + 1) :, :]

            repeated_diffusion_steps = getattr(self.config.framework.action_model, "repeated_diffusion_steps", 4)
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)

            state_repeated = None
            state = vision_batch_field(batch, "state")
            if state is not None:
                state = torch.as_tensor(state, device=last_hidden.device, dtype=last_hidden.dtype)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(last_hidden_repeated, actions_target_repeated, state_repeated)

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(self, examples, **kwargs) -> Dict:
        batch_images, instructions, batch = unpack_vision_batch(examples)
        last_hidden = self._build_last_hidden(prepare_vision_images(batch_images), instructions)
        state = vision_batch_field(batch, "state")
        if state is not None:
            state = torch.as_tensor(state, device=last_hidden.device, dtype=last_hidden.dtype)

        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(last_hidden, state)

        if isinstance(pred_actions, torch.Tensor):
            actions_out = pred_actions.detach().cpu().float().numpy()
        else:
            actions_out = pred_actions[0].detach().cpu().float().numpy() if isinstance(pred_actions, (list, tuple)) else pred_actions

        return {"normalized_actions": actions_out}
