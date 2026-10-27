"""Vision + CLIP policy with a looped GR00T action expert."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

from hivebench.model.framework.base_framework import baseframework
from hivebench.model.framework.VisionGR00T import _build_vision_encoder
from hivebench.model.modules.action_model.LoopedGR00T_ActionHeader import LoopedFlowmatchingActionHead
from hivebench.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("VisionCLIPLoopedGR00T")
class VisionCLIPLoopedGR00T(baseframework):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_model_name = config.framework.get("vision_model", "facebook/dinov3-vitb16-pretrain-lvd1689m")
        encoder_name = self.vision_model_name
        if encoder_name == "facebook/dinov3-vitb16-pretrain-lvd1689m":
            encoder_name = "dinov3"
        self.vision_encoder = _build_vision_encoder(encoder_name)
        self.clip_model_name = config.framework.get(
            "clip_model", config.framework.get("text_model", "openai/clip-vit-base-patch32"),
        )
        self.text_tokenizer = CLIPTokenizer.from_pretrained(self.clip_model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(self.clip_model_name)
        self.vision_dim = self.vision_encoder.num_channels
        self.text_dim = self.text_encoder.config.hidden_size
        self.text_projector = (
            nn.Identity() if self.text_dim == self.vision_dim else nn.Linear(self.text_dim, self.vision_dim)
        )
        action_config = config.framework.action_model
        action_config.hidden_size = self.vision_dim
        action_config.diffusion_model_cfg.cross_attention_dim = self.vision_dim
        self.action_model = LoopedFlowmatchingActionHead(config)
        self.future_action_window_size = action_config.future_action_window_size
        self.past_action_window_size = action_config.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

    def _encode_condition(self, examples):
        images = []
        for example in examples:
            views = []
            for image in example["image"]:
                if isinstance(image, np.ndarray):
                    if image.dtype != np.uint8:
                        image = (image * 255 if image.max() <= 1 else image).astype(np.uint8)
                    image = Image.fromarray(image)
                views.append(image)
            images.append(views)
        pixels = self.vision_encoder.prepare_dino_input(images)
        image_hidden = self.vision_encoder(pixels).reshape(len(examples), -1, self.vision_dim)
        text_inputs = self.text_tokenizer(
            [example["lang"] for example in examples], padding=True, truncation=True, return_tensors="pt",
        )
        text_inputs = {key: value.to(image_hidden.device) for key, value in text_inputs.items()}
        text_hidden = self.text_projector(self.text_encoder(**text_inputs).last_hidden_state)
        condition = torch.cat((image_hidden, text_hidden.to(image_hidden.dtype)), dim=1)
        state = None
        if "state" in examples[0]:
            state = torch.as_tensor(
                np.asarray([example["state"] for example in examples]), device=condition.device, dtype=condition.dtype,
            )
            if state.ndim == 2:
                state = state[:, None]
        return condition, state

    def forward(self, examples=None, **kwargs):
        condition, state = self._encode_condition(examples)
        with torch.autocast(condition.device.type, dtype=torch.float32):
            actions = torch.as_tensor(
                np.asarray([example["action"] for example in examples]), device=condition.device, dtype=condition.dtype,
            )[:, -(self.future_action_window_size + 1):]
            repeats = self.config.framework.action_model.get("repeated_diffusion_steps", 4)
            loss = self.action_model(
                condition.repeat(repeats, 1, 1), actions.repeat(repeats, 1, 1),
                state.repeat(repeats, 1, 1) if state is not None else None,
            )
        return {"action_loss": loss}

    @torch.inference_mode()
    def predict_action(self, examples, **kwargs):
        if not isinstance(examples, list):
            examples = [examples]
        condition, state = self._encode_condition(examples)
        with torch.autocast(condition.device.type, dtype=torch.float32):
            actions = self.action_model.predict_action(
                condition, state, num_loops=kwargs.get("num_loops"),
                **{key: value for key, value in kwargs.items() if key.startswith("loopcd_")},
            )
        return {"normalized_actions": actions.cpu().float().numpy()}
