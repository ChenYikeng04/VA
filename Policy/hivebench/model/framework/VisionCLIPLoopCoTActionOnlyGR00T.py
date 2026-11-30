"""Vision + CLIP conditioning for Loop-CoT with action-only supervision."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

from hivebench.model.framework.base_framework import baseframework
from hivebench.model.framework.VisionGR00T import _build_vision_encoder
from hivebench.model.framework.share_tools import resolve_action_train_dtype
from hivebench.model.modules.action_model.LoopCoTActionOnlyGR00T_ActionHeader import (
    LoopCoTActionOnlyFlowmatchingActionHead,
)
from hivebench.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("VisionCLIPLoopCoTActionOnlyGR00T")
class VisionCLIPLoopCoTActionOnlyGR00T(baseframework):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._action_train_dtype = resolve_action_train_dtype(config.framework.action_model)
        encoder_name = config.framework.vision_model
        if encoder_name == "facebook/dinov3-vitb16-pretrain-lvd1689m":
            encoder_name = "dinov3"
        self.vision_encoder = _build_vision_encoder(encoder_name)
        self.text_tokenizer = CLIPTokenizer.from_pretrained(config.framework.clip_model)
        self.text_encoder = CLIPTextModel.from_pretrained(config.framework.clip_model)
        self.vision_dim = self.vision_encoder.num_channels
        text_dim = self.text_encoder.config.hidden_size
        self.text_projector = nn.Identity() if text_dim == self.vision_dim else nn.Linear(text_dim, self.vision_dim)
        self.condition_view_embedding = nn.Embedding(config.framework.num_views, self.vision_dim)
        nn.init.normal_(self.condition_view_embedding.weight, std=0.02)
        action_config = config.framework.action_model
        action_config.hidden_size = self.vision_dim
        action_config.diffusion_model_cfg.cross_attention_dim = self.vision_dim
        self.action_model = LoopCoTActionOnlyFlowmatchingActionHead(config)
        self.future_action_window_size = action_config.future_action_window_size
        self.past_action_window_size = action_config.past_action_window_size
        self.chunk_len = action_config.action_horizon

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
        patches = self.vision_encoder(pixels).reshape(len(images), len(images[0]), -1, self.vision_dim)
        image_hidden = (
            patches + self.condition_view_embedding.weight[None, :, None].to(patches.dtype)
        ).flatten(1, 2)
        text_inputs = self.text_tokenizer(
            [example["lang"] for example in examples], padding=True, truncation=True, return_tensors="pt",
        ).to(image_hidden.device)
        text_hidden = self.text_projector(self.text_encoder(**text_inputs).last_hidden_state)
        condition = torch.cat((image_hidden, text_hidden.to(image_hidden.dtype)), dim=1)
        valid = torch.cat((
            torch.ones(image_hidden.shape[:2], device=condition.device, dtype=torch.bool),
            text_inputs["attention_mask"].bool(),
        ), dim=1)
        mask = torch.zeros_like(valid, dtype=condition.dtype).masked_fill(~valid, float("-inf"))
        return condition, mask[:, None, None]

    def forward(self, examples=None, **kwargs):
        condition, mask = self._encode_condition(examples)
        with torch.autocast(condition.device.type, dtype=self._action_train_dtype):
            actions = torch.as_tensor(
                np.asarray([example["action"] for example in examples]), device=condition.device, dtype=condition.dtype,
            )[:, -self.chunk_len:]
            repeats = self.config.framework.action_model.repeated_diffusion_steps
            return self.action_model(
                condition.repeat(repeats, 1, 1), actions.repeat(repeats, 1, 1), mask.repeat(repeats, 1, 1, 1),
            )

    @torch.inference_mode()
    def predict_action(self, examples, num_loops=None, **kwargs):
        if not isinstance(examples, list):
            examples = [examples]
        condition, mask = self._encode_condition(examples)
        with torch.autocast(condition.device.type, dtype=torch.float32):
            actions = self.action_model.predict_action(condition, mask, num_loops=num_loops)
        return {"normalized_actions": actions.cpu().float().numpy()}
