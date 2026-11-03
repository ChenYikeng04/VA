"""Three-view vision-language conditioning for the Loop-CoT action expert."""

from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

from hivebench.model.framework.base_framework import baseframework
from hivebench.model.framework.VisionGR00T import _build_vision_encoder
from hivebench.model.modules.action_model.LoopCoTGR00T_ActionHeader import LoopCoTFlowmatchingActionHead
from hivebench.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("VisionCLIPLoopCoTGR00T")
class VisionCLIPLoopCoTGR00T(baseframework):
    def __init__(self, config):
        super().__init__()
        self.config = config
        encoder_name = config.framework.vision_model
        if encoder_name == "facebook/dinov3-vitb16-pretrain-lvd1689m":
            encoder_name = "dinov3"
        self.vision_encoder = _build_vision_encoder(encoder_name)
        self.text_tokenizer = CLIPTokenizer.from_pretrained(config.framework.clip_model)
        self.text_encoder = CLIPTextModel.from_pretrained(config.framework.clip_model)
        self.vision_dim = self.vision_encoder.num_channels
        text_dim = self.text_encoder.config.hidden_size
        self.text_projector = nn.Identity() if text_dim == self.vision_dim else nn.Linear(text_dim, self.vision_dim)
        action_config = config.framework.action_model
        self.condition_view_embedding = nn.Embedding(action_config.num_future_visual_tokens, self.vision_dim)
        nn.init.normal_(self.condition_view_embedding.weight, std=0.02)
        action_config.hidden_size = self.vision_dim
        action_config.future_visual_dim = self.vision_dim
        action_config.diffusion_model_cfg.cross_attention_dim = self.vision_dim
        self.action_model = LoopCoTFlowmatchingActionHead(config)
        self.future_action_window_size = action_config.future_action_window_size
        self.past_action_window_size = action_config.past_action_window_size
        self.chunk_len = action_config.action_horizon
        self.vision_encoder.requires_grad_(False).eval()
        self.text_encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.vision_encoder.eval()
        self.text_encoder.eval()
        return self

    @torch.no_grad()
    def _encode_images_by_view(self, batch_images):
        images = []
        for views in batch_images:
            converted = []
            for image in views:
                if isinstance(image, np.ndarray):
                    if image.dtype != np.uint8:
                        image = (image * 255 if image.max() <= 1 else image).astype(np.uint8)
                    image = Image.fromarray(image)
                converted.append(image)
            images.append(converted)
        pixels = self.vision_encoder.prepare_dino_input(images)
        hidden = self.vision_encoder(pixels)
        return hidden.reshape(len(images), len(images[0]), -1, self.vision_dim)

    def _encode_condition(self, examples):
        patches = self._encode_images_by_view([example["image"] for example in examples])
        image_hidden = (
            patches + self.condition_view_embedding.weight[None, :, None].to(patches.dtype)
        ).flatten(1, 2)
        text_inputs = self.text_tokenizer(
            [example["lang"] for example in examples], padding=True, truncation=True, return_tensors="pt",
        ).to(image_hidden.device)
        with torch.no_grad():
            text_hidden = self.text_encoder(**text_inputs).last_hidden_state
        text_hidden = self.text_projector(text_hidden)
        condition = torch.cat((image_hidden, text_hidden.to(image_hidden.dtype)), dim=1)
        valid = torch.cat((
            torch.ones(image_hidden.shape[:2], device=condition.device, dtype=torch.bool),
            text_inputs["attention_mask"].bool(),
        ), dim=1)
        mask = torch.zeros_like(valid, dtype=condition.dtype).masked_fill(~valid, float("-inf"))
        return condition, mask[:, None, None]

    def _encode_future_targets(self, examples):
        patches = self._encode_images_by_view([example["future_image"] for example in examples])
        return patches.float().mean(dim=2).detach()

    def forward(self, examples=None, **kwargs):
        condition, mask = self._encode_condition(examples)
        targets = self._encode_future_targets(examples)
        actions = torch.as_tensor(
            np.asarray([example["action"] for example in examples]), device=condition.device, dtype=torch.float32,
        )[:, -self.chunk_len:]
        valid = torch.as_tensor(
            np.asarray([example["future_valid"] for example in examples]), device=condition.device,
        )
        repeats = self.config.framework.action_model.repeated_diffusion_steps
        return self.action_model(
            condition.repeat(repeats, 1, 1), actions.repeat(repeats, 1, 1),
            targets.repeat(repeats, 1, 1), valid.repeat(repeats, 1), mask.repeat(repeats, 1, 1, 1),
        )

    @torch.inference_mode()
    def predict_action(self, examples, num_loops=None, use_ddim=False, num_ddim_steps=None, **kwargs):
        if not isinstance(examples, list):
            examples = [examples]
        weight = self.action_model.action_encoder.layer1.weight
        context = (
            torch.autocast("cuda", dtype=weight.dtype)
            if weight.is_cuda and weight.dtype in (torch.float16, torch.bfloat16) else nullcontext()
        )
        with context:
            condition, mask = self._encode_condition(examples)
            actions = self.action_model.predict_action(condition, mask, num_loops=num_loops)
        return {"normalized_actions": actions.cpu().float().numpy()}
