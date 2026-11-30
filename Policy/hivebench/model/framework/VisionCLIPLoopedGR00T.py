"""Vision + CLIP policy with a looped GR00T action expert."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

from hivebench.model.framework.base_framework import baseframework
from hivebench.model.framework.VisionGR00T import _build_vision_encoder
from hivebench.model.framework.share_tools import resolve_action_train_dtype
from hivebench.model.modules.action_model.LoopedGR00T_ActionHeader import LoopedFlowmatchingActionHead
from hivebench.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("VisionCLIPLoopedGR00T")
class VisionCLIPLoopedGR00T(baseframework):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._action_train_dtype = resolve_action_train_dtype(config.framework.action_model)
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
        self.condition_view_embedding = None
        if config.framework.get("use_condition_view_embedding", False):
            self.condition_view_embedding = nn.Embedding(config.framework.get("num_views", 3), self.vision_dim)
            nn.init.normal_(self.condition_view_embedding.weight, std=0.02)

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
        image_hidden = self.vision_encoder(pixels)
        view_embedding = self.condition_view_embedding
        if view_embedding is not None:
            patches = image_hidden.unflatten(0, (len(images), view_embedding.num_embeddings))
            image_hidden = patches + view_embedding.weight[None, :, None].to(patches.dtype)
        image_hidden = image_hidden.reshape(len(examples), -1, self.vision_dim)
        text_inputs = self.text_tokenizer(
            [example["lang"] for example in examples], padding=True, truncation=True, return_tensors="pt",
        )
        text_inputs = {key: value.to(image_hidden.device) for key, value in text_inputs.items()}
        text_hidden = self.text_projector(self.text_encoder(**text_inputs).last_hidden_state)
        condition = torch.cat((image_hidden, text_hidden.to(image_hidden.dtype)), dim=1)
        valid = torch.cat((
            torch.ones(image_hidden.shape[:2], device=condition.device, dtype=torch.bool),
            text_inputs["attention_mask"].bool(),
        ), dim=1)
        mask = torch.zeros_like(valid, dtype=condition.dtype).masked_fill(~valid, float("-inf"))
        state = None
        if "state" in examples[0]:
            state = torch.as_tensor(
                np.asarray([example["state"] for example in examples]), device=condition.device, dtype=condition.dtype,
            )
            if state.ndim == 2:
                state = state[:, None]
        return condition, state, mask[:, None, None]

    def forward(self, examples=None, **kwargs):
        condition, state, mask = self._encode_condition(examples)
        with torch.autocast(condition.device.type, dtype=self._action_train_dtype):
            actions = torch.as_tensor(
                np.asarray([example["action"] for example in examples]), device=condition.device, dtype=condition.dtype,
            )[:, -(self.future_action_window_size + 1):]
            repeats = self.config.framework.action_model.get("repeated_diffusion_steps", 4)
            loss = self.action_model(
                condition.repeat(repeats, 1, 1), actions.repeat(repeats, 1, 1),
                state.repeat(repeats, 1, 1) if state is not None else None,
                encoder_attention_mask=mask.repeat(repeats, 1, 1, 1),
            )
        return {"action_loss": loss}

    @torch.inference_mode()
    def predict_action(self, examples, **kwargs):
        if not isinstance(examples, list):
            examples = [examples]
        condition, state, mask = self._encode_condition(examples)
        with torch.autocast(condition.device.type, dtype=torch.float32):
            actions = self.action_model.predict_action(
                condition, state, encoder_attention_mask=mask, num_loops=kwargs.get("num_loops"),
                **{key: value for key, value in kwargs.items() if key.startswith("loopcd_")},
            )
        return {"normalized_actions": actions.cpu().float().numpy()}
