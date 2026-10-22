"""Pure-vision PI policy: full-depth encoder features condition aligned action blocks."""

from contextlib import nullcontext
from typing import Dict, List

import numpy as np
import torch

from hivebench.model.framework.base_framework import baseframework
from hivebench.model.framework.VisionGR00T import _build_vision_encoder
from hivebench.model.modules.action_model.PI_ActionHeader import get_action_model
from hivebench.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("VisionPI")
class VisionPI(baseframework):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_model_name = config.framework.get("vision_model", "dinov2_base")
        self.vision_encoder = _build_vision_encoder(self.vision_model_name)
        if not all(hasattr(self.vision_encoder, name) for name in (
            "get_layerwise_metadata", "forward_intermediates", "get_output_norm",
        )):
            raise NotImplementedError(
                f"{self.vision_model_name} must implement get_layerwise_metadata(), "
                "forward_intermediates() and get_output_norm() for VisionPI."
            )
        metadata = self.vision_encoder.get_layerwise_metadata()
        self.vision_depth = int(metadata["num_layers"])
        self.vision_dim = int(metadata["feature_dim"])

        action_config = config.framework.action_model
        diffusion_config = action_config.diffusion_model_cfg
        requested_depth = diffusion_config.get("num_layers", None)
        if requested_depth is not None and requested_depth != self.vision_depth:
            raise ValueError(
                f"Action depth {requested_depth} must match encoder depth {self.vision_depth}; use num_layers=null."
            )
        if config.datasets.vla_data.get("include_state", False) not in (False, "False", None):
            raise ValueError("VisionPI requires datasets.vla_data.include_state=false.")
        # 保留视觉原生维度，由各 cross-attention 的 K/V 线性层完成与 Q 的维度对齐。
        action_config.hidden_size = self.vision_dim
        diffusion_config.cross_attention_dim = self.vision_dim
        diffusion_config.num_layers = self.vision_depth
        diffusion_config.interleave_self_attention = diffusion_config.get("interleave_self_attention", False)
        # 将自动解析的结构写回配置，现有 checkpoint 配置保存机制即可记录真实深度。
        config.framework.vision_depth = self.vision_depth
        config.framework.vision_dim = self.vision_dim
        config.framework.vision_layer_definition = metadata["layer_definition"]
        self.action_model = get_action_model(config, self.vision_encoder.get_output_norm())
        self.future_action_window_size = action_config.future_action_window_size
        self.repeated_diffusion_steps = int(action_config.get("repeated_diffusion_steps", 4))
        if self.repeated_diffusion_steps <= 0:
            raise ValueError("repeated_diffusion_steps must be positive.")
        checkpointing = bool(config.trainer.get("enable_gradient_checkpointing", False))
        self.action_model.model.gradient_checkpointing = checkpointing
        freeze_modules = config.trainer.get("freeze_modules", "") or ""
        if checkpointing and "vision_encoder" not in [name.strip() for name in freeze_modules.split(",")]:
            backbone = getattr(self.vision_encoder, "model", getattr(self.vision_encoder, "body", None))
            if backbone is not None and hasattr(backbone, "gradient_checkpointing_enable"):
                backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            elif backbone is not None and hasattr(backbone, "use_activation_checkpointing"):
                backbone.use_activation_checkpointing = True
            # VGGT-Ω 当前原生 aggregator 未实现 checkpoint 开关；动作专家的开关仍生效。
        print(
            f"[VisionPI] encoder={self.vision_model_name}, "
            f"aligned_depth={self.vision_depth}, vision_dim={self.vision_dim}, "
            f"interleave_self_attention={diffusion_config.interleave_self_attention}, "
            f"gradient_checkpointing={checkpointing}"
        )

    def train(self, mode=True):
        super().train(mode)
        if not any(parameter.requires_grad for parameter in self.vision_encoder.parameters()):
            self.vision_encoder.eval()
        return self

    def _action_autocast(self):
        device = next(self.action_model.parameters()).device
        # 与 CLIPGR00T 一致：覆盖训练器外层 BF16，动作分支使用 FP32。
        return torch.autocast(
            device_type=device.type, dtype=torch.float32, enabled=device.type == "cuda",
        )

    def _encode_images(self, batch_images: List[List]) -> List[torch.Tensor]:
        if not batch_images:
            raise ValueError("VisionPI requires a nonempty image batch.")
        batch_images = [list(images) if isinstance(images, (list, tuple)) else [images] for images in batch_images]
        batch_size, views = len(batch_images), len(batch_images[0])
        if views == 0 or any(len(images) != views for images in batch_images):
            raise ValueError("Every sample must contain the same nonzero number of camera views.")
        frozen = not any(parameter.requires_grad for parameter in self.vision_encoder.parameters())
        if frozen:
            self.vision_encoder.eval()
        # 训练时用 no_grad 而非 inference_mode，输出仍可用于动作专家参数的反向传播。
        with torch.no_grad() if frozen else nullcontext():
            pixels = self.vision_encoder.prepare_dino_input(batch_images)
            parameter = next(self.vision_encoder.parameters())
            pixels = pixels.to(dtype=parameter.dtype)
            features = self.vision_encoder.forward_intermediates(pixels)
        if not isinstance(features, (list, tuple)) or len(features) != self.vision_depth:
            raise ValueError(f"Expected {self.vision_depth} visual layer tensors.")
        shape = None
        for index, feature in enumerate(features):
            if not isinstance(feature, torch.Tensor) or feature.ndim != 3:
                raise ValueError(f"Visual layer {index} must be a [batch, patches, channels] tensor.")
            if (
                feature.shape[0] != batch_size * views or feature.shape[1] == 0
                or feature.shape[-1] != self.vision_dim or (shape is not None and feature.shape != shape)
            ):
                raise ValueError(f"Visual layer {index} has incompatible shape {tuple(feature.shape)}.")
            shape = feature.shape
        # 独立 LN 必须位于 encoder 的 no_grad 作用域外；相机只沿 token 维拼接。
        with self._action_autocast():
            return [
                norm(feature.float()).reshape(batch_size, views * feature.shape[1], self.vision_dim)
                for norm, feature in zip(self.action_model.vision_condition_norms, features)
            ]

    def _build_condition(self, examples: List[dict]):
        # 多任务子类可追加文本条件；纯视觉路径不使用条件 mask。
        return self._encode_images([example["image"] for example in examples]), None

    def forward(self, examples: List[dict] = None, **kwargs) -> Dict:
        if not examples:
            raise ValueError("VisionPI requires nonempty examples.")
        if any("state" in example for example in examples):
            raise ValueError("PI policies do not support state; remove state from examples.")
        features, encoder_attention_mask = self._build_condition(examples)
        with self._action_autocast():
            actions = torch.as_tensor(
                np.asarray([example["action"] for example in examples]),
                device=features[0].device, dtype=torch.float32,
            )
            horizon = self.future_action_window_size + 1
            if actions.ndim != 3 or actions.shape[1] < horizon:
                raise ValueError(f"Training samples must contain at least {horizon} action steps.")
            actions = actions[:, -horizon:, :].repeat(self.repeated_diffusion_steps, 1, 1)
            features = [feature.repeat(self.repeated_diffusion_steps, 1, 1) for feature in features]
            if encoder_attention_mask is not None:
                encoder_attention_mask = encoder_attention_mask.repeat(self.repeated_diffusion_steps, 1, 1)
            loss = self.action_model(features, actions, encoder_attention_mask=encoder_attention_mask)
        return {"action_loss": loss}

    @torch.inference_mode()
    def predict_action(self, examples: List[dict] = None, **kwargs) -> Dict:
        if not isinstance(examples, list):
            examples = [examples]
        if not examples or any(example is None for example in examples):
            raise ValueError("VisionPI requires nonempty examples.")
        if any("state" in example for example in examples):
            raise ValueError("PI policies do not support state; remove state from examples.")
        features, encoder_attention_mask = self._build_condition(examples)
        with self._action_autocast():
            actions = self.action_model.predict_action(features, encoder_attention_mask=encoder_attention_mask)
        return {"normalized_actions": actions.detach().cpu().float().numpy()}
