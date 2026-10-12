"""Multi-task PI policy with frozen CLIP text tokens in every visual condition."""

from typing import List

import torch
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

from hivebench.model.framework.VisionPI import VisionPI
from hivebench.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("VisionCLIPPI")
class VisionCLIPPI(VisionPI):
    def __init__(self, config):
        super().__init__(config)
        self.clip_model_name = config.framework.get(
            "clip_model", config.framework.get("text_model", "openai/clip-vit-base-patch32")
        )
        config.framework.clip_model = self.clip_model_name
        self.text_tokenizer = CLIPTokenizer.from_pretrained(self.clip_model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(self.clip_model_name)
        self.text_encoder.requires_grad_(False)
        self.text_encoder.eval()
        self.text_dim = self.text_encoder.config.hidden_size
        # 只投影文本，视觉条件仍保持原生宽度；所有视觉层共享同一个文本 projector。
        self.text_projector = nn.Identity() if self.text_dim == self.vision_dim else nn.Linear(self.text_dim, self.vision_dim)
        print(f"[VisionCLIPPI] text_encoder={self.clip_model_name}, text_dim={self.text_dim}, frozen=True")

    def train(self, mode=True):
        super().train(mode)
        # 外层切回训练模式时，冻结的文本 encoder 仍保持确定性的 eval 行为。
        self.text_encoder.eval()
        return self

    def _encode_text(self, instructions: List[str], device: torch.device, dtype: torch.dtype):
        text_inputs = self.text_tokenizer(
            instructions, padding=True, truncation=True,
            max_length=self.text_encoder.config.max_position_embeddings, return_tensors="pt",
        )
        text_inputs = {key: value.to(device=device) for key, value in text_inputs.items()}
        self.text_encoder.eval()
        # 使用 no_grad 而非 inference_mode；projector 必须在此作用域外以保留训练梯度。
        with torch.no_grad():
            text_hidden = self.text_encoder(**text_inputs).last_hidden_state
        text_hidden = self.text_projector(text_hidden).to(dtype=dtype)
        return text_hidden, text_inputs["attention_mask"].bool()

    def _build_condition(self, examples: List[dict]):
        instructions = []
        for index, example in enumerate(examples):
            instruction = example.get("lang")
            if instruction is None or (isinstance(instruction, str) and not instruction.strip()):
                instruction = example.get("language")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"VisionCLIPPI sample {index} requires a nonempty lang or language string.")
            instructions.append(instruction)

        features = self._encode_images([example["image"] for example in examples])
        reference = features[0]
        text_hidden, text_mask = self._encode_text(instructions, reference.device, reference.dtype)
        # 每批文本只编码、投影一次；先合并相机，再向每层视觉条件追加同一文本序列。
        conditions = [torch.cat((feature, text_hidden), dim=1) for feature in features]
        visual_mask = torch.ones(reference.shape[:2], device=reference.device, dtype=torch.bool)
        valid_tokens = torch.cat((visual_mask, text_mask), dim=1).unsqueeze(1)
        # Diffusers 接收 additive mask，而不是 tokenizer 的 0/1 attention bias。
        encoder_attention_mask = torch.zeros(valid_tokens.shape, device=reference.device, dtype=reference.dtype)
        encoder_attention_mask.masked_fill_(~valid_tokens, torch.finfo(reference.dtype).min)
        return conditions, encoder_attention_mask
