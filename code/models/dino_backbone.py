from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from torch import nn

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

from transformers import AutoModel


@dataclass
class DINOBackboneConfig:
    model_name_or_path: str
    patch_layer_index: int = -2


class FrozenDINOv2Backbone(nn.Module):
    def __init__(self, config: DINOBackboneConfig):
        super().__init__()
        self.config = config
        self.model = AutoModel.from_pretrained(config.model_name_or_path)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=pixel_values, output_hidden_states=True)
        patch_tokens = outputs.hidden_states[self.config.patch_layer_index][:, 1:, :]
        return patch_tokens
