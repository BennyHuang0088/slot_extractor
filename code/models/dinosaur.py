from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .decoder import BroadcastDecoder
from .dino_backbone import DINOBackboneConfig, FrozenDINOv2Backbone
from .slot_attention import SlotAttention


@dataclass
class DINOSAURConfig:
    dinov2_path: str
    patch_layer_index: int = -2
    num_slots: int = 8
    slot_dim: int = 256
    num_iterations: int = 3
    decoder_hidden_dim: int = 512
    image_size: int = 224
    patch_grid_size: int = 16
    slot_mlp_hidden_dim: int = 1024


class DINOSAURModel(nn.Module):
    def __init__(self, config: DINOSAURConfig):
        super().__init__()
        self.config = config

        self.backbone = FrozenDINOv2Backbone(
            DINOBackboneConfig(
                model_name_or_path=config.dinov2_path,
                patch_layer_index=config.patch_layer_index,
            )
        )
        patch_dim = self.backbone.hidden_size

        self.input_proj = nn.Linear(patch_dim, config.slot_dim)
        self.slot_attention = SlotAttention(
            num_slots=config.num_slots,
            dim=config.slot_dim,
            iters=config.num_iterations,
            hidden_dim=config.slot_mlp_hidden_dim,
        )
        self.decoder = BroadcastDecoder(
            slot_dim=config.slot_dim,
            patch_dim=patch_dim,
            grid_size=config.patch_grid_size,
            hidden_dim=config.decoder_hidden_dim,
        )

    @property
    def dinov2(self) -> nn.Module:
        return self.backbone.model

    def _compute_attention(
        self, projected_inputs: torch.Tensor, slots: torch.Tensor
    ) -> torch.Tensor:
        # This is a post-hoc approximation for visualization.
        # Lucidrains SlotAttention does not expose the internal final-iteration attention.
        normalized_inputs = self.slot_attention.norm_input(projected_inputs)
        keys = self.slot_attention.to_k(normalized_inputs)
        normalized_slots = self.slot_attention.norm_slots(slots)
        queries = self.slot_attention.to_q(normalized_slots)
        logits = torch.einsum("bkd,bnd->bkn", queries, keys) * self.slot_attention.scale
        return logits.softmax(dim=1)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            target = self.backbone(pixel_values)

        projected_inputs = self.input_proj(target)
        slots = self.slot_attention(projected_inputs)
        attention = self._compute_attention(projected_inputs, slots)
        reconstruction, decoder_attention = self.decoder(slots)
        loss = F.mse_loss(reconstruction, target)

        return {
            "loss": loss,
            "slots": slots,
            "attn": decoder_attention,
            "slot_attn": attention,  # Use this for Day 4 slot-mask visualization, not decoder alpha.
            "target": target,
            "recon": reconstruction,
        }
