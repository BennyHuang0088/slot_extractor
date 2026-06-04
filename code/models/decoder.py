from __future__ import annotations

import torch
from torch import nn


class BroadcastDecoder(nn.Module):
    def __init__(
        self,
        slot_dim: int = 256,
        patch_dim: int = 1024,
        grid_size: int = 16,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.patch_dim = patch_dim
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size

        self.pos_grid = nn.Parameter(torch.randn(1, 1, self.num_patches, slot_dim))
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, patch_dim + 1),
        )

    def forward(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        slot_grid = slots.unsqueeze(2).expand(-1, -1, self.num_patches, -1)
        decoded = self.mlp(slot_grid + self.pos_grid)
        patch_features = decoded[..., :-1]
        alpha_logits = decoded[..., -1]
        alpha = alpha_logits.softmax(dim=1)
        reconstruction = (patch_features * alpha.unsqueeze(-1)).sum(dim=1)
        return reconstruction, alpha

