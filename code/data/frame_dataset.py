from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class FrameDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        image_size: int = 224,
        allowed_domains: tuple[str, ...] | None = None,
    ):
        self.csv_path = Path(csv_path)
        with open(self.csv_path, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if allowed_domains is not None:
            rows = [row for row in rows if row["domain"] in allowed_domains]
        self.records = rows
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        row = self.records[index]
        image = Image.open(row["abs_path"]).convert("RGB")
        return {
            "image": self.transform(image),
            "domain": row["domain"],
            "task": row["task"],
            "episode_id": str(row["episode_id"]),
            "frame_idx": int(row["frame_idx"]),
            "phase": row["phase"] if row.get("phase") else "unknown",
            "abs_path": row["abs_path"],
        }
