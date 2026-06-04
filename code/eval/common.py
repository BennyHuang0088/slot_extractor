from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from torchvision import transforms

CODE_ROOT = Path(__file__).resolve().parents[1]
SLOT_ROOT = Path(os.environ.get("SLOT_ROOT", CODE_ROOT.parent))
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.dinosaur import DINOSAURConfig, DINOSAURModel


def resolve_path(path_value: str | Path, root: Path, old_roots: tuple[str, ...]) -> Path:
    path_text = str(path_value)
    for old_root in old_roots:
        if path_text.startswith(old_root):
            path_text = str(root / Path(path_text).relative_to(old_root))
    path = Path(path_text)
    return path if path.is_absolute() else root / path


def resolve_model_config(config: dict) -> dict:
    model_config = dict(config["model"] if "model" in config else config)
    ckpt_root = Path(os.environ.get("CKPT_ROOT", SLOT_ROOT.parent / "ckpts"))
    model_config["dinov2_path"] = str(
        resolve_path(
            model_config["dinov2_path"],
            ckpt_root,
            (
                "/home/kding/data/kding/locomotion/htc/ckpts",
                "/data/kding/locomotion/htc/ckpts",
            ),
        )
    )
    return model_config


def read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_checkpoint_model(
    ckpt_path: str | Path,
    device: torch.device,
    config_path: str | Path | None = None,
) -> tuple[DINOSAURModel, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    config = ckpt.get("config")
    if config is None:
        if config_path is None:
            raise ValueError("checkpoint has no config; pass --config")
        import yaml

        with open(config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    model_config = resolve_model_config(config)
    model = DINOSAURModel(DINOSAURConfig(**model_config)).to(device)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    bad_missing = [key for key in missing if not key.startswith("backbone.model.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"bad checkpoint load missing={bad_missing[:10]} unexpected={unexpected[:10]}")
    model.eval()
    model.dinov2.eval()
    return model, config


def build_image_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def batch_iter(items: list, batch_size: int) -> Iterable[list]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def infer_rows(
    model: DINOSAURModel,
    rows: list[dict],
    device: torch.device,
    batch_size: int = 32,
    image_size: int = 224,
    need_patches: bool = False,
) -> dict[str, torch.Tensor]:
    transform = build_image_transform(image_size)
    all_slots: list[torch.Tensor] = []
    all_patches: list[torch.Tensor] = []
    all_paths: list[str] = []
    with torch.no_grad():
        for batch_rows in batch_iter(rows, batch_size):
            images = []
            for row in batch_rows:
                image = Image.open(row["abs_path"]).convert("RGB")
                images.append(transform(image))
                all_paths.append(row["abs_path"])
            image_batch = torch.stack(images, dim=0).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(image_batch)
            all_slots.append(outputs["slots"].detach().float().cpu())
            if need_patches:
                all_patches.append(outputs["target"].detach().float().cpu())
    result = {"paths": all_paths, "slots": torch.cat(all_slots, dim=0)}
    if need_patches:
        result["patches"] = torch.cat(all_patches, dim=0)
    return result


def summarize(values: list[float]) -> dict[str, float | int]:
    tensor = torch.as_tensor(values, dtype=torch.float32)
    quantiles = torch.quantile(tensor, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))
    return {
        "count": int(tensor.numel()),
        "mean": float(tensor.mean()),
        "std": float(tensor.std(unbiased=False)),
        "min": float(tensor.min()),
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "max": float(tensor.max()),
    }
