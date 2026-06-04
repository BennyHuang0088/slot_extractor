from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from data.balanced_sampler import build_domain_balanced_sampler
from data.frame_dataset import FrameDataset
from models.dinosaur import DINOSAURConfig, DINOSAURModel


def parse_args() -> argparse.Namespace:
    slot_root = Path(
        os.environ.get(
            "SLOT_ROOT",
            "/home/kding/data/kding/locomotion/htc/slot_extractor",
        )
    )
    ckpt_root = Path(
        os.environ.get(
            "CKPT_ROOT",
            "/home/kding/data/kding/locomotion/htc/ckpts",
        )
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dinov2-path",
        default=str(ckpt_root / "dinov2-large"),
    )
    parser.add_argument(
        "--csv-path",
        default=str(slot_root / "data" / "meta" / "combined_frames.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = FrameDataset(Path(args.csv_path))
    sample = dataset[0]
    assert sample["image"].shape == (3, 224, 224)
    sampler = build_domain_balanced_sampler(dataset.records, num_samples=128)
    weights = sampler.weights
    assert weights.shape[0] == len(dataset)

    model = DINOSAURModel(DINOSAURConfig(dinov2_path=args.dinov2_path)).to(device)
    model.train()

    batch = torch.randn(2, 3, 224, 224, device=device)
    outputs = model(batch)

    assert outputs["slots"].shape == (2, 8, 256), outputs["slots"].shape
    assert outputs["attn"].shape == (2, 8, 256), outputs["attn"].shape
    assert outputs["slot_attn"].shape == (2, 8, 256), outputs["slot_attn"].shape
    outputs["loss"].backward()

    for name, parameter in model.dinov2.named_parameters():
        assert not parameter.requires_grad, name

    print("dataset_size", len(dataset))
    print("sample_domain", sample["domain"])
    print("loss", float(outputs["loss"].detach().cpu()))
    print("smoketest_ok")


if __name__ == "__main__":
    main()
