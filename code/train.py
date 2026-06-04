from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from data.balanced_sampler import build_domain_balanced_sampler
from data.frame_dataset import FrameDataset
from models.dinosaur import DINOSAURConfig, DINOSAURModel


def get_slot_root() -> Path:
    return Path(os.environ.get("SLOT_ROOT", Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    slot_root = get_slot_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(slot_root / "code" / "configs" / "slot8_d256.yaml"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--tensorboard", action="store_true")
    return parser.parse_args()


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def remap_root(path_value: str, old_root: str, new_root: Path) -> str:
    if path_value.startswith(old_root):
        return str(new_root / Path(path_value).relative_to(old_root))
    return path_value


def resolve_path(path_value: str, root: Path, old_roots: tuple[str, ...]) -> str:
    resolved = path_value
    for old_root in old_roots:
        resolved = remap_root(resolved, old_root, root)
    path = Path(resolved)
    if path.is_absolute():
        return str(path)
    return str(root / path)


def resolve_config_paths(config: dict) -> dict:
    slot_root = get_slot_root()
    ckpt_root = Path(
        os.environ.get(
            "CKPT_ROOT",
            slot_root.parent / "ckpts",
        )
    )
    config["model"]["dinov2_path"] = resolve_path(
        config["model"]["dinov2_path"],
        ckpt_root,
        (
            "/home/kding/data/kding/locomotion/htc/ckpts",
            "/data/kding/locomotion/htc/ckpts",
        ),
    )
    for section, key in (
        ("data", "combined_csv"),
        ("output", "ckpt_dir"),
        ("output", "log_dir"),
        ("output", "viz_dir"),
    ):
        config[section][key] = resolve_path(
            config[section][key],
            slot_root,
            (
                "/home/kding/data/kding/locomotion/htc/slot_extractor",
                "/data/kding/locomotion/htc/slot_extractor",
            ),
        )
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_scheduler(optimizer: AdamW, warmup_steps: int, total_steps: int) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def compute_slot_entropy(slot_attn: torch.Tensor) -> torch.Tensor:
    distribution = slot_attn.mean(dim=(0, 2))
    return -(distribution * (distribution + 1e-8).log()).sum()


def compute_patch_entropy(slot_attn: torch.Tensor) -> torch.Tensor:
    return -(slot_attn * (slot_attn + 1e-8).log()).sum(dim=1).mean()


def compute_mean_max_mass(slot_attn: torch.Tensor) -> torch.Tensor:
    return slot_attn.max(dim=1).values.mean()


def compute_domain_ratio(domains: list[str]) -> tuple[float, float]:
    total = len(domains)
    robot_ratio = sum(domain == "robot" for domain in domains) / total
    human_ratio = sum(domain == "human" for domain in domains) / total
    return robot_ratio, human_ratio


def denormalize(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor((0.485, 0.456, 0.406), device=images.device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0.0, 1.0)


def save_slot_viz(
    images: torch.Tensor,
    slot_attn: torch.Tensor,
    viz_dir: Path,
    step: int,
    image_size: int,
) -> list[Path]:
    viz_dir.mkdir(parents=True, exist_ok=True)
    images = denormalize(images.detach().cpu())
    patch_grid_size = int(math.sqrt(slot_attn.shape[-1]))
    slot_attn = slot_attn.detach().cpu().reshape(
        slot_attn.shape[0], slot_attn.shape[1], patch_grid_size, patch_grid_size
    )

    saved_paths: list[Path] = []
    num_samples = min(4, images.shape[0])
    for sample_index in range(num_samples):
        figure, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes = axes.flatten()
        base_image = images[sample_index].permute(1, 2, 0).numpy()
        hard_assignment = slot_attn[sample_index].argmax(dim=0).numpy()
        max_confidence = slot_attn[sample_index].max(dim=0).values.numpy()

        axes[0].imshow(base_image)
        axes[0].set_title("image")
        axes[0].axis("off")

        axes[1].imshow(hard_assignment, cmap="tab20", vmin=0, vmax=slot_attn.shape[1] - 1)
        axes[1].set_title("argmax slot id")
        axes[1].axis("off")

        axes[2].imshow(max_confidence, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[2].set_title("max slot prob")
        axes[2].axis("off")

        axes[3].text(
            0.05,
            0.95,
            (
                f"mean max prob: {max_confidence.mean():.3f}\n"
                f"max prob p95: {torch.tensor(max_confidence).quantile(0.95).item():.3f}"
            ),
            va="top",
            ha="left",
            fontsize=11,
        )
        axes[3].axis("off")

        for slot_index in range(slot_attn.shape[1]):
            hard_mask = (hard_assignment == slot_index).astype(float)
            hard_mask = torch.nn.functional.interpolate(
                torch.tensor(hard_mask)[None, None, ...],
                size=(image_size, image_size),
                mode="nearest",
            ).squeeze().numpy()
            slot_prob = slot_attn[sample_index, slot_index].numpy()
            axes[slot_index + 4].imshow(base_image)
            axes[slot_index + 4].imshow(hard_mask, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            axes[slot_index + 4].set_title(
                f"slot {slot_index} area={hard_mask.mean():.2f}\nsoft_mean={slot_prob.mean():.3f}"
            )
            axes[slot_index + 4].axis("off")

        figure.tight_layout()
        output_path = viz_dir / f"step_{step:06d}_sample_{sample_index}.png"
        figure.savefig(output_path, dpi=150)
        saved_paths.append(output_path)
        plt.close(figure)
    return saved_paths


def save_checkpoint(
    model: DINOSAURModel,
    optimizer: AdamW,
    scheduler: LambdaLR,
    config: dict,
    ckpt_path: Path,
    step: int,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_state_dict = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("backbone.model.")
    }
    torch.save(
        {
            "step": step,
            "state_dict": trainable_state_dict,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config,
            "state_dict_type": "trainable_without_frozen_dinov2",
        },
        ckpt_path,
    )


def append_metrics(loss_file: Path, metrics: dict[str, float]) -> None:
    is_new_file = not loss_file.exists()
    with open(loss_file, "a", encoding="utf-8") as handle:
        if is_new_file:
            handle.write(
                "step\tepoch\tloss\tslot_usage_entropy\tpatch_entropy\t"
                "mean_max_mass\trobot_ratio\thuman_ratio\tlr\n"
            )
        handle.write(
            f"{int(metrics['step'])}\t{int(metrics['epoch'])}\t{metrics['loss']:.8f}\t"
            f"{metrics['slot_usage_entropy']:.8f}\t{metrics['patch_entropy']:.8f}\t"
            f"{metrics['mean_max_mass']:.8f}\t{metrics['robot_ratio']:.8f}\t"
            f"{metrics['human_ratio']:.8f}\t{metrics['lr']:.8e}\n"
        )


def create_summary_writer(log_dir: Path, enabled: bool):
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        print(f"tensorboard_disabled reason={exc}")
        return None
    return SummaryWriter(log_dir=str(log_dir))


def main() -> None:
    args = parse_args()
    config = resolve_config_paths(load_yaml(args.config))
    set_seed(int(config["train"]["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if str(config["train"]["amp_dtype"]).lower() == "bfloat16" else torch.float16
    dry_run_steps = args.dry_run_steps or int(config["train"].get("dry_run_steps", 100))
    is_dry_run = args.dry_run or args.dry_run_steps is not None

    dataset = FrameDataset(
        csv_path=config["data"]["combined_csv"],
        image_size=int(config["data"]["image_size"]),
    )
    sampler = build_domain_balanced_sampler(dataset.records)
    num_workers = int(os.environ.get("SLOT_NUM_WORKERS", config["data"]["num_workers"]))
    batch_size = int(config["data"]["batch_size"])
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=bool(config["data"]["pin_memory"]),
        drop_last=bool(config["data"].get("drop_last", True)),
    )

    model = DINOSAURModel(DINOSAURConfig(**config["model"])).to(device)
    model.train()
    model.dinov2.eval()
    print(
        "model_target="
        f"DINOv2 hidden_states[{config['model']['patch_layer_index']}] "
        "without CLS token"
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        trainable_parameters,
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    steps_per_epoch = len(dataloader)
    full_train_steps = steps_per_epoch * int(config["train"]["epochs"])
    total_steps = dry_run_steps if is_dry_run else full_train_steps
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=int(config["train"]["warmup_steps"]),
        total_steps=total_steps,
    )

    log_dir = Path(config["output"]["log_dir"])
    viz_dir = Path(config["output"]["viz_dir"])
    ckpt_dir = Path(config["output"]["ckpt_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    run_name = "dry_run" if is_dry_run else "train"
    loss_file = log_dir / f"{run_name}_losses.tsv"
    if loss_file.exists():
        loss_file.unlink()
    tensorboard_enabled = args.tensorboard or bool(config["train"].get("tensorboard", False))
    writer = create_summary_writer(log_dir, enabled=tensorboard_enabled)

    print(
        f"dataset_size={len(dataset)} steps_per_epoch={steps_per_epoch} "
        f"epochs={config['train']['epochs']} total_steps={total_steps} "
        f"batch_size={batch_size} num_workers={num_workers} device={device}"
    )

    global_step = 0
    should_stop = False

    for epoch in range(int(config["train"]["epochs"])):
        for batch in dataloader:
            images = batch["image"].to(device, non_blocking=True)
            domains = list(batch["domain"])

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                outputs = model(images)
                loss = outputs["loss"]

            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=float(config["train"]["grad_clip"]))
            optimizer.step()
            scheduler.step()

            global_step += 1
            loss_value = float(loss.detach().cpu())
            slot_entropy = float(compute_slot_entropy(outputs["slot_attn"]).detach().cpu())
            patch_entropy = float(compute_patch_entropy(outputs["slot_attn"]).detach().cpu())
            mean_max_mass = float(compute_mean_max_mass(outputs["slot_attn"]).detach().cpu())
            robot_ratio, human_ratio = compute_domain_ratio(domains)
            current_lr = scheduler.get_last_lr()[0]
            metrics = {
                "step": float(global_step),
                "epoch": float(epoch + 1),
                "loss": loss_value,
                "slot_usage_entropy": slot_entropy,
                "patch_entropy": patch_entropy,
                "mean_max_mass": mean_max_mass,
                "robot_ratio": robot_ratio,
                "human_ratio": human_ratio,
                "lr": current_lr,
            }
            append_metrics(loss_file, metrics)
            if writer is not None:
                writer.add_scalar("train/loss", loss_value, global_step)
                writer.add_scalar("train/slot_usage_entropy", slot_entropy, global_step)
                writer.add_scalar("train/patch_entropy", patch_entropy, global_step)
                writer.add_scalar("train/mean_max_mass", mean_max_mass, global_step)
                writer.add_scalar("train/robot_ratio", robot_ratio, global_step)
                writer.add_scalar("train/human_ratio", human_ratio, global_step)
                writer.add_scalar("train/lr", current_lr, global_step)

            if global_step == 1 or global_step % int(config["train"]["log_every"]) == 0:
                print(
                    f"epoch={epoch + 1} step={global_step}/{total_steps} loss={loss_value:.6f} "
                    f"slot_usage_entropy={slot_entropy:.4f} "
                    f"patch_entropy={patch_entropy:.4f} "
                    f"mean_max_mass={mean_max_mass:.4f} "
                    f"robot_ratio={robot_ratio:.3f} human_ratio={human_ratio:.3f} "
                    f"lr={current_lr:.6e}"
                )

            should_save_viz = (
                global_step == 1
                or global_step == total_steps
                or global_step % int(config["train"]["viz_every"]) == 0
            )
            if should_save_viz:
                saved_paths = save_slot_viz(
                    images=images,
                    slot_attn=outputs["slot_attn"],
                    viz_dir=viz_dir,
                    step=global_step,
                    image_size=int(config["data"]["image_size"]),
                )
                print(f"saved_viz step={global_step} count={len(saved_paths)} dir={viz_dir}")

            if global_step % int(config["train"]["ckpt_every"]) == 0:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    ckpt_path=ckpt_dir / f"step_{global_step:06d}.pt",
                    step=global_step,
                )

            if global_step >= total_steps:
                should_stop = True
                break
        if should_stop:
            break

    if is_dry_run:
        final_name = "dry_run_final.pt"
    elif args.max_steps is not None and global_step < full_train_steps:
        final_name = f"debug_step_{global_step:06d}.pt"
    else:
        final_name = "final.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        ckpt_path=ckpt_dir / final_name,
        step=global_step,
    )
    if writer is not None:
        writer.close()

    print(f"{run_name}_completed steps={global_step}")
    print(f"loss_log={loss_file}")
    print(f"viz_dir={viz_dir}")
    print(f"ckpt={ckpt_dir / final_name}")


if __name__ == "__main__":
    main()
