from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.optimize import linear_sum_assignment

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from eval.common import infer_rows, load_checkpoint_model, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--frame-csv", default="data/meta/combined_frames.csv")
    parser.add_argument("--out", default="eval/results/cross_frame_stability.json")
    parser.add_argument("--plot", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--episodes-per-domain", type=int, default=30)
    parser.add_argument("--gap", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_under_slot_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return CODE_ROOT.parent / path


def load_rows(csv_path: str | Path) -> list[dict]:
    with open(resolve_under_slot_root(csv_path), "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def group_episode_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["domain"], row["episode_id"])].append(row)
    for key in list(groups.keys()):
        groups[key] = sorted(groups[key], key=lambda item: int(item["frame_idx"]))
    return groups


def make_frame_pairs(rows: list[dict], episodes_per_domain: int, gap: int, seed: int) -> list[tuple[dict, dict]]:
    rng = random.Random(seed)
    groups = group_episode_rows(rows)
    pairs: list[tuple[dict, dict]] = []
    for domain in sorted({row["domain"] for row in rows}):
        candidates = []
        for (group_domain, episode_id), episode_rows in groups.items():
            if group_domain != domain:
                continue
            by_frame = {int(row["frame_idx"]): row for row in episode_rows}
            valid_starts = [frame_idx for frame_idx in by_frame if frame_idx + gap in by_frame]
            if valid_starts:
                candidates.append((episode_id, valid_starts, by_frame))
        rng.shuffle(candidates)
        for episode_id, valid_starts, by_frame in candidates[:episodes_per_domain]:
            start_frame = rng.choice(valid_starts)
            pairs.append((by_frame[start_frame], by_frame[start_frame + gap]))
    return pairs


def cosine_matrix(slots_a: torch.Tensor, slots_b: torch.Tensor) -> torch.Tensor:
    slots_a = torch.nn.functional.normalize(slots_a, dim=-1)
    slots_b = torch.nn.functional.normalize(slots_b, dim=-1)
    return slots_a @ slots_b.T


def hungarian_cosines(slots_a: torch.Tensor, slots_b: torch.Tensor) -> tuple[list[float], list[tuple[int, int]]]:
    similarity = cosine_matrix(slots_a, slots_b).cpu().numpy()
    row_indices, col_indices = linear_sum_assignment(-similarity)
    values = [float(similarity[row, col]) for row, col in zip(row_indices, col_indices, strict=True)]
    matches = [(int(row), int(col)) for row, col in zip(row_indices, col_indices, strict=True)]
    return values, matches


def save_histogram(values: list[float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.hist(values, bins=30, range=(-1.0, 1.0), alpha=0.85)
    plt.axvline(sum(values) / len(values), color="red", linestyle="--", label="mean")
    plt.xlabel("Hungarian matched slot cosine")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def verdict(mean_cosine: float) -> str:
    if mean_cosine >= 0.7:
        return "stable"
    if mean_cosine >= 0.4:
        return "borderline"
    return "unstable_v2_recommended"


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    rows = load_rows(args.frame_csv)
    pairs = make_frame_pairs(rows, args.episodes_per_domain, args.gap, args.seed)
    if not pairs:
        raise RuntimeError(f"no frame pairs found for gap={args.gap}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint_model(args.ckpt, device=device, config_path=args.config)

    flat_rows = [row for pair in pairs for row in pair]
    outputs = infer_rows(model, flat_rows, device=device, batch_size=args.batch_size, image_size=args.image_size)
    slots = outputs["slots"]

    all_values: list[float] = []
    by_domain: dict[str, list[float]] = defaultdict(list)
    pair_records = []
    for pair_index, (row_a, row_b) in enumerate(pairs):
        slots_a = slots[2 * pair_index]
        slots_b = slots[2 * pair_index + 1]
        values, matches = hungarian_cosines(slots_a, slots_b)
        all_values.extend(values)
        by_domain[row_a["domain"]].extend(values)
        pair_records.append(
            {
                "domain": row_a["domain"],
                "task": row_a["task"],
                "episode_id": row_a["episode_id"],
                "frame_idx_a": int(row_a["frame_idx"]),
                "frame_idx_b": int(row_b["frame_idx"]),
                "mean_cosine": float(sum(values) / len(values)),
                "matches": matches,
                "cosines": values,
                "path_a": row_a["abs_path"],
                "path_b": row_b["abs_path"],
            }
        )

    result = {
        "ckpt": str(args.ckpt),
        "frame_csv": str(args.frame_csv),
        "gap": args.gap,
        "episodes_per_domain": args.episodes_per_domain,
        "num_pairs": len(pairs),
        "overall": summarize(all_values),
        "by_domain": {domain: summarize(values) for domain, values in sorted(by_domain.items())},
        "verdict": verdict(float(sum(all_values) / len(all_values))),
        "pairs": pair_records,
    }

    out_path = resolve_under_slot_root(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    plot_path = resolve_under_slot_root(args.plot) if args.plot else out_path.with_suffix(".png")
    save_histogram(all_values, plot_path)

    print(json.dumps({key: result[key] for key in ("num_pairs", "overall", "by_domain", "verdict")}, indent=2))
    print(f"wrote_json={out_path}")
    print(f"wrote_plot={plot_path}")


if __name__ == "__main__":
    main()
