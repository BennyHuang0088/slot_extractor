from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from eval.common import infer_rows, load_checkpoint_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--frame-csv", default="data/meta/combined_frames.csv")
    parser.add_argument("--out", default="eval/results/retrieval.json")
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-human", type=int, default=1000)
    parser.add_argument("--max-robot", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--positive-mode",
        choices=("task", "task_map", "domain_any"),
        default="task",
        help="task requires exact task match; task_map uses --task-map-json; domain_any treats any robot as positive and is diagnostic only.",
    )
    parser.add_argument("--task-map-json", default=None)
    return parser.parse_args()


def resolve_under_slot_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return CODE_ROOT.parent / path


def load_rows(csv_path: str | Path) -> list[dict]:
    with open(resolve_under_slot_root(csv_path), "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sample_domain(rows: list[dict], domain: str, max_count: int, seed: int) -> list[dict]:
    domain_rows = [row for row in rows if row["domain"] == domain]
    rng = random.Random(seed + (0 if domain == "human" else 1000))
    rng.shuffle(domain_rows)
    return domain_rows[: min(max_count, len(domain_rows))]


def load_task_map(path: str | Path | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    with open(resolve_under_slot_root(path), "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {str(key): list(value) for key, value in raw.items()}


def positives_for_query(query: dict, robot_rows: list[dict], mode: str, task_map: dict[str, list[str]]) -> list[int]:
    if mode == "domain_any":
        return list(range(len(robot_rows)))
    if mode == "task":
        positive_tasks = {query["task"]}
    else:
        positive_tasks = set(task_map.get(query["task"], []))
    if query.get("phase", "unknown") != "unknown":
        return [index for index, row in enumerate(robot_rows) if row["task"] in positive_tasks and row.get("phase") == query.get("phase")]
    return [index for index, row in enumerate(robot_rows) if row["task"] in positive_tasks]


def normalize(features: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(features.float(), dim=-1)


def mean_pool_features(slot_sets: torch.Tensor) -> torch.Tensor:
    return normalize(slot_sets.mean(dim=1))


def patch_mean_features(patches: torch.Tensor) -> torch.Tensor:
    return normalize(patches.mean(dim=1))


def pairwise_cosine(query_features: torch.Tensor, gallery_features: torch.Tensor) -> torch.Tensor:
    return normalize(query_features) @ normalize(gallery_features).T


def chamfer_similarity(query_sets: torch.Tensor, gallery_sets: torch.Tensor) -> torch.Tensor:
    query_sets = normalize(query_sets)
    gallery_sets = normalize(gallery_sets)
    sims = []
    for query in query_sets:
        sim = torch.einsum("kd,gld->gkl", query, gallery_sets)
        forward = sim.max(dim=2).values.mean(dim=1)
        backward = sim.max(dim=1).values.mean(dim=1)
        sims.append((forward + backward) * 0.5)
    return torch.stack(sims, dim=0)


def hungarian_similarity(query_sets: torch.Tensor, gallery_sets: torch.Tensor) -> torch.Tensor:
    query_sets = normalize(query_sets)
    gallery_sets = normalize(gallery_sets)
    all_scores = []
    for query in query_sets:
        scores = []
        for gallery in gallery_sets:
            sim = (query @ gallery.T).cpu().numpy()
            rows, cols = linear_sum_assignment(-sim)
            scores.append(float(sim[rows, cols].mean()))
        all_scores.append(torch.tensor(scores, dtype=torch.float32))
    return torch.stack(all_scores, dim=0)


def evaluate_scores(scores: torch.Tensor, positives: list[list[int]], ks: tuple[int, ...] = (1, 5)) -> dict:
    valid_indices = [index for index, positive in enumerate(positives) if positive]
    if not valid_indices:
        return {"num_queries": 0, "skipped_queries": len(positives), "acc": {f"acc@{k}": None for k in ks}, "mean_positive_rank": None}
    sorted_indices = scores.argsort(dim=1, descending=True)
    acc = {}
    ranks = []
    for query_index in valid_indices:
        positive_set = set(positives[query_index])
        ranking = sorted_indices[query_index].tolist()
        positive_ranks = [rank for rank, gallery_index in enumerate(ranking, start=1) if gallery_index in positive_set]
        ranks.append(min(positive_ranks))
    for k in ks:
        hits = sum(rank <= k for rank in ranks)
        acc[f"acc@{k}"] = hits / len(ranks)
    return {
        "num_queries": len(valid_indices),
        "skipped_queries": len(positives) - len(valid_indices),
        "acc": acc,
        "mean_positive_rank": float(sum(ranks) / len(ranks)),
        "median_positive_rank": float(torch.median(torch.tensor(ranks, dtype=torch.float32))),
    }


def label_summary(rows: list[dict]) -> dict:
    return {
        "domains": dict(Counter(row["domain"] for row in rows)),
        "tasks_by_domain": {
            domain: dict(Counter(row["task"] for row in rows if row["domain"] == domain))
            for domain in sorted({row["domain"] for row in rows})
        },
        "phases": dict(Counter(row.get("phase", "unknown") for row in rows)),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    rows = load_rows(args.frame_csv)
    human_rows = sample_domain(rows, "human", args.max_human, args.seed)
    robot_rows = sample_domain(rows, "robot", args.max_robot, args.seed)
    if not human_rows or not robot_rows:
        raise RuntimeError("retrieval needs both human and robot rows")

    task_map = load_task_map(args.task_map_json)
    positives = [positives_for_query(row, robot_rows, args.positive_mode, task_map) for row in human_rows]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint_model(args.ckpt, device=device, config_path=args.config)
    query_outputs = infer_rows(
        model,
        human_rows,
        device=device,
        batch_size=args.batch_size,
        image_size=args.image_size,
        need_patches=True,
    )
    gallery_outputs = infer_rows(
        model,
        robot_rows,
        device=device,
        batch_size=args.batch_size,
        image_size=args.image_size,
        need_patches=True,
    )

    scores = {
        "slot_mean": pairwise_cosine(mean_pool_features(query_outputs["slots"]), mean_pool_features(gallery_outputs["slots"])),
        "patch_mean": pairwise_cosine(patch_mean_features(query_outputs["patches"]), patch_mean_features(gallery_outputs["patches"])),
        "slot_chamfer": chamfer_similarity(query_outputs["slots"], gallery_outputs["slots"]),
        "slot_hungarian": hungarian_similarity(query_outputs["slots"], gallery_outputs["slots"]),
    }
    metrics = {name: evaluate_scores(score, positives) for name, score in scores.items()}

    result = {
        "ckpt": str(args.ckpt),
        "frame_csv": str(args.frame_csv),
        "positive_mode": args.positive_mode,
        "task_map_json": str(args.task_map_json) if args.task_map_json else None,
        "num_human": len(human_rows),
        "num_robot": len(robot_rows),
        "label_summary_all": label_summary(rows),
        "label_summary_eval": label_summary(human_rows + robot_rows),
        "positive_query_count": sum(bool(item) for item in positives),
        "metrics": metrics,
        "caveat": None,
    }
    if result["positive_query_count"] == 0:
        result["caveat"] = (
            "No valid human->robot positives under the chosen label rule. "
            "Current metadata has human task=basic_pick_place and robot task names are GR1 task paths; "
            "provide --task-map-json or use --positive-mode domain_any only as a diagnostic sanity check."
        )
    elif args.positive_mode == "domain_any":
        result["caveat"] = "domain_any makes every robot frame positive; retrieval accuracy is not evidence for cross-task alignment."

    out_path = resolve_under_slot_root(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print(json.dumps({"positive_query_count": result["positive_query_count"], "metrics": metrics, "caveat": result["caveat"]}, indent=2))
    print(f"wrote_json={out_path}")


if __name__ == "__main__":
    main()
