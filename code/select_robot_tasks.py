import argparse
import json
from pathlib import Path


def load_results(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_tasks(results: dict) -> list[dict]:
    tasks = results.get("tasks", {})
    normalized = []
    for task_name, success_rate in tasks.items():
        if isinstance(success_rate, (int, float)):
            normalized.append(
                {
                    "task_name": task_name,
                    "success_rate": float(success_rate),
                }
            )
    normalized.sort(key=lambda item: (-item["success_rate"], item["task_name"]))
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rank robot evaluation tasks by success rate."
    )
    parser.add_argument("--results-json", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-success-rate", type=float, default=60.0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    results = load_results(args.results_json)
    ranked_tasks = normalize_tasks(results)
    selected_tasks = [
        item for item in ranked_tasks if item["success_rate"] >= args.min_success_rate
    ][: args.top_k]

    payload = {
        "source_results_json": str(args.results_json.resolve()),
        "selection_criteria": {
            "top_k": args.top_k,
            "min_success_rate": args.min_success_rate,
        },
        "selected_tasks": selected_tasks,
        "all_ranked_tasks": ranked_tasks,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
