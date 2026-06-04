import argparse
import csv
import json
from pathlib import Path

import cv2


def load_task_names(selected_tasks_json: Path | None, task_names: list[str]) -> list[str]:
    loaded = []
    if selected_tasks_json is not None:
        with selected_tasks_json.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        loaded.extend(item["task_name"] for item in payload.get("selected_tasks", []))
    loaded.extend(task_names)
    deduped = []
    seen = set()
    for task_name in loaded:
        if task_name not in seen:
            deduped.append(task_name)
            seen.add(task_name)
    return deduped


def sample_frame_indices(frame_count: int, frames_per_episode: int) -> list[int]:
    if frame_count <= 0:
        return []
    if frame_count <= frames_per_episode:
        return list(range(frame_count))
    if frames_per_episode == 1:
        return [frame_count // 2]
    return [
        round(index * (frame_count - 1) / (frames_per_episode - 1))
        for index in range(frames_per_episode)
    ]


def list_episode_videos(task_video_dir: Path, filename_prefix: str | None) -> list[Path]:
    videos = sorted(task_video_dir.glob("*.mp4"))
    if filename_prefix is None:
        return videos
    return [video for video in videos if video.name.startswith(filename_prefix)]


def resize_frame(frame, image_size: int):
    return cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)


def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    frames_per_episode: int,
    image_size: int,
    max_seconds: float | None,
) -> list[dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0

    if max_seconds is not None:
        capped_frame_count = min(frame_count, max(1, int(max_seconds * fps)))
    else:
        capped_frame_count = frame_count

    frame_indices = sample_frame_indices(capped_frame_count, frames_per_episode)
    saved_rows = []

    for local_index, frame_index in enumerate(frame_indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        resized = resize_frame(frame, image_size)
        output_path = output_dir / f"{local_index:04d}.png"
        output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), resized)
        saved_rows.append(
            {
                "frame_idx": local_index,
                "source_frame_idx": frame_index,
                "source_time_sec": frame_index / fps,
                "abs_path": str(output_path.resolve()),
            }
        )

    capture.release()
    return saved_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract uniformly sampled frames from RoboCasa rollout videos."
    )
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--metadata-csv", required=True, type=Path)
    parser.add_argument("--selected-tasks-json", type=Path, default=None)
    parser.add_argument("--task-name", action="append", default=[])
    parser.add_argument("--frames-per-episode", type=int, default=10)
    parser.add_argument("--max-episodes-per-task", type=int, default=25)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--filename-prefix", type=str, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()

    task_names = load_task_names(args.selected_tasks_json, args.task_name)
    if not task_names:
        raise ValueError("No task names provided.")

    video_root = args.eval_dir / "videos"
    rows = []

    for task_name in task_names:
        task_video_dir = video_root / task_name
        videos = list_episode_videos(task_video_dir, args.filename_prefix)[: args.max_episodes_per_task]
        for video_path in videos:
            episode_id = video_path.stem
            output_dir = args.output_root / task_name / episode_id
            saved_rows = extract_frames_from_video(
                video_path=video_path,
                output_dir=output_dir,
                frames_per_episode=args.frames_per_episode,
                image_size=args.image_size,
                max_seconds=args.max_seconds,
            )
            for row in saved_rows:
                rows.append(
                    {
                        "task": task_name,
                        "episode_id": episode_id,
                        "frame_idx": row["frame_idx"],
                        "source_frame_idx": row["source_frame_idx"],
                        "source_time_sec": row["source_time_sec"],
                        "source_video": str(video_path.resolve()),
                        "abs_path": row["abs_path"],
                        "domain": "robot",
                        "phase": "unknown",
                    }
                )

    args.metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.metadata_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "task",
                "episode_id",
                "frame_idx",
                "source_frame_idx",
                "source_time_sec",
                "source_video",
                "abs_path",
                "domain",
                "phase",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Extracted {len(rows)} frames across {len(task_names)} tasks.")
    print(f"Metadata saved to {args.metadata_csv}")


if __name__ == "__main__":
    main()
