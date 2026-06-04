import argparse
import csv
from pathlib import Path

import cv2
import h5py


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


def read_instruction(hdf5_path: Path) -> str:
    with h5py.File(hdf5_path, "r") as root:
        llm_type = root.attrs.get("llm_type", "")
        if llm_type == "reversible":
            direction = root.attrs.get("which_llm_description", "1")
            key = "llm_description" if direction == "1" else "llm_description2"
            instruction = root.attrs.get(key, "")
        else:
            instruction = root.attrs.get("llm_description", "")
    return str(instruction).lower().strip(".")


def center_crop_square(frame):
    height, width = frame.shape[:2]
    crop_size = min(height, width)
    top = (height - crop_size) // 2
    left = (width - crop_size) // 2
    return frame[top : top + crop_size, left : left + crop_size]


def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    frames_per_episode: int,
    image_size: int,
) -> list[dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = sample_frame_indices(frame_count, frames_per_episode)
    rows = []

    for local_index, frame_index in enumerate(frame_indices):
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{local_index:04d}.png"
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        square = center_crop_square(frame)
        resized = cv2.resize(square, (image_size, image_size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(output_path), resized)
        rows.append(
            {
                "frame_idx": local_index,
                "source_frame_idx": frame_index,
                "abs_path": str(output_path.resolve()),
            }
        )
    capture.release()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract uniformly sampled frames from EgoDex episode videos."
    )
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--metadata-csv", required=True, type=Path)
    parser.add_argument("--frames-per-episode", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    hdf5_files = sorted(args.raw_dir.glob("*.hdf5"), key=lambda path: int(path.stem))
    if args.limit is not None:
        hdf5_files = hdf5_files[: args.limit]

    rows = []
    for hdf5_path in hdf5_files:
        mp4_path = hdf5_path.with_suffix(".mp4")
        if not mp4_path.exists():
            continue
        episode_id = hdf5_path.stem
        instruction = read_instruction(hdf5_path)
        output_dir = args.output_root / episode_id
        saved_rows = extract_frames_from_video(
            video_path=mp4_path,
            output_dir=output_dir,
            frames_per_episode=args.frames_per_episode,
            image_size=args.image_size,
        )
        for row in saved_rows:
            rows.append(
                {
                    "episode_id": episode_id,
                    "frame_idx": row["frame_idx"],
                    "source_frame_idx": row["source_frame_idx"],
                    "source_hdf5": str(hdf5_path.resolve()),
                    "source_video": str(mp4_path.resolve()),
                    "instruction": instruction,
                    "abs_path": row["abs_path"],
                    "domain": "human",
                    "phase": "unknown",
                }
            )

    args.metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.metadata_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "episode_id",
                "frame_idx",
                "source_frame_idx",
                "source_hdf5",
                "source_video",
                "instruction",
                "abs_path",
                "domain",
                "phase",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Extracted {len(rows)} human frames from {len(hdf5_files)} episodes.")
    print(f"Metadata saved to {args.metadata_csv}")


if __name__ == "__main__":
    main()
