import argparse
import json
from pathlib import Path

import h5py


def visit_group(group: h5py.Group, prefix: str = "") -> list[dict]:
    rows = []
    for key in sorted(group.keys()):
        item = group[key]
        item_path = f"{prefix}/{key}"
        if isinstance(item, h5py.Group):
            rows.append({"path": item_path, "type": "group"})
            rows.extend(visit_group(item, item_path))
        else:
            rows.append(
                {
                    "path": item_path,
                    "type": "dataset",
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect EgoDex HDF5 structure.")
    parser.add_argument("--hdf5-path", required=True, type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    with h5py.File(args.hdf5_path, "r") as root:
        payload = {
            "hdf5_path": str(args.hdf5_path.resolve()),
            "sibling_mp4_exists": args.hdf5_path.with_suffix(".mp4").exists(),
            "attrs": {key: str(value) for key, value in root.attrs.items()},
            "items": visit_group(root),
        }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
