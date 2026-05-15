import argparse
import csv
from pathlib import Path

from PIL import Image

from src.config import DATASET_MANIFEST_PATH, DATA_DIR, IMAGE_EXTENSIONS, PROJECT_ROOT


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _contains_images(path: Path) -> bool:
    return any(
        file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
        for file_path in path.rglob("*")
    )


def find_class_dirs(data_dir: Path) -> list[Path]:
    """Find class folders, including repeated classes inside multiple dataset parts."""
    dataset_roots = sorted(
        path
        for path in data_dir.rglob("dataset")
        if path.is_dir() and any(child.is_dir() for child in path.iterdir())
    )
    search_roots = dataset_roots if dataset_roots else [data_dir]

    class_dirs: list[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            resolved = class_dir.resolve()
            if resolved not in seen and _contains_images(class_dir):
                class_dirs.append(class_dir)
                seen.add(resolved)

    return class_dirs


def build_manifest(
    data_dir: Path = DATA_DIR,
    output_path: Path = DATASET_MANIFEST_PATH,
) -> list[dict[str, str | int]]:
    class_dirs = find_class_dirs(data_dir)
    class_names = sorted({class_dir.name for class_dir in class_dirs})
    class_to_label = {class_name: label for label, class_name in enumerate(class_names)}
    rows: list[dict[str, str | int]] = []

    for class_dir in class_dirs:
        image_paths = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for image_path in image_paths:
            width, height = _image_size(image_path)
            rows.append(
                {
                    "path": _portable_path(image_path),
                    "label": class_to_label[class_dir.name],
                    "class_name": class_dir.name,
                    "width": width,
                    "height": height,
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["path", "label", "class_name", "width", "height"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an image manifest CSV.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DATASET_MANIFEST_PATH)
    args = parser.parse_args()

    rows = build_manifest(data_dir=args.data_dir, output_path=args.output)
    print(f"Wrote {len(rows)} images to {args.output}")


if __name__ == "__main__":
    main()
