"""Pre-crop all dataset images around the detected hand using MediaPipe.

Run once before retraining so the training/eval pipeline uses the same
hand-crop convention as live webcam inference.

Usage:
    python -m src.datasets.crop_dataset
    python -m src.datasets.crop_dataset --padding 0.20 --output-dir outputs/cropped_images

Outputs:
    outputs/cropped_images/   — cropped copies of every image in the splits CSV
    outputs/manifests/cropped_splits.csv — new splits CSV pointing to cropped images

After this, retrain with:
    python -m src.training.train efficientnet_b0 --splits outputs/manifests/cropped_splits.csv

And evaluate with:
    python -m src.training.evaluate --splits outputs/manifests/cropped_splits.csv
"""

import argparse
import csv
from pathlib import Path

import cv2

from src.config import MANIFEST_DIR, PROJECT_ROOT, SPLITS_PATH
from src.inference.preprocess import hand_crop_bgr


def _resolve_image_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def run(
    splits_csv: Path,
    output_image_dir: Path,
    new_splits_csv: Path,
    padding: float,
) -> None:
    with splits_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No rows found in splits CSV.")
        return

    output_image_dir.mkdir(parents=True, exist_ok=True)
    new_splits_csv.parent.mkdir(parents=True, exist_ok=True)

    new_rows: list[dict] = []
    success = 0
    fallback = 0
    skipped = 0

    print(f"Processing {len(rows)} images...")
    for i, row in enumerate(rows):
        src_path = _resolve_image_path(row["path"])
        img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  [WARN] Could not read: {src_path}")
            skipped += 1
            continue

        crop, bbox = hand_crop_bgr(img, padding=padding, video_mode=False)
        if bbox is None:
            fallback += 1
        else:
            success += 1

        # Preserve the class/split sub-directory structure under output_image_dir.
        try:
            rel = src_path.relative_to(PROJECT_ROOT)
        except ValueError:
            # Image is outside the project root (e.g. /mnt/c/...) — use the
            # class_name + filename to build a short relative path.
            rel = Path(row.get("class_name", "unknown")) / src_path.name

        dest_path = output_image_dir / rel
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest_path), crop)

        new_row = dict(row)
        new_row["path"] = str(dest_path.resolve())
        new_rows.append(new_row)

        if (i + 1) % 200 == 0 or (i + 1) == len(rows):
            print(f"  {i + 1}/{len(rows)}  hand crops: {success}  fallbacks: {fallback}")

    fieldnames = list(rows[0].keys())
    with new_splits_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    print(f"\nDone.")
    print(f"  Hand crops   : {success}")
    print(f"  Center-crop fallbacks: {fallback}")
    print(f"  Skipped (unreadable) : {skipped}")
    print(f"  Cropped images : {output_image_dir}")
    print(f"  New splits CSV : {new_splits_csv}")
    print(f"\nNext steps:")
    print(f"  python -m src.training.train efficientnet_b0 --splits {new_splits_csv}")
    print(f"  python -m src.training.evaluate --splits {new_splits_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-crop dataset images around the detected hand.")
    parser.add_argument("--splits", type=Path, default=SPLITS_PATH, help="Input splits CSV")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "cropped_images",
        help="Directory to write cropped images",
    )
    parser.add_argument(
        "--new-splits",
        type=Path,
        default=MANIFEST_DIR / "cropped_splits.csv",
        help="Path for the new splits CSV",
    )
    parser.add_argument("--padding", type=float, default=0.20, help="Bounding box padding fraction")
    args = parser.parse_args()

    run(
        splits_csv=args.splits,
        output_image_dir=args.output_dir,
        new_splits_csv=args.new_splits,
        padding=args.padding,
    )


if __name__ == "__main__":
    main()
