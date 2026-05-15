"""
Converts all HEIC images in Master_dataset to JPEG in-place.
The original .HEIC file is replaced by a .jpg file in the same directory.
"""

import sys
from pathlib import Path
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()

MASTER_DATASET = Path(__file__).parent / "Master_dataset"


def convert_heic_to_jpeg(heic_path: Path) -> Path:
    jpg_path = heic_path.with_suffix(".jpg")
    img = Image.open(heic_path)
    img = img.convert("RGB")
    img.save(jpg_path, "JPEG", quality=95)
    heic_path.unlink()
    return jpg_path


def main():
    heic_files = list(MASTER_DATASET.rglob("*.HEIC")) + list(MASTER_DATASET.rglob("*.heic"))
    total = len(heic_files)

    if total == 0:
        print("No HEIC files found.")
        return

    print(f"Found {total} HEIC file(s). Converting...")
    converted = 0
    errors = 0

    for i, heic_path in enumerate(heic_files, 1):
        try:
            jpg_path = convert_heic_to_jpeg(heic_path)
            converted += 1
            print(f"[{i}/{total}] {heic_path.name} -> {jpg_path.name}")
        except Exception as e:
            errors += 1
            print(f"[{i}/{total}] ERROR {heic_path}: {e}", file=sys.stderr)

    print(f"\nDone. Converted: {converted}, Errors: {errors}")


if __name__ == "__main__":
    main()
