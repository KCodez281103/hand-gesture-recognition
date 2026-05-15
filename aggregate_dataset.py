"""
Aggregates the four dataset-* packages in Master_dataset into a single flat structure:

  Master_dataset/
    1/
    2/
    ...
    Fist/
    Thumb Up/
    Thumb down/
    ...

Images from nested quirks like "Rock on/RockOn" and "Thumb Up/thumbsUp" are
lifted into the top-level class folder. Filename conflicts are resolved by
appending an incrementing counter before the extension.
"""

import shutil
from pathlib import Path

MASTER = Path(__file__).parent / "Master_dataset"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}

# Maps any nested alias back to its canonical class name
ALIAS_MAP = {
    "1":         "1",
    "2":         "2",
    "3":         "3",
    "4":         "4",
    "5":         "5",
    "Fist":      "Fist",
    "Love":      "Love",
    "Ok":        "Ok",
    "Rock on":   "Rock on",
    "RockOn":    "Rock on",
    "Thumb Up":  "Thumb Up",
    "thumbsUp":  "Thumb Up",
    "Thumb down":"Thumb down",
}


def resolve_dest(dest_dir: Path, filename: str) -> Path:
    """Return a unique path inside dest_dir, appending _N if needed."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem, suffix = Path(filename).stem, Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def collect_images(src_dir: Path):
    """Yield all image files recursively under src_dir."""
    for f in src_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
            yield f


def main():
    # Discover dataset packages
    packages = [d for d in MASTER.iterdir() if d.is_dir() and d.name.startswith("dataset-")]
    print(f"Found {len(packages)} dataset package(s): {[p.name for p in packages]}")

    moved = 0
    skipped = 0

    for package in sorted(packages):
        dataset_root = package / "dataset"
        if not dataset_root.exists():
            dataset_root = package  # fallback

        # Each direct child of dataset_root is a class folder
        for class_dir in sorted(dataset_root.iterdir()):
            if not class_dir.is_dir():
                continue

            canonical = ALIAS_MAP.get(class_dir.name)
            if canonical is None:
                print(f"  UNKNOWN class folder: {class_dir} — skipping")
                skipped += 1
                continue

            dest_class = MASTER / canonical
            dest_class.mkdir(exist_ok=True)

            for img in collect_images(class_dir):
                dest = resolve_dest(dest_class, img.name)
                shutil.move(str(img), dest)
                moved += 1

        print(f"  Processed package: {package.name}")

    # Remove now-empty dataset package trees
    for package in packages:
        shutil.rmtree(package)
        print(f"  Removed: {package.name}")

    print(f"\nDone. Moved {moved} image(s), skipped {skipped} unknown item(s).")

    # Final count per class
    print("\nFinal image count per class:")
    for class_dir in sorted(MASTER.iterdir()):
        if class_dir.is_dir():
            count = sum(1 for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
            print(f"  {class_dir.name:<15} {count}")
    total = sum(
        1 for f in MASTER.rglob("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    )
    print(f"\n  {'TOTAL':<15} {total}")


if __name__ == "__main__":
    main()
