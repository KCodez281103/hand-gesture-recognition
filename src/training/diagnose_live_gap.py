import csv
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

from src.config import MODEL_DIR, REPORT_DIR, SPLITS_PATH
from src.datasets.gesture_dataset import GestureDataset
from src.models.checkpoint import load_state_dict_from_checkpoint

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def _read_splits() -> list[dict[str, str]]:
    with SPLITS_PATH.open(newline="") as file:
        return list(csv.DictReader(file))


def _source_group(path_value: str) -> str:
    parts = PurePosixPath(path_value).parts
    for index, part in enumerate(parts):
        if part == "dataset" and index > 0:
            return parts[index - 1]
    return "unknown"


def _live_capture_counts(root: Path) -> dict[str, int]:
    if not root.exists():
        return {}
    counts: dict[str, int] = {}
    for label_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        counts[label_dir.name] = sum(
            1
            for image_path in label_dir.rglob("*")
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def _image_summary(paths: list[Path]) -> dict:
    sizes = []
    for path in paths[:200]:
        try:
            with Image.open(path) as image:
                raw_size = image.size
                corrected_size = ImageOps.exif_transpose(image).size
            sizes.append({"raw": raw_size, "exif_corrected": corrected_size})
        except Exception:
            continue
    raw_aspects = Counter(
        "landscape" if item["raw"][0] > item["raw"][1] else "portrait" if item["raw"][0] < item["raw"][1] else "square"
        for item in sizes
    )
    corrected_aspects = Counter(
        "landscape" if item["exif_corrected"][0] > item["exif_corrected"][1] else "portrait" if item["exif_corrected"][0] < item["exif_corrected"][1] else "square"
        for item in sizes
    )
    return {
        "sampled": len(sizes),
        "raw_orientation_counts": dict(raw_aspects),
        "exif_corrected_orientation_counts": dict(corrected_aspects),
    }


def diagnose(model_name: str = "resnet18", live_capture_dir: Path = Path("outputs/live_capture")) -> dict:
    rows = _read_splits()
    split_counts = Counter(row["split"] for row in rows)
    class_split_counts: dict[str, dict[str, int]] = defaultdict(dict)
    for class_name in sorted({row["class_name"] for row in rows}):
        class_rows = [row for row in rows if row["class_name"] == class_name]
        class_split_counts[class_name] = dict(Counter(row["split"] for row in class_rows))

    source_by_split = {
        split: dict(Counter(_source_group(row["path"]) for row in rows if row["split"] == split))
        for split in ("train", "val", "test")
    }
    sources_present_in_all_splits = sorted(
        set(source_by_split["train"]) & set(source_by_split["val"]) & set(source_by_split["test"])
    )

    live_counts = _live_capture_counts(live_capture_dir)
    live_paths = [
        path
        for label_dir in live_capture_dir.glob("*")
        if label_dir.is_dir()
        for path in label_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    dataset_paths = [Path(row["path"]) for row in rows[:200]]
    checkpoint_path = MODEL_DIR / f"{model_name}_best.pt"
    checkpoint = load_state_dict_from_checkpoint(checkpoint_path, map_location="cpu")
    dataset_classes = GestureDataset(split_csv=SPLITS_PATH, split="test").classes

    findings = []
    if not live_paths:
        findings.append("No live camera validation frames have been saved yet, so current test accuracy is not measuring webcam performance.")
    if sources_present_in_all_splits:
        findings.append("The same source folders appear in train, val, and test, so the random image split is likely easier than real deployment.")
    if not checkpoint.get("class_names"):
        findings.append("The current checkpoint has no saved class-name metadata because it was trained before checkpoint metadata was added.")
    if "No gesture" not in live_counts:
        findings.append("No negative/no-gesture examples are present for live validation or retraining.")

    return {
        "model": model_name,
        "split_counts": dict(split_counts),
        "class_split_counts": class_split_counts,
        "source_by_split": source_by_split,
        "sources_present_in_all_splits": sources_present_in_all_splits,
        "dataset_image_summary": _image_summary(dataset_paths),
        "live_capture_counts": live_counts,
        "live_image_summary": _image_summary(live_paths),
        "checkpoint_has_class_names": bool(checkpoint.get("class_names")),
        "checkpoint_class_names": checkpoint.get("class_names"),
        "dataset_class_names": dataset_classes,
        "findings": findings,
    }


def main() -> None:
    result = diagnose()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "live_gap_diagnosis.json"
    with report_path.open("w") as file:
        json.dump(result, file, indent=2)

    print("Findings:")
    for finding in result["findings"]:
        print(f"- {finding}")
    print(f"Live capture counts: {result['live_capture_counts']}")
    print(f"Sources present in every split: {result['sources_present_in_all_splits']}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
