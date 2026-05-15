import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import cv2

from src.config import MODEL_DIR, REPORT_DIR, SPLITS_PATH
from src.datasets.gesture_dataset import GestureDataset
from src.inference.preprocess import cropped_bgr_to_tensor
from src.models.build_model import SUPPORTED_MODELS, build_model
from src.models.checkpoint import load_state_dict_from_checkpoint

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def _load_class_names() -> list[str]:
    return GestureDataset(split_csv=SPLITS_PATH, split="test").classes


def _iter_labeled_images(root: Path) -> list[tuple[Path, str]]:
    if not root.exists():
        return []

    rows: list[tuple[Path, str]] = []
    for label_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for image_path in sorted(label_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append((image_path, label_dir.name))
    return rows


def _load_image(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    # Saved frames are already hand-cropped (as captured by the webcam demo),
    # so we apply the eval transform directly without re-running hand detection.
    return cropped_bgr_to_tensor(image, device=device)


def evaluate_live_capture(model_name: str, capture_dir: Path) -> dict:
    class_names = _load_class_names()
    known_labels = set(class_names)
    rows = _iter_labeled_images(capture_dir)
    if not rows:
        labels = ", ".join([*class_names, "No gesture"])
        raise ValueError(
            f"No labeled images found under {capture_dir}. "
            "Start the webcam app, use 'Save frame' for live examples, then rerun this command. "
            f"Expected subfolders are label names such as: {labels}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = MODEL_DIR / f"{model_name}_best.pt"
    checkpoint_data = load_state_dict_from_checkpoint(checkpoint, map_location=device)
    if checkpoint_data.get("class_names") and checkpoint_data["class_names"] != class_names:
        raise ValueError(
            f"Checkpoint class names do not match dataset class names: "
            f"{checkpoint_data['class_names']} != {class_names}"
        )

    model = build_model(model_name, num_classes=len(class_names), freeze_backbone=False)
    model.load_state_dict(checkpoint_data["state_dict"])
    model.to(device)
    model.eval()

    predictions = []
    correct = 0
    known_total = 0
    unknown_total = 0
    unknown_confident = 0

    with torch.no_grad():
        for image_path, true_label in rows:
            tensor = _load_image(image_path, device=device)
            probs = F.softmax(model(tensor), dim=1)[0].cpu()
            pred_idx = int(probs.argmax())
            pred_label = class_names[pred_idx]
            confidence = float(probs[pred_idx])

            if true_label in known_labels:
                known_total += 1
                correct += int(pred_label == true_label)
            else:
                unknown_total += 1
                unknown_confident += int(confidence >= 0.6)

            predictions.append(
                {
                    "path": str(image_path),
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "confidence": round(confidence, 6),
                }
            )

    per_class = {}
    for class_name in class_names:
        class_rows = [row for row in predictions if row["true_label"] == class_name]
        if not class_rows:
            continue
        class_correct = sum(row["pred_label"] == class_name for row in class_rows)
        per_class[class_name] = round(class_correct / len(class_rows), 6)

    return {
        "model": model_name,
        "capture_dir": str(capture_dir),
        "known_total": known_total,
        "known_accuracy": round(correct / known_total, 6) if known_total else None,
        "unknown_total": unknown_total,
        "unknown_confident_rate": (
            round(unknown_confident / unknown_total, 6) if unknown_total else None
        ),
        "per_class_acc": per_class,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate labeled live webcam captures.")
    parser.add_argument("model", choices=SUPPORTED_MODELS)
    parser.add_argument("--capture-dir", type=Path, default=Path("outputs/live_capture"))
    args = parser.parse_args()

    args.capture_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = evaluate_live_capture(args.model, args.capture_dir)
    except ValueError as error:
        print(error)
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"live_capture_{args.model}.json"
    with report_path.open("w") as file:
        json.dump(result, file, indent=2)

    print(f"Known images: {result['known_total']}")
    print(f"Known accuracy: {result['known_accuracy']}")
    print(f"Unknown/no-gesture images: {result['unknown_total']}")
    print(f"Unknown confident rate: {result['unknown_confident_rate']}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
