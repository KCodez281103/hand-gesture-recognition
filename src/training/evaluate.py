import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import MODEL_DIR, RANDOM_SEED, REPORT_DIR, SPLITS_PATH

from src.datasets.gesture_dataset import GestureDataset
from src.models.checkpoint import load_state_dict_from_checkpoint
from src.models.build_model import SUPPORTED_MODELS, build_model
from src.training.dataloaders import build_dataloaders
from src.utils.seed import seed_everything


def _build_test_loader_with_paths(
    split_csv: Path = SPLITS_PATH,
    batch_size: int = 32,
    num_workers: int = 2,
) -> DataLoader:
    dataset = GestureDataset(split_csv=split_csv, split="test", return_path=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def _eval_full(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
) -> tuple[float, float, list[float], list[list[int]], list[dict]]:
    model.eval()
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    confusion = [[0] * num_classes for _ in range(num_classes)]
    misclassified: list[dict] = []

    with torch.no_grad():
        for batch in loader:
            images, labels, paths = batch
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(images)
            preds = outputs.argmax(1)
            for label, pred, path in zip(labels.tolist(), preds.tolist(), paths):
                class_total[label] += 1
                confusion[label][pred] += 1
                if label == pred:
                    class_correct[label] += 1
                else:
                    misclassified.append({"path": path, "true_idx": label, "pred_idx": pred})

    per_class_acc = [
        class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
        for i in range(num_classes)
    ]
    overall_acc = sum(class_correct) / sum(class_total)
    macro_acc = sum(per_class_acc) / num_classes

    # Cap misclassified samples saved to JSON (random sample for diversity)
    random.seed(RANDOM_SEED)
    if len(misclassified) > 48:
        misclassified = random.sample(misclassified, 48)

    return overall_acc, macro_acc, per_class_acc, confusion, misclassified


def evaluate_model(
    model_name: str,
    dataloaders: dict,
    loader_with_paths: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict:
    num_classes = len(dataloaders["test"].dataset.classes)
    class_names = dataloaders["test"].dataset.classes
    checkpoint = MODEL_DIR / f"{model_name}_best.pt"

    if not checkpoint.exists():
        print(f"  [SKIP] checkpoint not found: {checkpoint}")
        return {}

    checkpoint_data = load_state_dict_from_checkpoint(checkpoint, map_location=device)
    if checkpoint_data.get("class_names") and checkpoint_data["class_names"] != class_names:
        raise ValueError(
            f"Checkpoint class names do not match dataset class names for {model_name}: "
            f"{checkpoint_data['class_names']} != {class_names}"
        )

    model = build_model(model_name, num_classes=num_classes, freeze_backbone=False)
    model.load_state_dict(checkpoint_data["state_dict"])
    model.to(device)

    overall_acc, macro_acc, per_class_acc, confusion, misclassified = _eval_full(
        model, loader_with_paths, device, num_classes, use_amp
    )

    # Annotate misclassified with human-readable labels
    for entry in misclassified:
        entry["true_label"] = class_names[entry["true_idx"]]
        entry["pred_label"] = class_names[entry["pred_idx"]]

    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"  Overall acc : {overall_acc:.4f}  ({overall_acc*100:.2f}%)")
    print(f"  Macro acc   : {macro_acc:.4f}  ({macro_acc*100:.2f}%)")
    print(f"{'='*55}")
    for name, acc in zip(class_names, per_class_acc):
        bar = "#" * int(acc * 30)
        print(f"  {name:<20} {acc:.4f}  {bar}")

    return {
        "model": model_name,
        "overall_acc": round(overall_acc, 6),
        "macro_acc": round(macro_acc, 6),
        "class_names": class_names,
        "per_class_acc": {
            name: round(acc, 6) for name, acc in zip(class_names, per_class_acc)
        },
        "confusion_matrix": confusion,
        "misclassified": misclassified,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained gesture recognition models.")
    parser.add_argument(
        "model_name",
        nargs="?",
        default=None,
        choices=[*SUPPORTED_MODELS, None],
        help="Model to evaluate (default: all)",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=SPLITS_PATH,
        help="Path to splits CSV (use cropped_splits.csv to evaluate on hand-cropped images)",
    )
    args = parser.parse_args()

    seed_everything(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    models_to_eval = [args.model_name] if args.model_name else list(SUPPORTED_MODELS)

    print(f"\nDevice: {device}  |  AMP: {use_amp}")
    dataloaders = build_dataloaders(split_csv=args.splits)
    loader_with_paths = _build_test_loader_with_paths(split_csv=args.splits)
    print(f"Test set: {len(dataloaders['test'].dataset)} images, {len(dataloaders['test'])} batches\n")

    results = []
    for model_name in models_to_eval:
        result = evaluate_model(model_name, dataloaders, loader_with_paths, device, use_amp)
        if result:
            results.append(result)

    if not results:
        return

    print(f"\n{'='*55}")
    print("  SUMMARY (test macro accuracy)")
    print(f"{'='*55}")
    for r in sorted(results, key=lambda x: x["macro_acc"], reverse=True):
        bar = "#" * int(r["macro_acc"] * 30)
        print(f"  {r['model']:<24} {r['macro_acc']:.4f}  {bar}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "test_results.json"

    # Merge with any existing results for other models
    existing: list[dict] = []
    if report_path.exists():
        with report_path.open() as f:
            existing = json.load(f)
    evaluated_names = {r["model"] for r in results}
    merged = [r for r in existing if r["model"] not in evaluated_names] + results
    merged.sort(key=lambda x: SUPPORTED_MODELS.index(x["model"]) if x["model"] in SUPPORTED_MODELS else 99)

    with report_path.open("w") as f:
        json.dump(merged, f, indent=2)
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
