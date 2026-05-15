import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.config import (
    EARLY_STOPPING_PATIENCE,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    LR_SCHEDULER_PATIENCE,
    MAX_EPOCHS,
    METRICS_DIR,
    MODEL_DIR,
    RANDOM_SEED,
    SPLITS_PATH,
    WEIGHT_DECAY,
)
from src.models.checkpoint import save_checkpoint
from src.models.build_model import SUPPORTED_MODELS, build_model
from src.training.dataloaders import build_dataloaders
from src.utils.seed import seed_everything


def _log_epoch(path: Path, **kwargs) -> None:
    with path.open("a") as f:
        f.write(json.dumps(kwargs) + "\n")


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    use_amp: bool,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
) -> tuple[float, float, float, list[float]]:
    model.eval()
    total_loss = 0.0
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(images)
                total_loss += criterion(outputs, labels).item() * len(labels)
            preds = outputs.argmax(1)
            for label, pred in zip(labels.tolist(), preds.tolist()):
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1

    total = sum(class_total)
    per_class_acc = [
        class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
        for i in range(num_classes)
    ]
    overall_acc = sum(class_correct) / total
    # Unweighted mean across classes: penalises models that ignore minority classes.
    macro_acc = sum(per_class_acc) / num_classes

    return total_loss / total, overall_acc, macro_acc, per_class_acc


def run_trial(model_name: str, split_csv: Path = SPLITS_PATH) -> None:
    seed_everything(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    print(f"\n{'='*55}")
    print(f"  Model : {model_name}")
    print(f"  Device: {device}  |  AMP: {use_amp}")
    print(f"{'='*55}")

    dataloaders = build_dataloaders(split_csv=split_csv)
    num_classes = len(dataloaders["train"].dataset.classes)
    class_names = dataloaders["train"].dataset.classes

    model = build_model(model_name, num_classes=num_classes, freeze_backbone=True)
    model.to(device)

    if device.type == "cuda":
        print("  torch.compile: disabled (insufficient system RAM)")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {trainable:,}  (partial freeze)\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=LR_SCHEDULER_PATIENCE
    )

    best_macro_acc = 0.0
    epochs_without_improvement = 0
    checkpoint_path = MODEL_DIR / f"{model_name}_best.pt"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = METRICS_DIR / f"{model_name}_metrics.jsonl"
    metrics_path.unlink(missing_ok=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = _train_epoch(model, dataloaders["train"], criterion, optimizer, device, scaler, use_amp)
        val_loss, val_acc, val_macro_acc, per_class_acc = _evaluate(
            model, dataloaders["val"], criterion, device, num_classes, use_amp
        )
        epoch_time = time.perf_counter() - epoch_start

        print(
            f"Epoch {epoch:>2}/{MAX_EPOCHS} | "
            f"train loss {train_loss:.4f}  acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f}  acc {val_acc:.3f}  macro {val_macro_acc:.3f}",
            end="",
        )

        scheduler.step(val_macro_acc)
        _log_epoch(
            metrics_path,
            epoch=epoch,
            max_epochs=MAX_EPOCHS,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            val_macro_acc=val_macro_acc,
            per_class_acc=dict(zip(class_names, [round(a, 4) for a in per_class_acc])),
            epoch_time_s=round(epoch_time, 2),
            lr=optimizer.param_groups[0]["lr"],
        )

        if val_macro_acc > best_macro_acc:
            best_macro_acc = val_macro_acc
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model=model,
                model_name=model_name,
                class_names=class_names,
                extra={
                    "epoch": epoch,
                    "val_macro_acc": val_macro_acc,
                    "val_acc": val_acc,
                },
            )
            print("  [saved]")
        else:
            epochs_without_improvement += 1
            print(f"  [no improvement {epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}]")

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered after {epoch} epochs.")
            break

    print(f"\nBest val macro accuracy: {best_macro_acc:.3f}")
    print("\nPer-class val accuracy at best checkpoint:")
    for name, acc in zip(class_names, per_class_acc):
        bar = "#" * int(acc * 20)
        print(f"  {name:<12} {acc:.3f}  {bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a gesture recognition model.")
    parser.add_argument(
        "model_name",
        nargs="?",
        default="efficientnet_b0",
        choices=SUPPORTED_MODELS,
        help="Model architecture to train",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=SPLITS_PATH,
        help="Path to splits CSV (use cropped_splits.csv for hand-crop training)",
    )
    args = parser.parse_args()
    run_trial(args.model_name, split_csv=args.splits)


if __name__ == "__main__":
    main()
