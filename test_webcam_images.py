"""Test arbitrary images (e.g. webcam screenshots) against all trained models.

Usage:
    # Test all images in a folder:
    .venv/bin/python test_webcam_images.py --dir outputs/webcam_test

    # Test specific files:
    .venv/bin/python test_webcam_images.py --files img1.jpg img2.jpg
"""

import argparse
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance

from src.config import MODEL_DIR, SPLITS_PATH
from src.datasets.gesture_dataset import GestureDataset
from src.datasets.transforms import get_eval_transform
from src.inference.preprocess import hand_crop_bgr
from src.models.build_model import SUPPORTED_MODELS, build_model
from src.models.checkpoint import load_state_dict_from_checkpoint

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EVAL_TRANSFORM = get_eval_transform()

try:
    CLASS_NAMES = GestureDataset(split_csv=SPLITS_PATH, split="test").classes
except Exception:
    CLASS_NAMES = ["1", "2", "3", "4", "5", "Fist", "Love", "Ok", "Rock on", "Thumb Up", "Thumb down"]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(name: str) -> torch.nn.Module:
    ckpt_path = MODEL_DIR / f"{name}_best.pt"
    if not ckpt_path.exists():
        return None
    model = build_model(name, num_classes=len(CLASS_NAMES), freeze_backbone=False)
    ckpt = load_state_dict_from_checkpoint(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    return model


def predict(model: torch.nn.Module, image_path: Path) -> tuple[str, float, list[float], bool]:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Could not read {image_path}")

    crop, bbox = hand_crop_bgr(bgr)
    hand_detected = bbox is not None

    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    pil = ImageEnhance.Sharpness(pil).enhance(1.8)
    tensor = EVAL_TRANSFORM(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0].cpu().tolist()

    idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    return CLASS_NAMES[idx], probs[idx], probs, hand_detected


def run(image_paths: list[Path]) -> None:
    print(f"\nDevice: {DEVICE}  |  Classes: {CLASS_NAMES}\n")

    # Load all available models
    models = {}
    for name in SUPPORTED_MODELS:
        m = load_model(name)
        if m:
            models[name] = m
            print(f"  Loaded {name}")
        else:
            print(f"  SKIP {name} (no checkpoint)")
    print()

    # Header
    col = 22
    print(f"{'Image':<30}", end="")
    for name in models:
        print(f"  {name:<{col}}", end="")
    print()
    print("-" * (30 + (col + 2) * len(models)))

    for path in sorted(image_paths):
        print(f"{path.name:<30}", end="")
        for name, model in models.items():
            try:
                label, conf, probs, hand = predict(model, path)
                flag = "" if hand else "*"
                print(f"  {label:<14} {conf:>5.1%}{flag:<{col-21}}", end="")
            except Exception as e:
                print(f"  {'ERROR':<{col}}", end="")
        print()

    print("\n* = no hand detected by MediaPipe, used centre-square crop fallback")

    # Detailed breakdown per image
    print("\n\n── DETAILED BREAKDOWN ──────────────────────────────────────────\n")
    for path in sorted(image_paths):
        print(f"  {path.name}")
        for name, model in models.items():
            try:
                label, conf, probs, hand = predict(model, path)
                top3 = sorted(enumerate(probs), key=lambda x: -x[1])[:3]
                flag = "(hand)" if hand else "(centre crop)"
                print(f"    {name:<26} → {label:<12} {conf:>5.1%}  {flag}")
                for idx, p in top3:
                    bar = "█" * int(p * 20)
                    print(f"      {CLASS_NAMES[idx]:<14} {p:>5.1%}  {bar}")
            except Exception as e:
                print(f"    {name:<26} → ERROR: {e}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, help="Directory of images to test")
    parser.add_argument("--files", nargs="+", type=Path, help="Specific image files")
    args = parser.parse_args()

    paths: list[Path] = []
    if args.dir:
        paths += [p for p in args.dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if args.files:
        paths += [p for p in args.files if p.suffix.lower() in IMAGE_EXTS]

    if not paths:
        print("No images found. Use --dir <folder> or --files <img1> <img2> ...")
        return

    run(paths)


if __name__ == "__main__":
    main()
