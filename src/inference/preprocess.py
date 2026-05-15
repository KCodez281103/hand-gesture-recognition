import threading
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

from src.config import MODEL_DIR
from src.datasets.transforms import get_eval_transform

OrientationMode = Literal["none", "rotate_90_clockwise"]

EVAL_TRANSFORM = get_eval_transform()

# One HandLandmarker instance per thread (safe with DataLoader fork workers
# and streamlit-webrtc's background video thread).
_thread_local = threading.local()
_HAND_MODEL_PATH = str(MODEL_DIR / "hand_landmarker.task")


def _get_detector() -> mp_vision.HandLandmarker:
    if not hasattr(_thread_local, "_detector"):
        opts = mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_HAND_MODEL_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
        )
        _thread_local._detector = mp_vision.HandLandmarker.create_from_options(opts)
    return _thread_local._detector


def orient_frame_bgr(frame_bgr: np.ndarray, orientation: OrientationMode = "none") -> np.ndarray:
    if orientation == "none":
        return frame_bgr
    if orientation == "rotate_90_clockwise":
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    raise ValueError(f"Unknown orientation mode: {orientation}")


def center_square_crop(frame_bgr: np.ndarray) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return frame_bgr[top : top + side, left : left + side]


def hand_crop_bgr(
    frame_bgr: np.ndarray,
    padding: float = 0.05,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Crop the BGR frame around the detected hand.

    Returns (crop_bgr, bbox) where bbox is (x1, y1, x2, y2) in the input frame.
    Falls back to (center_square_crop, None) when no hand is detected.
    The crop is always square.
    """
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _get_detector().detect(mp_image)

    if not result.hand_landmarks:
        return center_square_crop(frame_bgr), None

    landmarks = result.hand_landmarks[0]
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    bw = x_max - x_min
    bh = y_max - y_min
    pad = max(bw, bh) * padding

    raw_x1 = max(0, int(x_min - pad))
    raw_y1 = max(0, int(y_min - pad))
    raw_x2 = min(w, int(x_max + pad))
    raw_y2 = min(h, int(y_max + pad))

    # Force a square crop centred on the hand bounding box.
    side = max(raw_x2 - raw_x1, raw_y2 - raw_y1)
    cx = (raw_x1 + raw_x2) // 2
    cy = (raw_y1 + raw_y2) // 2
    half = side // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    # Re-anchor if we hit a frame boundary.
    if x2 - x1 < side:
        x1 = max(0, x2 - side)
    if y2 - y1 < side:
        y1 = max(0, y2 - side)

    return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def frame_bgr_to_tensor(
    frame_bgr: np.ndarray,
    device: torch.device,
    orientation: OrientationMode = "none",
) -> torch.Tensor:
    """Detect hand, crop, apply eval transform, return a (1, C, H, W) tensor."""
    oriented = orient_frame_bgr(frame_bgr, orientation=orientation)
    crop, _ = hand_crop_bgr(oriented)
    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return EVAL_TRANSFORM(pil).unsqueeze(0).to(device)


def cropped_bgr_to_tensor(crop_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Apply eval transform to an already hand-cropped BGR image.

    Use this when loading frames saved by the webcam demo — those are already
    the exact crop the model saw, so running hand detection again is wrong.
    """
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    return EVAL_TRANSFORM(pil).unsqueeze(0).to(device)
