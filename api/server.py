"""FastAPI WebSocket server for gesture recognition.

Run from the project root:
    .venv/bin/uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageEnhance

from src.config import MODEL_DIR, SPLITS_PATH
from src.datasets.gesture_dataset import GestureDataset
from src.inference.preprocess import EVAL_TRANSFORM, hand_crop_bgr
from src.models.build_model import SUPPORTED_MODELS, build_model
from src.models.checkpoint import load_state_dict_from_checkpoint

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Gesture Recognition API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    CLASS_NAMES: list[str] = GestureDataset(split_csv=SPLITS_PATH, split="test").classes
except Exception:
    CLASS_NAMES = ["1", "2", "3", "4", "5", "Fist", "Love", "Ok", "Rock on", "Thumb Up", "Thumb down"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LIVE_CAPTURE_DIR = Path("outputs/live_capture")

_model_cache: dict[str, torch.nn.Module] = {}
_executor = ThreadPoolExecutor(max_workers=2)


def _load_model(model_name: str) -> torch.nn.Module:
    if model_name not in _model_cache:
        model = build_model(model_name, num_classes=len(CLASS_NAMES), freeze_backbone=False)
        ckpt_path = MODEL_DIR / f"{model_name}_best.pt"
        ckpt = load_state_dict_from_checkpoint(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE)
        model.eval()
        _model_cache[model_name] = model
        logger.info("Loaded %s on %s", model_name, DEVICE)
    return _model_cache[model_name]


def _process_frame(jpeg_bytes: bytes, model: torch.nn.Module) -> tuple[dict, np.ndarray]:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return {}, np.zeros((1, 1, 3), dtype=np.uint8)

    frame_h, frame_w = frame_bgr.shape[:2]
    crop, bbox = hand_crop_bgr(frame_bgr)

    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    # Webcam frames are JPEG-compressed and blurry — sharpen before the model
    # sees them. Applied here only, not in get_eval_transform(), so the eval
    # transform stays identical to what the model was trained against.
    pil = ImageEnhance.Sharpness(pil).enhance(1.8)
    tensor = EVAL_TRANSFORM(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0].cpu().tolist()

    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))

    result = {
        "label": CLASS_NAMES[pred_idx],
        "confidence": round(probs[pred_idx], 6),
        "probs": [round(p, 6) for p in probs],
        "class_names": CLASS_NAMES,
        "hand_detected": bbox is not None,
        "bbox": list(bbox) if bbox is not None else None,
        "frame_size": [frame_w, frame_h],
        "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
    }
    return result, crop


@app.get("/models")
def list_models():
    return {
        "models": list(SUPPORTED_MODELS),
        "default": "resnet18",
        "class_names": CLASS_NAMES,
        "device": str(DEVICE),
    }


@app.websocket("/ws/predict")
async def predict_ws(websocket: WebSocket, model: str = "resnet18"):
    await websocket.accept()

    if model not in SUPPORTED_MODELS:
        await websocket.send_text(json.dumps({"error": f"Unknown model: {model}"}))
        await websocket.close()
        return

    try:
        net = _load_model(model)
    except FileNotFoundError:
        await websocket.send_text(json.dumps({"error": f"Checkpoint not found for {model}"}))
        await websocket.close()
        return

    latest_crop: Optional[np.ndarray] = None
    logger.info("WS connected  model=%s", model)

    loop = asyncio.get_running_loop()

    try:
        while True:
            data = await websocket.receive()

            if data.get("bytes"):
                # Drain any frames that arrived while we were busy processing,
                # keeping only the newest one. This prevents stale-frame floods
                # after the MediaPipe cold-start delay.
                latest_bytes = data["bytes"]
                while True:
                    try:
                        newer = await asyncio.wait_for(websocket.receive(), timeout=0.0)
                        if newer.get("bytes"):
                            latest_bytes = newer["bytes"]
                    except (asyncio.TimeoutError, Exception):
                        break

                try:
                    result, crop = await loop.run_in_executor(
                        _executor, _process_frame, latest_bytes, net
                    )
                except Exception as exc:
                    logger.warning("Frame processing error: %s", exc)
                    continue
                if result:
                    latest_crop = crop
                    await websocket.send_text(json.dumps(result))

            elif data.get("text"):
                msg = json.loads(data["text"])
                if msg.get("type") == "save_frame":
                    label = msg.get("label", "unknown").replace("/", "_")
                    if latest_crop is not None:
                        target = LIVE_CAPTURE_DIR / label
                        target.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        path = target / f"{ts}.jpg"
                        cv2.imwrite(str(path), latest_crop)
                        await websocket.send_text(json.dumps({
                            "type": "save_result", "status": "ok", "path": str(path),
                        }))
                    else:
                        await websocket.send_text(json.dumps({
                            "type": "save_result", "status": "error", "message": "No frame yet",
                        }))

    except WebSocketDisconnect:
        logger.info("WS disconnected  model=%s", model)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
