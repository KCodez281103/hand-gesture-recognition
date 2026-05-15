import threading
from datetime import datetime
from pathlib import Path

import av
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.config import MODEL_DIR, SPLITS_PATH
from src.datasets.gesture_dataset import GestureDataset
from src.inference.preprocess import (
    EVAL_TRANSFORM,
    OrientationMode,
    hand_crop_bgr,
    orient_frame_bgr,
)
from src.models.checkpoint import load_state_dict_from_checkpoint
from src.models.build_model import SUPPORTED_MODELS, build_model

_FALLBACK_CLASSES = [
    "1", "2", "3", "4", "5", "Fist", "Love", "Ok", "Rock on", "Thumb Up", "Thumb down"
]
try:
    CLASS_NAMES = GestureDataset(split_csv=SPLITS_PATH, split="test").classes
except Exception:
    CLASS_NAMES = _FALLBACK_CLASSES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LIVE_CAPTURE_DIR = Path("outputs/live_capture")

GESTURE_EMOJI = {
    "1": "☝️", "2": "✌️", "3": "🤟", "4": "🖖", "5": "🖐️",
    "Fist": "✊", "Love": "🤙", "Ok": "👌",
    "Rock on": "🤘", "Thumb Up": "👍", "Thumb down": "👎",
}


# ── Model ─────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model…")
def load_model(model_name: str) -> torch.nn.Module:
    num_classes = len(CLASS_NAMES)
    model = build_model(model_name, num_classes=num_classes, freeze_backbone=False)
    checkpoint = MODEL_DIR / f"{model_name}_best.pt"
    checkpoint_data = load_state_dict_from_checkpoint(checkpoint, map_location=DEVICE)
    if checkpoint_data.get("class_names") and checkpoint_data["class_names"] != CLASS_NAMES:
        raise ValueError(
            f"Checkpoint class names do not match app class names: "
            f"{checkpoint_data['class_names']} != {CLASS_NAMES}"
        )
    model.load_state_dict(checkpoint_data["state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


# ── Frame helpers ─────────────────────────────────────────────────────────────

def draw_overlay(img: np.ndarray, label: str, confidence: float, threshold: float) -> np.ndarray:
    h, w = img.shape[:2]
    is_confident = confidence >= threshold
    display = label if is_confident else "Uncertain"
    color = (50, 205, 50) if confidence >= 0.85 else (0, 165, 255) if is_confident else (80, 80, 200)

    overlay = img.copy()
    cv2.rectangle(overlay, (5, h - 115), (min(w - 5, 390), h - 5), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    cv2.putText(img, display, (15, h - 75), cv2.FONT_HERSHEY_DUPLEX, 1.15, color, 2, cv2.LINE_AA)
    cv2.putText(img, f"{confidence:.1%}", (15, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (210, 210, 210), 1, cv2.LINE_AA)

    bar_x2 = min(w - 15, 375)
    fill_x2 = 15 + int((bar_x2 - 15) * confidence)
    cv2.rectangle(img, (15, h - 25), (bar_x2, h - 13), (65, 65, 65), -1)
    cv2.rectangle(img, (15, h - 25), (fill_x2, h - 13), color, -1)

    return img


# ── Video processor ───────────────────────────────────────────────────────────

class GestureProcessor(VideoProcessorBase):
    def __init__(self, model_name: str, threshold: float, orientation: OrientationMode) -> None:
        self._lock = threading.Lock()
        self._threshold = threshold
        self._orientation = orientation
        self._model = load_model(model_name)
        self.latest_frame: np.ndarray | None = None
        self.result: dict = {
            "label": "—",
            "confidence": 0.0,
            "probs": [0.0] * len(CLASS_NAMES),
            "frame_size": None,
        }

    @property
    def threshold(self) -> float:
        with self._lock:
            return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        with self._lock:
            self._threshold = value

    @property
    def orientation(self) -> OrientationMode:
        with self._lock:
            return self._orientation

    @orientation.setter
    def orientation(self, value: OrientationMode) -> None:
        with self._lock:
            self._orientation = value

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        orientation = self.orientation

        oriented = orient_frame_bgr(img, orientation=orientation)
        crop_bgr, bbox = hand_crop_bgr(oriented)

        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        tensor = EVAL_TRANSFORM(pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probs = F.softmax(self._model(tensor), dim=1)[0].cpu()

        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])
        label = CLASS_NAMES[pred_idx]
        threshold = self.threshold

        with self._lock:
            self.result = {
                "label": label,
                "confidence": confidence,
                "probs": probs.tolist(),
                "frame_size": {"width": int(img.shape[1]), "height": int(img.shape[0])},
                "crop_size": {"width": int(crop_bgr.shape[1]), "height": int(crop_bgr.shape[0])},
                "hand_detected": bbox is not None,
            }
            # Save the crop — the exact pixels the model saw — not the full frame.
            self.latest_frame = crop_bgr.copy()

        # Draw hand bounding box on the display frame (only valid for "none" orientation).
        if bbox is not None and orientation == "none":
            x1, y1, x2, y2 = bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        img = draw_overlay(img, label, confidence, threshold)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


def save_live_capture(frame_bgr: np.ndarray, label: str, model_name: str, result: dict) -> Path:
    safe_label = label.replace("/", "_")
    target_dir = LIVE_CAPTURE_DIR / safe_label
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = target_dir / f"{timestamp}.jpg"
    cv2.imwrite(str(image_path), frame_bgr)

    metadata_path = LIVE_CAPTURE_DIR / "metadata.jsonl"
    metadata = {
        "path": str(image_path),
        "label": label,
        "model": model_name,
        "predicted_label": result.get("label"),
        "confidence": result.get("confidence"),
        "frame_size": result.get("frame_size"),
        "timestamp": timestamp,
    }
    with metadata_path.open("a") as file:
        import json
        file.write(json.dumps(metadata) + "\n")

    return image_path


def live_capture_counts() -> dict[str, int]:
    if not LIVE_CAPTURE_DIR.exists():
        return {}
    counts: dict[str, int] = {}
    for label_dir in sorted(path for path in LIVE_CAPTURE_DIR.iterdir() if path.is_dir()):
        if label_dir.name.startswith("_"):
            continue
        counts[label_dir.name] = sum(
            1
            for path in label_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
    return counts


# ── Charts ────────────────────────────────────────────────────────────────────

def confidence_fig(probs: list[float], top_label: str, threshold: float) -> go.Figure:
    colors = []
    for i, p in enumerate(probs):
        if CLASS_NAMES[i] == top_label and p >= threshold:
            colors.append("#50C878")
        elif p >= threshold:
            colors.append("#4C9BE8")
        else:
            colors.append("#444444")

    fig = go.Figure(go.Bar(
        x=CLASS_NAMES,
        y=probs,
        marker_color=colors,
        text=[f"{p:.1%}" for p in probs],
        textposition="outside",
    ))
    fig.update_layout(
        yaxis=dict(range=[0, 1.2], title="Probability", showgrid=True, gridcolor="#2a2a2a"),
        xaxis_title="Class",
        margin=dict(l=0, r=0, t=10, b=0),
        height=260,
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
    )
    return fig


# ── App ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(page_title="Gesture Demo", layout="wide", page_icon="🎥")
    st.title("🎥 Gesture Recognition — Live Demo")

    with st.sidebar:
        st.header("Settings")
        model_name = st.selectbox(
            "Model",
            SUPPORTED_MODELS,
            index=list(SUPPORTED_MODELS).index("resnet18"),
            help="Changing the model will restart the webcam stream.",
        )
        threshold = st.slider(
            "Confidence threshold",
            min_value=0.30, max_value=0.95, value=0.60, step=0.05,
            help="Predictions below this confidence show as 'Uncertain'.",
        )
        orientation_label = st.radio(
            "Frame orientation",
            ["No rotation", "Legacy 90° clockwise"],
            help="Use no rotation for checkpoints trained with EXIF-corrected images. Legacy mode is only for older sideways-trained checkpoints.",
        )
        orientation: OrientationMode = (
            "rotate_90_clockwise" if orientation_label == "Legacy 90° clockwise" else "none"
        )
        st.divider()
        st.subheader("Camera")
        resolution_label = st.selectbox(
            "Requested resolution",
            ["1280 x 720", "1920 x 1080", "640 x 480", "Browser default"],
            help="Higher resolutions reduce the low-quality 320x180 stream problem, if the browser and camera allow it.",
        )
        selected_device_id = st.text_input(
            "Device ID",
            value="",
            placeholder="Leave blank for browser default camera",
            help="Only fill this if you know the browser camera deviceId. Blank uses the default camera and avoids the custom camera picker component.",
        ).strip()
        if selected_device_id:
            st.caption("Using the specified camera device ID.")
        else:
            st.caption("Using browser default camera.")
        st.divider()
        st.caption("**Live validation capture:**")
        st.caption(f"Saved frames go to `{LIVE_CAPTURE_DIR}`")
        counts = live_capture_counts()
        if counts:
            st.caption("Saved counts:")
            for label, count in counts.items():
                st.caption(f"`{label}`: {count}")
        st.divider()
        st.caption(f"Device: `{DEVICE}`")
        st.caption("Gestures:")
        for name, emoji in GESTURE_EMOJI.items():
            st.caption(f"{emoji}  {name}")

    def make_processor() -> GestureProcessor:
        return GestureProcessor(model_name=model_name, threshold=threshold, orientation=orientation)

    # When a deviceId is passed as an exact constraint, the browser opens that
    # camera directly. Blank falls back to the browser default camera.
    if resolution_label == "Browser default":
        video_constraint: bool | dict = True
    else:
        width_text, height_text = resolution_label.split(" x ")
        w_ideal, h_ideal = int(width_text), int(height_text)
        # min forces the browser to actually capture at a decent resolution
        # instead of silently falling back to 320×180.
        video_constraint = {
            "width": {"min": 640, "ideal": w_ideal},
            "height": {"min": 360, "ideal": h_ideal},
            "frameRate": {"ideal": 30},
        }
    if selected_device_id:
        if video_constraint is True:
            video_constraint = {}
        video_constraint["deviceId"] = {"exact": selected_device_id}

    webrtc_ctx = webrtc_streamer(
        key=f"gesture_{model_name}_{selected_device_id}_{resolution_label}",
        video_processor_factory=make_processor,
        media_stream_constraints={"video": video_constraint, "audio": False},
        async_processing=True,
    )

    # Push threshold changes to the running processor without restarting the stream
    if webrtc_ctx.video_processor:
        webrtc_ctx.video_processor.threshold = threshold
        webrtc_ctx.video_processor.orientation = orientation

    # ── Live stats ────────────────────────────────────────────────────────────
    st.divider()
    pred_col, chart_col = st.columns([1, 2.5])

    with pred_col:
        st.subheader("Prediction")
        pred_placeholder = st.empty()
        capture_label = st.selectbox(
            "Save current frame as",
            [*CLASS_NAMES, "No gesture"],
            key="capture_label",
        )
        capture_button = st.button("Save frame", disabled=not webrtc_ctx.video_processor)
        capture_status = st.empty()

    with chart_col:
        st.subheader("Class probabilities")
        chart_placeholder = st.empty()

    if not webrtc_ctx.state.playing:
        pred_placeholder.info("Start the webcam above to see live predictions.")
        chart_placeholder.empty()
        return

    if capture_button and webrtc_ctx.video_processor:
        with webrtc_ctx.video_processor._lock:
            result = dict(webrtc_ctx.video_processor.result)
            latest_frame = (
                None
                if webrtc_ctx.video_processor.latest_frame is None
                else webrtc_ctx.video_processor.latest_frame.copy()
            )
        if latest_frame is None:
            capture_status.warning("No frame available yet.")
        else:
            saved_path = save_live_capture(
                latest_frame,
                label=capture_label,
                model_name=model_name,
                result=result,
            )
            capture_status.success(f"Saved `{saved_path}`")

    if st.button("Refresh prediction stats"):
        st.rerun()

    if webrtc_ctx.video_processor:
        with webrtc_ctx.video_processor._lock:
            result = dict(webrtc_ctx.video_processor.result)

        label = result["label"]
        conf = result["confidence"]
        probs = result["probs"]
        is_confident = conf >= threshold
        emoji = GESTURE_EMOJI.get(label, "")

        with pred_placeholder.container():
            st.metric(
                "Gesture",
                f"{emoji}  {label}" if is_confident else "Uncertain",
            )
            st.metric("Confidence", f"{conf:.1%}")
            frame_size = result.get("frame_size")
            crop_size = result.get("crop_size")
            hand_detected = result.get("hand_detected")
            if frame_size:
                st.caption(f"Frame: {frame_size['width']} × {frame_size['height']}")
            if crop_size:
                src = "hand crop" if hand_detected else "center crop (no hand)"
                st.caption(f"Model input: {crop_size['width']} × {crop_size['height']}  ({src})")
            if not is_confident and label != "—":
                st.caption(f"Low confidence: model leaning toward **{label}**")

        chart_placeholder.plotly_chart(
            confidence_fig(probs, label, threshold),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
