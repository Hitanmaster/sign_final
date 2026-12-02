"""
Desktop application for real-time Indian Sign Language (ISL) motion-sign recognition.

Compatible with `isl_motion_lstm.pt` checkpoints trained with the Colab notebook
or `2_train_model.py`, using MediaPipe Tasks API (PoseLandmarker + HandLandmarker)
and a PyTorch Bidirectional LSTM + Temporal Attention classifier.
"""

from collections import deque
from pathlib import Path
import queue
import threading
import time
from tkinter import filedialog
from typing import Callable, Dict, List, Optional, Tuple

import customtkinter as ctk
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
import numpy as np
from PIL import Image
import requests
import torch
import torch.nn as nn

try:
    import pyttsx3
except Exception:  # pragma: no cover - optional TTS dependency
    pyttsx3 = None


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "isl_motion_lstm.pt"
MP_MODELS_DIR = BASE_DIR / "mp_models"

POSE_TASK_PATH = MP_MODELS_DIR / "pose_landmarker_lite.task"
HAND_TASK_PATH = MP_MODELS_DIR / "hand_landmarker.task"

POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

SEQUENCE_LENGTH = 30
POSE_LANDMARKS = 33
HAND_LANDMARKS = 21
FEATURE_DIM = POSE_LANDMARKS * 4 + HAND_LANDMARKS * 3 * 2  # 258
INFERENCE_STRIDE = 2  # Run LSTM every 2 frames to keep CPU usage low

# Standard MediaPipe Pose & Hand skeleton connections (no mp.solutions needed)
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


# ---------------------------------------------------------------------------
# PyTorch Model Definition (matches Colab / utils/model.py)
# ---------------------------------------------------------------------------
class ISLMotionLSTM(nn.Module):
    """Bidirectional LSTM + Temporal Attention sequence classifier."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        lstm_out, _ = self.lstm(h)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(lstm_out * attn_weights, dim=1)
        return self.classifier(context)


def load_model_checkpoint(path: Path) -> Tuple[ISLMotionLSTM, List[str], Dict]:
    """Load an ISLMotionLSTM checkpoint dict onto CPU."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "labels" not in ckpt:
        raise ValueError("Invalid checkpoint format: expected 'state_dict' and 'labels'.")

    labels = list(ckpt["labels"])
    meta = dict(ckpt.get("meta", {}))
    input_dim = int(meta.get("input_dim", FEATURE_DIM))
    hidden_size = int(meta.get("hidden_size", 128))
    num_layers = int(meta.get("num_layers", 2))
    dropout = float(meta.get("dropout", 0.3))

    model = ISLMotionLSTM(
        input_dim=input_dim,
        num_classes=len(labels),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, labels, meta


# ---------------------------------------------------------------------------
# MediaPipe Tasks Asset Download & Feature Extraction
# ---------------------------------------------------------------------------
def download_file_if_missing(
    url: str,
    dest: Path,
    status_cb: Optional[Callable[[str], None]] = None,
) -> None:
    """Download a .task asset atomically if it does not already exist."""
    if dest.exists() and dest.stat().st_size > 10_000:
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if status_cb:
        status_cb(f"Downloading {dest.name}...")

    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f_out:
                for chunk in resp.iter_content(chunk_size=256 * 1024):
                    if chunk:
                        f_out.write(chunk)
        if tmp.stat().st_size < 10_000:
            raise RuntimeError(f"Downloaded {dest.name} appears incomplete.")
        if dest.exists():
            dest.unlink()
        tmp.rename(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def ensure_mediapipe_models(status_cb: Optional[Callable[[str], None]] = None) -> None:
    download_file_if_missing(POSE_TASK_URL, POSE_TASK_PATH, status_cb)
    download_file_if_missing(HAND_TASK_URL, HAND_TASK_PATH, status_cb)


def normalize_keypoint_vector(vec: np.ndarray) -> np.ndarray:
    """Center around mid-shoulder and scale by shoulder width (clamped >= 0.05)."""
    out = vec.astype(np.float32, copy=True)
    pose = out[:132].reshape(33, 4)
    lh = out[132:195].reshape(21, 3)
    rh = out[195:258].reshape(21, 3)

    left_sh = pose[11]
    right_sh = pose[12]

    if left_sh[3] > 0.2 and right_sh[3] > 0.2:
        center_xy = (left_sh[:2] + right_sh[:2]) / 2.0
        shoulder_dist = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
        scale = max(shoulder_dist, 0.05)

        pose[:, :2] = (pose[:, :2] - center_xy) / scale
        pose[:, 2] = pose[:, 2] / scale

        if np.any(np.abs(lh) > 1e-6):
            lh[:, :2] = (lh[:, :2] - center_xy) / scale
            lh[:, 2] = lh[:, 2] / scale

        if np.any(np.abs(rh) > 1e-6):
            rh[:, :2] = (rh[:, :2] - center_xy) / scale
            rh[:, 2] = rh[:, 2] / scale

    return np.concatenate([pose.ravel(), lh.ravel(), rh.ravel()]).astype(np.float32)


class TasksHolisticExtractor:
    """MediaPipe Tasks API wrapper for PoseLandmarker + HandLandmarker in IMAGE mode."""

    def __init__(self):
        pose_opts = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(POSE_TASK_PATH)),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        hand_opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_TASK_PATH)),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._pose = PoseLandmarker.create_from_options(pose_opts)
        self._hands = HandLandmarker.create_from_options(hand_opts)

    def detect(self, bgr_frame: np.ndarray):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        pose_res = self._pose.detect(mp_image)
        hand_res = self._hands.detect(mp_image)

        pose_lms = pose_res.pose_landmarks[0] if pose_res.pose_landmarks else None
        left_lms = None
        right_lms = None

        if hand_res.hand_landmarks and hand_res.handedness:
            for lms, cats in zip(hand_res.hand_landmarks, hand_res.handedness):
                if not cats:
                    continue
                side = cats[0].category_name.strip().lower()
                if side == "left" and left_lms is None:
                    left_lms = lms
                elif side == "right" and right_lms is None:
                    right_lms = lms

        return pose_lms, left_lms, right_lms

    @staticmethod
    def extract_keypoints(pose_lms, left_lms, right_lms) -> np.ndarray:
        if pose_lms is not None and len(pose_lms) == POSE_LANDMARKS:
            pose = np.array(
                [
                    [
                        lm.x,
                        lm.y,
                        lm.z,
                        float(lm.visibility) if lm.visibility is not None else 0.0,
                    ]
                    for lm in pose_lms
                ],
                dtype=np.float32,
            ).ravel()
        else:
            pose = np.zeros(POSE_LANDMARKS * 4, dtype=np.float32)

        if left_lms is not None and len(left_lms) == HAND_LANDMARKS:
            lh = np.array([[lm.x, lm.y, lm.z] for lm in left_lms], dtype=np.float32).ravel()
        else:
            lh = np.zeros(HAND_LANDMARKS * 3, dtype=np.float32)

        if right_lms is not None and len(right_lms) == HAND_LANDMARKS:
            rh = np.array([[lm.x, lm.y, lm.z] for lm in right_lms], dtype=np.float32).ravel()
        else:
            rh = np.zeros(HAND_LANDMARKS * 3, dtype=np.float32)

        return normalize_keypoint_vector(np.concatenate([pose, lh, rh]))

    @staticmethod
    def draw_skeleton(frame: np.ndarray, pose_lms, left_lms, right_lms) -> None:
        h, w = frame.shape[:2]

        def draw_chain(landmarks, connections, line_color, joint_color, radius=3):
            if landmarks is None:
                return
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            for a, b in connections:
                if a < len(pts) and b < len(pts):
                    cv2.line(frame, pts[a], pts[b], line_color, 2, cv2.LINE_AA)
            for x, y in pts:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(frame, (x, y), radius, joint_color, -1, cv2.LINE_AA)

        draw_chain(pose_lms, POSE_CONNECTIONS, (56, 189, 248), (16, 185, 129), radius=3)
        draw_chain(left_lms, HAND_CONNECTIONS, (192, 132, 252), (244, 114, 182), radius=4)
        draw_chain(right_lms, HAND_CONNECTIONS, (251, 146, 60), (250, 204, 21), radius=4)

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        if self._hands is not None:
            self._hands.close()
            self._hands = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def format_sign_name(label: str) -> str:
    return label.replace("_", " ").strip().title()


# ---------------------------------------------------------------------------
# Desktop Application UI
# ---------------------------------------------------------------------------
class ISLDesktopApp(ctk.CTk):
    """Dark-mode 2-column desktop dashboard for live ISL motion recognition."""

    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("ISL Motion Sign Translator")
        self.geometry("1280x760")
        self.minsize(1040, 660)
        self.configure(fg_color="#0B1120")

        # Shared state protected by lock
        self._state_lock = threading.Lock()
        self._model: Optional[ISLMotionLSTM] = None
        self._labels: List[str] = []
        self._seq_len: int = SEQUENCE_LENGTH
        self._model_name: str = ""

        self._conf_threshold: float = 0.70
        self._stability_frames: int = 8
        self._show_skeleton: bool = True

        # Sentence / prediction state
        self._sentence: List[str] = []
        self._recent_preds: deque = deque(maxlen=20)
        self._tts_lock = threading.Lock()

        # Background worker & UI queue
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._ui_queue: queue.Queue = queue.Queue(maxsize=2)
        self._extractor: Optional[TasksHolisticExtractor] = None
        self._extractor_ready = False
        self._extractor_error: Optional[str] = None
        self._is_running = False
        self._current_video_path: Optional[str] = None

        self._build_ui()
        self._auto_load_default_model()
        self._init_mediapipe_async()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._poll_ui_queue)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=62, uniform="col")
        self.grid_columnconfigure(1, weight=38, uniform="col")
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_left_panel()
        self._build_right_panel()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(
            self,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1F2937",
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(14, 8))
        header.grid_columnconfigure(1, weight=1)

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.grid(row=0, column=0, sticky="w", padx=16, pady=10)

        ctk.CTkLabel(
            title_box,
            text="ISL Motion Sign Translator",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left")

        self.model_pill = ctk.CTkLabel(
            header,
            text="No model loaded",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#FBBF24",
            fg_color="#292524",
            corner_radius=14,
            padx=12,
            pady=5,
        )
        self.model_pill.grid(row=0, column=1, sticky="w", padx=10, pady=10)

        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.grid(row=0, column=2, sticky="e", padx=14, pady=10)

        self.load_model_btn = ctk.CTkButton(
            controls,
            text="Load Model (.pt)",
            width=130,
            height=34,
            fg_color="#1E293B",
            hover_color="#334155",
            border_width=1,
            border_color="#475569",
            command=self._on_pick_model,
        )
        self.load_model_btn.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            controls,
            text="Cam:",
            font=ctk.CTkFont(size=12),
            text_color="#94A3B8",
        ).pack(side="left", padx=(4, 4))

        self.camera_var = ctk.StringVar(value="0")
        self.camera_menu = ctk.CTkOptionMenu(
            controls,
            values=["0", "1", "2"],
            variable=self.camera_var,
            width=64,
            height=34,
            fg_color="#1E293B",
            button_color="#334155",
            button_hover_color="#475569",
        )
        self.camera_menu.pack(side="left", padx=(0, 8))

        self.camera_btn = ctk.CTkButton(
            controls,
            text="Start Camera",
            width=126,
            height=34,
            fg_color="#059669",
            hover_color="#047857",
            font=ctk.CTkFont(weight="bold"),
            command=self._on_toggle_camera,
        )
        self.camera_btn.pack(side="left", padx=(0, 8))

        self.video_btn = ctk.CTkButton(
            controls,
            text="Open Video File",
            width=130,
            height=34,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            font=ctk.CTkFont(weight="bold"),
            command=self._on_open_video,
        )
        self.video_btn.pack(side="left")

    def _build_left_panel(self) -> None:
        left = ctk.CTkFrame(
            self,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1F2937",
        )
        left.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=(4, 16))
        left.grid_rowconfigure(0, weight=0)
        left.grid_rowconfigure(1, weight=1)
        left.grid_rowconfigure(2, weight=0)
        left.grid_columnconfigure(0, weight=1)

        top_bar = ctk.CTkFrame(left, fg_color="transparent")
        top_bar.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 6))
        top_bar.grid_columnconfigure(0, weight=1)

        self.feed_title = ctk.CTkLabel(
            top_bar,
            text="Live Camera Feed",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#E2E8F0",
        )
        self.feed_title.grid(row=0, column=0, sticky="w")

        self.skeleton_var = ctk.BooleanVar(value=True)
        self.skeleton_switch = ctk.CTkSwitch(
            top_bar,
            text="Show Skeleton",
            variable=self.skeleton_var,
            onvalue=True,
            offvalue=False,
            progress_color="#10B981",
            command=self._on_toggle_skeleton,
        )
        self.skeleton_switch.grid(row=0, column=1, sticky="e")

        canvas_frame = ctk.CTkFrame(
            left,
            fg_color="#050811",
            corner_radius=10,
            border_width=1,
            border_color="#1E293B",
        )
        canvas_frame.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            canvas_frame,
            text="Click 'Start Camera' or 'Open Video File' to begin.\n\nDrop isl_motion_lstm.pt into models/ or click 'Load Model (.pt)'.",
            font=ctk.CTkFont(size=14),
            text_color="#64748B",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        status_bar = ctk.CTkFrame(
            left,
            fg_color="#0F172A",
            corner_radius=8,
            height=38,
        )
        status_bar.grid(row=2, column=0, sticky="ew", padx=12, pady=(6, 12))
        status_bar.grid_columnconfigure(2, weight=1)

        self.fps_label = ctk.CTkLabel(
            status_bar,
            text="FPS: 0.0",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#38BDF8",
        )
        self.fps_label.grid(row=0, column=0, padx=(12, 16), pady=8, sticky="w")

        self.buffer_label = ctk.CTkLabel(
            status_bar,
            text="Buffer: 0/30 frames",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#A78BFA",
        )
        self.buffer_label.grid(row=0, column=1, padx=(0, 16), pady=8, sticky="w")

        self.status_label = ctk.CTkLabel(
            status_bar,
            text="Initializing MediaPipe...",
            font=ctk.CTkFont(size=12),
            text_color="#94A3B8",
            anchor="e",
        )
        self.status_label.grid(row=0, column=2, padx=(0, 12), pady=8, sticky="e")

    def _build_right_panel(self) -> None:
        right = ctk.CTkFrame(
            self,
            fg_color="#111827",
            corner_radius=12,
            border_width=1,
            border_color="#1F2937",
        )
        right.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=(4, 16))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        # 1. Detected Sign Card
        sign_card = ctk.CTkFrame(
            right,
            fg_color="#0F172A",
            corner_radius=10,
            border_width=1,
            border_color="#1E293B",
        )
        sign_card.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 8))
        sign_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            sign_card,
            text="DETECTED SIGN",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#64748B",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 2))

        sign_row = ctk.CTkFrame(sign_card, fg_color="transparent")
        sign_row.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))
        sign_row.grid_columnconfigure(0, weight=1)

        self.detected_sign_label = ctk.CTkLabel(
            sign_row,
            text="—",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color="#F8FAFC",
            anchor="w",
        )
        self.detected_sign_label.grid(row=0, column=0, sticky="w")

        self.detected_conf_label = ctk.CTkLabel(
            sign_row,
            text="0.0%",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#10B981",
            fg_color="#064E3B",
            corner_radius=10,
            padx=12,
            pady=4,
        )
        self.detected_conf_label.grid(row=0, column=1, sticky="e")

        # 2. Sentence Transcript Box
        transcript_card = ctk.CTkFrame(
            right,
            fg_color="#0F172A",
            corner_radius=10,
            border_width=1,
            border_color="#1E293B",
        )
        transcript_card.grid(row=1, column=0, sticky="nsew", padx=14, pady=6)
        transcript_card.grid_columnconfigure(0, weight=1)
        transcript_card.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            transcript_card,
            text="SENTENCE TRANSCRIPT",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#64748B",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        self.transcript_box = ctk.CTkTextbox(
            transcript_card,
            font=ctk.CTkFont(size=15),
            fg_color="#090D16",
            text_color="#F1F5F9",
            border_width=1,
            border_color="#1E293B",
            wrap="word",
        )
        self.transcript_box.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 8))
        self.transcript_box.configure(state="disabled")

        btn_row = ctk.CTkFrame(transcript_card, fg_color="transparent")
        btn_row.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 10))
        for i in range(4):
            btn_row.grid_columnconfigure(i, weight=1)

        self.speak_btn = ctk.CTkButton(
            btn_row,
            text="Speak (TTS)",
            height=32,
            fg_color="#0EA5E9",
            hover_color="#0284C7",
            command=self._on_speak,
        )
        self.speak_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.undo_btn = ctk.CTkButton(
            btn_row,
            text="Undo",
            height=32,
            fg_color="#1E293B",
            hover_color="#334155",
            command=self._on_undo,
        )
        self.undo_btn.grid(row=0, column=1, sticky="ew", padx=4)

        self.copy_btn = ctk.CTkButton(
            btn_row,
            text="Copy",
            height=32,
            fg_color="#1E293B",
            hover_color="#334155",
            command=self._on_copy,
        )
        self.copy_btn.grid(row=0, column=2, sticky="ew", padx=4)

        self.clear_btn = ctk.CTkButton(
            btn_row,
            text="Clear",
            height=32,
            fg_color="#7F1D1D",
            hover_color="#991B1B",
            command=self._on_clear,
        )
        self.clear_btn.grid(row=0, column=3, sticky="ew", padx=(4, 0))

        # 3. Top-5 Live Probabilities
        probs_card = ctk.CTkFrame(
            right,
            fg_color="#0F172A",
            corner_radius=10,
            border_width=1,
            border_color="#1E293B",
        )
        probs_card.grid(row=2, column=0, sticky="ew", padx=14, pady=6)
        probs_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            probs_card,
            text="TOP-5 LIVE PROBABILITIES",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#64748B",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 6))

        self.prob_rows = []
        for idx in range(5):
            row_frame = ctk.CTkFrame(probs_card, fg_color="transparent")
            row_frame.grid(row=idx + 1, column=0, sticky="ew", padx=14, pady=3)
            row_frame.grid_columnconfigure(1, weight=1)

            name_lbl = ctk.CTkLabel(
                row_frame,
                text="—",
                width=120,
                anchor="w",
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color="#CBD5E1",
            )
            name_lbl.grid(row=0, column=0, sticky="w", padx=(0, 8))

            bar = ctk.CTkProgressBar(
                row_frame,
                height=12,
                fg_color="#1E293B",
                progress_color="#3B82F6",
            )
            bar.set(0.0)
            bar.grid(row=0, column=1, sticky="ew", padx=(0, 8))

            pct_lbl = ctk.CTkLabel(
                row_frame,
                text="0.0%",
                width=48,
                anchor="e",
                font=ctk.CTkFont(size=12),
                text_color="#94A3B8",
            )
            pct_lbl.grid(row=0, column=2, sticky="e")

            self.prob_rows.append((name_lbl, bar, pct_lbl))

        ctk.CTkFrame(probs_card, fg_color="transparent", height=6).grid(row=6, column=0)

        # 4. Live Tuning Sliders
        sliders_card = ctk.CTkFrame(
            right,
            fg_color="#0F172A",
            corner_radius=10,
            border_width=1,
            border_color="#1E293B",
        )
        sliders_card.grid(row=3, column=0, sticky="ew", padx=14, pady=(6, 14))
        sliders_card.grid_columnconfigure(0, weight=1)

        conf_hdr = ctk.CTkFrame(sliders_card, fg_color="transparent")
        conf_hdr.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 2))
        conf_hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            conf_hdr,
            text="Confidence Threshold",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#CBD5E1",
        ).grid(row=0, column=0, sticky="w")

        self.conf_val_lbl = ctk.CTkLabel(
            conf_hdr,
            text="0.70 (70%)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#38BDF8",
        )
        self.conf_val_lbl.grid(row=0, column=1, sticky="e")

        self.conf_slider = ctk.CTkSlider(
            sliders_card,
            from_=0.40,
            to=0.95,
            number_of_steps=55,
            command=self._on_conf_change,
        )
        self.conf_slider.set(0.70)
        self.conf_slider.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))

        stab_hdr = ctk.CTkFrame(sliders_card, fg_color="transparent")
        stab_hdr.grid(row=2, column=0, sticky="ew", padx=14, pady=(2, 2))
        stab_hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            stab_hdr,
            text="Stability Frames",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#CBD5E1",
        ).grid(row=0, column=0, sticky="w")

        self.stab_val_lbl = ctk.CTkLabel(
            stab_hdr,
            text="8 frames",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#A78BFA",
        )
        self.stab_val_lbl.grid(row=0, column=1, sticky="e")

        self.stab_slider = ctk.CTkSlider(
            sliders_card,
            from_=3,
            to=15,
            number_of_steps=12,
            command=self._on_stab_change,
        )
        self.stab_slider.set(8)
        self.stab_slider.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 12))

    # ------------------------------------------------------------------
    # Model & MediaPipe Initialization
    # ------------------------------------------------------------------
    def _auto_load_default_model(self) -> None:
        if DEFAULT_MODEL_PATH.exists():
            self._load_model_from_path(DEFAULT_MODEL_PATH)

    def _load_model_from_path(self, path: Path) -> None:
        try:
            model, labels, meta = load_model_checkpoint(path)
            seq_len = int(meta.get("sequence_length", SEQUENCE_LENGTH))
            with self._state_lock:
                self._model = model
                self._labels = labels
                self._seq_len = seq_len
                self._model_name = path.name
                self._recent_preds.clear()

            self.model_pill.configure(
                text=f"{path.name} • {len(labels)} signs",
                text_color="#34D399",
                fg_color="#064E3B",
            )
            self._set_status(f"Loaded {path.name} ({len(labels)} classes)")
        except Exception as exc:
            self.model_pill.configure(
                text="Model load failed",
                text_color="#F87171",
                fg_color="#450A0A",
            )
            self._set_status(f"Failed to load model: {exc}")

    def _init_mediapipe_async(self) -> None:
        def worker():
            try:
                ensure_mediapipe_models(
                    status_cb=lambda msg: self.after(0, lambda m=msg: self._set_status(m))
                )
                self.after(0, lambda: self._set_status("Loading MediaPipe Tasks models..."))
                extractor = TasksHolisticExtractor()
                self._extractor = extractor
                self._extractor_ready = True
                self.after(0, lambda: self._set_status("Ready"))
            except Exception as exc:
                self._extractor_error = str(exc)
                self.after(0, lambda e=exc: self._set_status(f"MediaPipe init error: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    # UI Event Callbacks
    # ------------------------------------------------------------------
    def _on_pick_model(self) -> None:
        initial_dir = str(BASE_DIR / "models") if (BASE_DIR / "models").exists() else str(BASE_DIR)
        file_path = filedialog.askopenfilename(
            title="Select PyTorch ISL Checkpoint (.pt)",
            initialdir=initial_dir,
            filetypes=[("PyTorch Checkpoint", "*.pt *.pth"), ("All Files", "*.*")],
        )
        if file_path:
            self._load_model_from_path(Path(file_path))

    def _on_toggle_camera(self) -> None:
        if self._is_running:
            self._stop_capture()
        else:
            cam_idx = int(self.camera_var.get())
            self._start_capture(source=cam_idx, video_path=None)

    def _on_open_video(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Open Sign Language Video File",
            initialdir=str(BASE_DIR),
            filetypes=[
                ("Video Files", "*.mp4 *.mov *.avi *.mkv *.webm"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return
        if self._is_running:
            self._stop_capture()
        self._start_capture(source=file_path, video_path=file_path)

    def _on_toggle_skeleton(self) -> None:
        with self._state_lock:
            self._show_skeleton = bool(self.skeleton_var.get())

    def _on_conf_change(self, value: float) -> None:
        val = round(float(value), 2)
        with self._state_lock:
            self._conf_threshold = val
        self.conf_val_lbl.configure(text=f"{val:.2f} ({int(round(val * 100))}%)")

    def _on_stab_change(self, value: float) -> None:
        val = int(round(float(value)))
        with self._state_lock:
            self._stability_frames = val
        self.stab_val_lbl.configure(text=f"{val} frames")

    def _on_speak(self) -> None:
        with self._state_lock:
            text = " ".join(self._sentence).strip()
        if not text:
            self._set_status("Transcript is empty")
            return
        if pyttsx3 is None:
            self._set_status("TTS unavailable (install pyttsx3)")
            return

        def speak_worker():
            if not self._tts_lock.acquire(blocking=False):
                return
            try:
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                self.after(0, lambda e=exc: self._set_status(f"TTS error: {e}"))
            finally:
                self._tts_lock.release()

        threading.Thread(target=speak_worker, daemon=True).start()

    def _on_undo(self) -> None:
        with self._state_lock:
            if self._sentence:
                self._sentence.pop()
            text = " ".join(self._sentence)
        self._update_transcript_box(text)

    def _on_copy(self) -> None:
        with self._state_lock:
            text = " ".join(self._sentence).strip()
        self.clipboard_clear()
        if text:
            self.clipboard_append(text)
            self._set_status("Copied transcript to clipboard")
        else:
            self._set_status("Nothing to copy")

    def _on_clear(self) -> None:
        with self._state_lock:
            self._sentence.clear()
            self._recent_preds.clear()
        self._update_transcript_box("")

    # ------------------------------------------------------------------
    # Background Capture & Inference Loop
    # ------------------------------------------------------------------
    def _start_capture(self, source, video_path: Optional[str]) -> None:
        if self._extractor_error:
            self._set_status(f"MediaPipe error: {self._extractor_error}")
            return
        if not self._extractor_ready:
            self._set_status("Please wait — MediaPipe models are still loading...")
            return

        self._stop_event.clear()
        self._is_running = True
        self._current_video_path = video_path

        self.camera_btn.configure(
            text="Stop Camera" if video_path is None else "Stop Video",
            fg_color="#DC2626",
            hover_color="#B91C1C",
        )
        self.feed_title.configure(
            text="Live Camera Feed" if video_path is None else f"Video File: {Path(video_path).name}"
        )
        self._set_status("Starting capture...")

        self._worker_thread = threading.Thread(
            target=self._capture_loop,
            args=(source, video_path is not None),
            daemon=True,
        )
        self._worker_thread.start()

    def _stop_capture(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None
        self._is_running = False
        self._current_video_path = None
        self.camera_btn.configure(
            text="Start Camera",
            fg_color="#059669",
            hover_color="#047857",
        )
        self.fps_label.configure(text="FPS: 0.0")
        self._set_status("Stopped")

    def _capture_loop(self, source, is_video_file: bool) -> None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self._push_ui({"status": f"Could not open source: {source}", "ended": True})
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_delay = (1.0 / src_fps) if (is_video_file and src_fps and 1.0 < src_fps <= 60.0) else 0.0

        window: deque = deque(maxlen=SEQUENCE_LENGTH)
        frame_count = 0
        fps_smooth = 0.0
        last_time = time.perf_counter()

        latest_probs: Optional[np.ndarray] = None
        latest_labels: List[str] = []
        top_sign_text = "—"
        top_conf = 0.0

        try:
            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    status_msg = "Video playback finished" if is_video_file else "Camera disconnected"
                    self._push_ui({"status": status_msg, "ended": True})
                    break

                if not is_video_file:
                    frame = cv2.flip(frame, 1)

                with self._state_lock:
                    model = self._model
                    labels = list(self._labels)
                    seq_len = self._seq_len
                    threshold = self._conf_threshold
                    stability = self._stability_frames
                    show_skeleton = self._show_skeleton

                if window.maxlen != seq_len:
                    window = deque(window, maxlen=seq_len)

                pose_lms, left_lms, right_lms = self._extractor.detect(frame)
                keypoints = self._extractor.extract_keypoints(pose_lms, left_lms, right_lms)
                window.append(keypoints)

                if show_skeleton:
                    self._extractor.draw_skeleton(frame, pose_lms, left_lms, right_lms)

                frame_count += 1
                sentence_updated: Optional[str] = None

                if model is not None and len(labels) > 0:
                    if len(window) < seq_len:
                        det_status = f"Buffering ({len(window)}/{seq_len})"
                    else:
                        det_status = "Detecting..."
                        if frame_count % INFERENCE_STRIDE == 0 or latest_probs is None:
                            seq_np = np.stack(window, axis=0).astype(np.float32)
                            seq_tensor = torch.from_numpy(seq_np).unsqueeze(0)
                            with torch.no_grad():
                                logits = model(seq_tensor)
                                latest_probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                            latest_labels = labels

                            top_idx = int(np.argmax(latest_probs))
                            top_conf = float(latest_probs[top_idx])
                            raw_label = labels[top_idx]

                            if top_conf >= threshold:
                                top_sign_text = format_sign_name(raw_label)
                                pred_token = raw_label
                            else:
                                top_sign_text = "Uncertain"
                                pred_token = "no_sign"

                            with self._state_lock:
                                self._recent_preds.append(pred_token)
                                recent_slice = list(self._recent_preds)[-stability:]
                                if (
                                    len(recent_slice) == stability
                                    and len(set(recent_slice)) == 1
                                    and recent_slice[-1] != "no_sign"
                                ):
                                    word = format_sign_name(recent_slice[-1])
                                    if not self._sentence or self._sentence[-1] != word:
                                        self._sentence.append(word)
                                        sentence_updated = " ".join(self._sentence)
                else:
                    det_status = "Preview only (no model loaded)"

                now = time.perf_counter()
                dt = max(now - last_time, 1e-4)
                last_time = now
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

                top5 = []
                if latest_probs is not None and len(latest_labels) == len(latest_probs):
                    order = np.argsort(latest_probs)[::-1][:5]
                    top5 = [(format_sign_name(latest_labels[i]), float(latest_probs[i])) for i in order]

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                payload = {
                    "rgb": rgb_frame,
                    "fps": fps_smooth,
                    "buf": len(window),
                    "seq_len": seq_len,
                    "status": det_status,
                    "top_sign": top_sign_text,
                    "top_conf": top_conf,
                    "top5": top5,
                    "sentence": sentence_updated,
                }
                self._push_ui(payload)

                if frame_delay > 0.0:
                    elapsed = time.perf_counter() - loop_start
                    remaining = frame_delay - elapsed
                    if remaining > 0.002:
                        time.sleep(remaining)
        finally:
            cap.release()

    def _push_ui(self, payload: Dict) -> None:
        try:
            while self._ui_queue.full():
                self._ui_queue.get_nowait()
            self._ui_queue.put_nowait(payload)
        except queue.Full:
            pass

    def _poll_ui_queue(self) -> None:
        latest = None
        while True:
            try:
                latest = self._ui_queue.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            if "rgb" in latest:
                self._render_frame(latest["rgb"])
                self.fps_label.configure(text=f"FPS: {latest['fps']:.1f}")
                self.buffer_label.configure(text=f"Buffer: {latest['buf']}/{latest['seq_len']} frames")
                self.detected_sign_label.configure(text=latest["top_sign"])
                self.detected_conf_label.configure(text=f"{latest['top_conf'] * 100:.1f}%")
                self._update_top5(latest["top5"])
                if latest.get("sentence") is not None:
                    self._update_transcript_box(latest["sentence"])

            if "status" in latest:
                self._set_status(latest["status"])

            if latest.get("ended"):
                self._is_running = False
                self.camera_btn.configure(
                    text="Start Camera",
                    fg_color="#059669",
                    hover_color="#047857",
                )
                self.fps_label.configure(text="FPS: 0.0")

        self.after(20, self._poll_ui_queue)

    def _render_frame(self, rgb_frame: np.ndarray) -> None:
        fh, fw = rgb_frame.shape[:2]
        avail_w = self.video_label.winfo_width()
        avail_h = self.video_label.winfo_height()
        if avail_w < 100 or avail_h < 100:
            avail_w, avail_h = 740, 520

        scale = min(avail_w / fw, avail_h / fh)
        new_w = max(1, int(fw * scale))
        new_h = max(1, int(fh * scale))

        resized = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pil_img = Image.fromarray(resized)
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
        self.video_label.configure(image=ctk_img, text="")
        self.video_label._current_img = ctk_img

    def _update_top5(self, top5: List[Tuple[str, float]]) -> None:
        for idx, (name_lbl, bar, pct_lbl) in enumerate(self.prob_rows):
            if idx < len(top5):
                name, prob = top5[idx]
                name_lbl.configure(text=name)
                bar.set(max(0.0, min(1.0, prob)))
                pct_lbl.configure(text=f"{prob * 100:4.1f}%")
            else:
                name_lbl.configure(text="—")
                bar.set(0.0)
                pct_lbl.configure(text="0.0%")

    def _update_transcript_box(self, text: str) -> None:
        self.transcript_box.configure(state="normal")
        self.transcript_box.delete("1.0", "end")
        if text:
            self.transcript_box.insert("1.0", text)
        self.transcript_box.configure(state="disabled")

    def _set_status(self, msg: str) -> None:
        self.status_label.configure(text=msg)

    def _on_close(self) -> None:
        self._stop_capture()
        if self._extractor is not None:
            try:
                self._extractor.close()
            except Exception:
                pass
        self.destroy()


def main() -> None:
    app = ISLDesktopApp()
    app.mainloop()


if __name__ == "__main__":
    main()
