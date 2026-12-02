"""MediaPipe Holistic keypoint extraction, normalization, and drawing utilities."""

from typing import Optional
import numpy as np


def normalize_keypoint_vector(vec: np.ndarray) -> np.ndarray:
    """
    Normalize a 258-dim keypoint vector relative to the signer's mid-shoulder center
    and shoulder width so predictions are less sensitive to camera distance and position.

    Layout of vec (258 floats):
      - Pose:       indices   0..131 (33 landmarks x [x, y, z, visibility])
      - Left hand:  indices 132..194 (21 landmarks x [x, y, z])
      - Right hand: indices 195..257 (21 landmarks x [x, y, z])
    """
    out = vec.astype(np.float32, copy=True)
    pose = out[:132].reshape(33, 4)
    left_hand = out[132:195].reshape(21, 3)
    right_hand = out[195:258].reshape(21, 3)

    # MediaPipe Pose indices: 11 = left shoulder, 12 = right shoulder
    left_sh = pose[11]
    right_sh = pose[12]

    if left_sh[3] > 0.2 and right_sh[3] > 0.2:
        center_xy = (left_sh[:2] + right_sh[:2]) / 2.0
        shoulder_dist = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
        scale = max(shoulder_dist, 0.05)

        pose[:, :2] = (pose[:, :2] - center_xy) / scale
        pose[:, 2] = pose[:, 2] / scale

        if np.any(np.abs(left_hand) > 1e-6):
            left_hand[:, :2] = (left_hand[:, :2] - center_xy) / scale
            left_hand[:, 2] = left_hand[:, 2] / scale

        if np.any(np.abs(right_hand) > 1e-6):
            right_hand[:, :2] = (right_hand[:, :2] - center_xy) / scale
            right_hand[:, 2] = right_hand[:, 2] / scale

    return np.concatenate([pose.ravel(), left_hand.ravel(), right_hand.ravel()]).astype(np.float32)


def extract_keypoints(results, normalize: bool = True) -> np.ndarray:
    """Extract a 258-dim float32 vector from MediaPipe Holistic results."""
    if results.pose_landmarks:
        pose = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark],
            dtype=np.float32,
        ).ravel()
    else:
        pose = np.zeros(33 * 4, dtype=np.float32)

    if results.left_hand_landmarks:
        lh = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
            dtype=np.float32,
        ).ravel()
    else:
        lh = np.zeros(21 * 3, dtype=np.float32)

    if results.right_hand_landmarks:
        rh = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
            dtype=np.float32,
        ).ravel()
    else:
        rh = np.zeros(21 * 3, dtype=np.float32)

    vec = np.concatenate([pose, lh, rh])
    return normalize_keypoint_vector(vec) if normalize else vec


def draw_styled_landmarks(image: np.ndarray, results) -> None:
    """Overlay MediaPipe pose and hand landmarks onto an OpenCV BGR frame in-place."""
    import mediapipe as mp

    mp_drawing = mp.solutions.drawing_utils
    mp_holistic = mp.solutions.holistic

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=2, circle_radius=2),
        )
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
        )
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image,
            results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
        )


class HolisticDetector:
    """Context manager for MediaPipe Holistic landmark detection."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.model_complexity = model_complexity
        self._holistic: Optional[object] = None

    def __enter__(self):
        import mediapipe as mp

        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "Installed mediapipe version does not expose mp.solutions. "
                "Please install mediapipe==0.10.14 using: pip install -r requirements.txt"
            )
        self._holistic = mp.solutions.holistic.Holistic(
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            model_complexity=self.model_complexity,
        )
        return self

    def process(self, bgr_frame: np.ndarray):
        import cv2

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._holistic.process(rgb)
        rgb.flags.writeable = True
        return results

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._holistic is not None:
            self._holistic.close()
            self._holistic = None
