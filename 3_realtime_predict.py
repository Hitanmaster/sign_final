"""
Step 3: Real-time ISL motion-sign recognition from webcam or video file.

Controls:
  C         : Clear sentence bar
  Backspace : Remove last word
  V         : Speak current sentence (requires optional `pip install pyttsx3`)
  Q         : Quit
"""

import argparse
from collections import deque
from typing import List

import cv2
import numpy as np
import torch

import config
from utils.keypoints import HolisticDetector, draw_styled_landmarks, extract_keypoints
from utils.model import get_device, load_checkpoint


def speak_text(text: str) -> None:
    if not text.strip():
        return
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        print(f"[TTS unavailable] Install pyttsx3 for voice output ({exc})")


def draw_probability_bars(frame: np.ndarray, labels: List[str], probs: np.ndarray) -> None:
    y_start = 82
    for idx, (label, prob) in enumerate(zip(labels, probs)):
        y = y_start + idx * 32
        bar_len = int(prob * 180)
        color = (40, 200, 90) if prob >= config.CONFIDENCE_THRESHOLD else (180, 140, 40)
        cv2.rectangle(frame, (12, y), (192, y + 22), (40, 40, 40), -1)
        cv2.rectangle(frame, (12, y), (12 + bar_len, y + 22), color, -1)
        cv2.putText(
            frame,
            f"{label}: {prob * 100:4.1f}%",
            (18, y + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def run_inference(video_path: str, camera_index: int, threshold: float, stability: int) -> None:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {config.MODEL_PATH}. Run 2_train_model.py first."
        )

    device = get_device()
    model, labels, meta = load_checkpoint(config.MODEL_PATH, device)
    seq_len = int(meta.get("sequence_length", config.SEQUENCE_LENGTH))
    print(f"Loaded model ({len(labels)} signs: {labels}) on {device}")

    source = video_path if video_path else camera_index
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    window = deque(maxlen=seq_len)
    recent_preds = deque(maxlen=stability)
    sentence: List[str] = []
    probs = np.zeros(len(labels), dtype=np.float32)

    with HolisticDetector() as detector:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if not video_path:
                frame = cv2.flip(frame, 1)

            results = detector.process(frame)
            draw_styled_landmarks(frame, results)

            keypoints = extract_keypoints(results)
            window.append(keypoints)

            if len(window) == seq_len:
                seq_tensor = torch.from_numpy(np.stack(window, axis=0)).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = model(seq_tensor)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                top_idx = int(np.argmax(probs))
                top_prob = float(probs[top_idx])
                top_label = labels[top_idx]

                if top_prob >= threshold:
                    recent_preds.append(top_label)
                else:
                    recent_preds.append("no_sign")

                # Commit word only when the last `stability` frames agree
                if (
                    len(recent_preds) == stability
                    and len(set(recent_preds)) == 1
                    and recent_preds[-1] != "no_sign"
                ):
                    word = recent_preds[-1].replace("_", " ")
                    if not sentence or sentence[-1] != word:
                        sentence.append(word)
                        sentence = sentence[-config.MAX_SENTENCE_LEN :]

            # Draw sentence bar at top
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 64), (25, 35, 55), -1)
            sentence_text = " ".join(sentence) if sentence else "Sign in front of the camera..."
            cv2.putText(
                frame,
                sentence_text,
                (16, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            draw_probability_bars(frame, labels, probs)

            # Footer controls hint
            cv2.rectangle(frame, (0, h - 30), (w, h), (20, 20, 20), -1)
            cv2.putText(
                frame,
                "[C] Clear | [Backspace] Undo | [V] Speak | [Q] Quit",
                (12, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("ISL Real-Time Motion Recognition", frame)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("c"), ord("C")):
                sentence.clear()
                recent_preds.clear()
            elif key == 8 and sentence:  # Backspace
                sentence.pop()
            elif key in (ord("v"), ord("V")):
                speak_text(" ".join(sentence))

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Real-time ISL motion-sign recognition.")
    parser.add_argument("--video", type=str, default="", help="Optional path to a video file instead of webcam")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Webcam index")
    parser.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD, help="Confidence threshold")
    parser.add_argument("--stability", type=int, default=config.STABILITY_FRAMES, help="Frames required to confirm a sign")
    args = parser.parse_args()
    run_inference(args.video, args.camera, args.threshold, args.stability)


if __name__ == "__main__":
    main()
