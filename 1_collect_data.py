"""
Step 1: Collect motion-sign training clips via webcam (or generate synthetic test data).

Controls during webcam recording:
  S : Start recording clips for the current sign
  N : Skip to the next sign
  R : Redo the last saved clip for the current sign
  Q : Quit cleanly (progress is saved automatically)
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import config
from utils.keypoints import HolisticDetector, draw_styled_landmarks, extract_keypoints


def generate_synthetic_dataset(signs, clips_per_sign: int, seq_len: int) -> None:
    """Create distinct synthetic motion trajectories for testing the train/predict pipeline."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    print(f"Generating synthetic motion data for {len(signs)} signs ({clips_per_sign} clips each)...")
    t = np.linspace(0, 2 * np.pi, seq_len, dtype=np.float32)

    for class_idx, sign in enumerate(signs):
        sign_dir = config.DATA_DIR / sign
        sign_dir.mkdir(parents=True, exist_ok=True)
        # Create a unique motion signature per sign across hand & arm dimensions
        base_pattern = np.zeros((seq_len, config.FEATURE_DIM), dtype=np.float32)
        freq = 1.0 + 0.4 * class_idx
        phase = 0.7 * class_idx
        # Pose shoulders (indices 11, 12) visible and centered
        base_pattern[:, 11 * 4 : 11 * 4 + 4] = [-0.5, 0.0, 0.0, 1.0]
        base_pattern[:, 12 * 4 : 12 * 4 + 4] = [0.5, 0.0, 0.0, 1.0]
        # Distinct hand motion trajectories
        for h_offset in (132, 195):
            base_pattern[:, h_offset : h_offset + 63 : 3] = np.sin(freq * t + phase)[:, None] * (0.2 + 0.08 * class_idx)
            base_pattern[:, h_offset + 1 : h_offset + 63 : 3] = np.cos(freq * t + phase)[:, None] * (0.2 + 0.05 * class_idx)

        for clip_idx in range(clips_per_sign):
            noise = rng.normal(0.0, 0.03, size=base_pattern.shape).astype(np.float32)
            sample = base_pattern + noise
            np.save(sign_dir / f"clip_{clip_idx:03d}.npy", sample)

    print(f"Synthetic dataset saved to: {config.DATA_DIR}")


def existing_clip_count(sign_dir: Path) -> int:
    if not sign_dir.exists():
        return 0
    return len(list(sign_dir.glob("clip_*.npy")))


def draw_banner(frame: np.ndarray, title: str, subtitle: str, color=(30, 30, 30)) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 85), color, -1)
    cv2.putText(frame, title, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 220), 1, cv2.LINE_AA)


def collect_webcam(signs, clips_per_sign: int, seq_len: int, camera_index: int) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {camera_index}). "
            "Check camera permissions or try --camera 1."
        )

    print("Webcam opened. Follow the on-screen prompts (Press S to start, N next sign, R redo, Q quit).")

    with HolisticDetector() as detector:
        for sign in signs:
            sign_dir = config.DATA_DIR / sign
            sign_dir.mkdir(parents=True, exist_ok=True)
            clip_idx = existing_clip_count(sign_dir)

            if clip_idx >= clips_per_sign:
                print(f"[SKIP] '{sign}' already has {clip_idx}/{clips_per_sign} clips.")
                continue

            # Wait for user to press S to begin this sign
            waiting = True
            while waiting:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                results = detector.process(frame)
                draw_styled_landmarks(frame, results)
                draw_banner(
                    frame,
                    f"SIGN: {sign.upper()} ({clip_idx}/{clips_per_sign} clips)",
                    "Press [S] to start recording | [N] skip sign | [Q] quit",
                    color=(40, 60, 120),
                )
                cv2.imshow("ISL Motion Data Collector", frame)
                key = cv2.waitKey(10) & 0xFF
                if key in (ord("s"), ord("S")):
                    waiting = False
                elif key in (ord("n"), ord("N")):
                    clip_idx = clips_per_sign
                    waiting = False
                elif key in (ord("q"), ord("Q")):
                    cap.release()
                    cv2.destroyAllWindows()
                    return

            # Record clips for this sign
            while clip_idx < clips_per_sign:
                # 1.5-second prep countdown before each clip
                prep_end = time.time() + 1.5
                abort_sign = False
                while time.time() < prep_end:
                    ret, frame = cap.read()
                    if not ret:
                        abort_sign = True
                        break
                    frame = cv2.flip(frame, 1)
                    results = detector.process(frame)
                    draw_styled_landmarks(frame, results)
                    remaining = max(0.0, prep_end - time.time())
                    draw_banner(
                        frame,
                        f"GET READY: {sign.upper()}  ({remaining:.1f}s)",
                        f"Clip {clip_idx + 1}/{clips_per_sign} | [R] redo previous | [N] next sign | [Q] quit",
                        color=(0, 110, 180),
                    )
                    cv2.imshow("ISL Motion Data Collector", frame)
                    key = cv2.waitKey(10) & 0xFF
                    if key in (ord("q"), ord("Q")):
                        cap.release()
                        cv2.destroyAllWindows()
                        return
                    if key in (ord("n"), ord("N")):
                        abort_sign = True
                        break
                    if key in (ord("r"), ord("R")) and clip_idx > 0:
                        clip_idx -= 1
                        old_file = sign_dir / f"clip_{clip_idx:03d}.npy"
                        if old_file.exists():
                            old_file.unlink()
                        prep_end = time.time() + 1.5

                if abort_sign:
                    break

                # Capture seq_len frames of motion
                sequence = []
                for frame_num in range(seq_len):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                    results = detector.process(frame)
                    draw_styled_landmarks(frame, results)
                    sequence.append(extract_keypoints(results))

                    draw_banner(
                        frame,
                        f"RECORDING: {sign.upper()}  [Frame {frame_num + 1}/{seq_len}]",
                        f"Perform the motion smoothly | Clip {clip_idx + 1}/{clips_per_sign}",
                        color=(20, 20, 180),
                    )
                    # Progress bar at bottom
                    h, w = frame.shape[:2]
                    bar_w = int(w * (frame_num + 1) / seq_len)
                    cv2.rectangle(frame, (0, h - 14), (bar_w, h), (0, 220, 120), -1)

                    cv2.imshow("ISL Motion Data Collector", frame)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                        cap.release()
                        cv2.destroyAllWindows()
                        return

                if len(sequence) == seq_len:
                    out_file = sign_dir / f"clip_{clip_idx:03d}.npy"
                    np.save(out_file, np.stack(sequence, axis=0))
                    print(f"Saved {out_file.relative_to(config.BASE_DIR)}")
                    clip_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print("\nData collection finished! Next step: python 2_train_model.py")


def main():
    parser = argparse.ArgumentParser(description="Collect ISL motion-sign keypoint clips.")
    parser.add_argument("--signs", nargs="+", default=config.SIGNS, help="List of sign names to collect")
    parser.add_argument("--clips", type=int, default=config.SEQUENCES_PER_SIGN, help="Clips per sign")
    parser.add_argument("--frames", type=int, default=config.SEQUENCE_LENGTH, help="Frames per clip")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Webcam index")
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Generate synthetic motion data (no webcam needed) to test training & inference",
    )
    args = parser.parse_args()

    if args.demo_synthetic:
        generate_synthetic_dataset(args.signs, args.clips, args.frames)
    else:
        collect_webcam(args.signs, args.clips, args.frames, args.camera)


if __name__ == "__main__":
    main()
