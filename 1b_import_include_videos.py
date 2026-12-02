"""
Step 1B (Alternative to webcam recording): Import video clips from the INCLUDE / INCLUDE-50
Indian Sign Language dataset into the project's `data/<sign>/clip_XXX.npy` format.

Supports both:
  - Nested INCLUDE layout:   <include_dir>/<Category>/<48. Hello>/MVI_0001.MOV
  - Flat class-folder layout: <include_dir>/<hello>/video_01.mp4

Usage examples:
  # Import all signs inside a downloaded INCLUDE category folder (e.g., Greetings)
  python 1b_import_include_videos.py --include-dir path/to/Greetings

  # Import only specific signs from the full INCLUDE dataset
  python 1b_import_include_videos.py --include-dir path/to/INCLUDE --signs hello thank_you help please sorry

  # Then train and run live prediction as usual:
  python 2_train_model.py
  python 3_realtime_predict.py
"""

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

import config
from utils.keypoints import HolisticDetector, extract_keypoints

VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".webm"}


def clean_sign_name(folder_name: str) -> str:
    """Normalize INCLUDE folder names like '48. Hello' or 'Thank You' -> 'hello', 'thank_you'."""
    name = re.sub(r"^\d+\.\s*", "", folder_name.strip())
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return name


def discover_videos(include_dir: Path, selected_signs: Optional[List[str]] = None) -> Dict[str, List[Path]]:
    """Recursively find video files grouped by their cleaned parent folder name."""
    if not include_dir.exists():
        raise FileNotFoundError(f"INCLUDE directory not found: {include_dir}")

    allowed = {clean_sign_name(s) for s in selected_signs} if selected_signs else None
    grouped: Dict[str, List[Path]] = {}

    for path in sorted(include_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        sign_name = clean_sign_name(path.parent.name)
        if not sign_name:
            continue
        if allowed is not None and sign_name not in allowed:
            continue
        grouped.setdefault(sign_name, []).append(path)

    return grouped


def sample_frame_indices(total_frames: int, target_len: int) -> np.ndarray:
    """Evenly sample `target_len` frame indices across a video of length `total_frames`."""
    if total_frames <= 0:
        return np.array([], dtype=np.int64)
    return np.linspace(0, total_frames - 1, target_len).round().astype(np.int64)


def extract_video_sequence(
    video_path: Path,
    detector: HolisticDetector,
    target_len: int,
) -> Optional[np.ndarray]:
    """Read a video clip, evenly sample `target_len` frames, and extract (T, 258) keypoints."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Could not open video: {video_path}")
        return None

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 4:
        print(f"[WARN] Video too short ({len(frames)} frames): {video_path.name}")
        return None

    indices = sample_frame_indices(len(frames), target_len)
    keypoints_seq = []
    for idx in indices:
        results = detector.process(frames[int(idx)])
        keypoints_seq.append(extract_keypoints(results, normalize=True))

    return np.stack(keypoints_seq, axis=0).astype(np.float32)


def import_include(
    include_dir: Path,
    selected_signs: Optional[List[str]],
    max_per_sign: Optional[int],
    seq_len: int,
) -> None:
    grouped = discover_videos(include_dir, selected_signs)
    if not grouped:
        raise ValueError(
            f"No matching video files ({', '.join(sorted(VIDEO_EXTENSIONS))}) found in {include_dir}."
        )

    total_videos = sum(
        min(len(v), max_per_sign) if max_per_sign else len(v) for v in grouped.values()
    )
    print(f"Found {len(grouped)} sign classes ({total_videos} videos to process)...")

    processed = 0
    saved = 0

    with HolisticDetector() as detector:
        for sign_name, video_paths in sorted(grouped.items()):
            out_dir = config.DATA_DIR / sign_name
            out_dir.mkdir(parents=True, exist_ok=True)
            paths = video_paths[:max_per_sign] if max_per_sign else video_paths

            existing = len(list(out_dir.glob("clip_*.npy")))
            clip_idx = existing

            for vp in paths:
                processed += 1
                seq = extract_video_sequence(vp, detector, seq_len)
                if seq is None:
                    continue
                out_file = out_dir / f"clip_{clip_idx:03d}.npy"
                np.save(out_file, seq)
                clip_idx += 1
                saved += 1
                if processed % 10 == 0 or processed == total_videos:
                    print(f"Progress: {processed}/{total_videos} videos processed ({saved} saved)")

    print(f"\nDone! Saved {saved} motion keypoint sequences into {config.DATA_DIR}.")
    print("Tip: Record a few 'no_sign' clips with `python 1_collect_data.py --signs no_sign`")
    print("so the live webcam stays quiet when your hands are resting.")
    print("Next step: python 2_train_model.py")


def main():
    parser = argparse.ArgumentParser(
        description="Convert INCLUDE / INCLUDE-50 ISL videos into .npy keypoint sequences."
    )
    parser.add_argument(
        "--include-dir",
        type=Path,
        required=True,
        help="Path to the unzipped INCLUDE or category folder (e.g., ./INCLUDE/Greetings)",
    )
    parser.add_argument(
        "--signs",
        nargs="+",
        default=None,
        help="Optional list of sign names to import (e.g., hello thank_you help)",
    )
    parser.add_argument(
        "--max-per-sign",
        type=int,
        default=None,
        help="Optional cap on videos per sign class for faster experimentation",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=config.SEQUENCE_LENGTH,
        help="Frames to evenly sample per video (must match config.SEQUENCE_LENGTH)",
    )
    args = parser.parse_args()
    import_include(args.include_dir, args.signs, args.max_per_sign, args.frames)


if __name__ == "__main__":
    main()