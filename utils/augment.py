"""Data augmentation helpers for 3D keypoint motion sequences."""

import numpy as np


def time_warp_sequence(seq: np.ndarray, speed_factor: float) -> np.ndarray:
    """Resample a (T, F) sequence to simulate signing slightly faster or slower."""
    num_frames, num_features = seq.shape
    new_len = max(4, int(round(num_frames / speed_factor)))
    src_idx = np.linspace(0, num_frames - 1, new_len)
    warped = np.empty((new_len, num_features), dtype=np.float32)
    base_idx = np.arange(num_frames)
    for f in range(num_features):
        warped[:, f] = np.interp(src_idx, base_idx, seq[:, f])

    # Resample back to original length
    out_idx = np.linspace(0, new_len - 1, num_frames)
    out = np.empty((num_frames, num_features), dtype=np.float32)
    warped_base = np.arange(new_len)
    for f in range(num_features):
        out[:, f] = np.interp(out_idx, warped_base, warped[:, f])
    return out


def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply speed jitter, slight spatial scaling, and Gaussian noise to a (T, 258) sequence."""
    aug = seq.astype(np.float32, copy=True)

    # 1. Temporal speed variation (0.85x to 1.15x)
    speed = float(rng.uniform(0.85, 1.15))
    aug = time_warp_sequence(aug, speed)

    # 2. Small random temporal shift (+/- 2 frames, edge-padded)
    shift = int(rng.integers(-2, 3))
    if shift > 0:
        aug = np.concatenate([np.repeat(aug[:1], shift, axis=0), aug[:-shift]], axis=0)
    elif shift < 0:
        s = -shift
        aug = np.concatenate([aug[s:], np.repeat(aug[-1:], s, axis=0)], axis=0)

    # 3. Slight spatial scale jitter (preserves zeroed missing landmarks)
    scale = float(rng.uniform(0.94, 1.06))
    nonzero_mask = np.abs(aug) > 1e-6
    aug = np.where(nonzero_mask, aug * scale, 0.0)

    # 4. Small Gaussian landmark noise
    noise = rng.normal(0.0, 0.008, size=aug.shape).astype(np.float32)
    aug = np.where(nonzero_mask, aug + noise, 0.0)

    return aug.astype(np.float32)
