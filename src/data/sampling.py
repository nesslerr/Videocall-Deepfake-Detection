"""Timestamp-aware FPS normalization and temporal window generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def compute_target_frame_indices(
    num_frames: int,
    src_fps: float,
    target_fps: float = 25.0,
) -> np.ndarray:
    """Map a video's native frames to timestamp-aligned indices at ``target_fps``.

    Prevents frame-rate mismatch between reference clips and test videos
    (e.g., 60 FPS vs. 30 FPS vs. variable conferencing FPS).
    """
    if num_frames <= 0:
        return np.array([], dtype=np.int64)
    if src_fps <= 0 or target_fps <= 0:
        raise ValueError(f"FPS must be positive (got src_fps={src_fps}, target_fps={target_fps}).")

    duration_sec = num_frames / float(src_fps)
    n_target = max(1, int(round(duration_sec * float(target_fps))))
    timestamps = np.arange(n_target, dtype=np.float64) / float(target_fps)
    raw_indices = np.floor(timestamps * float(src_fps) + 1e-9).astype(np.int64)
    return np.clip(raw_indices, 0, num_frames - 1)


def generate_windows(
    total_steps: int,
    window_length: int = 75,
    stride: int = 37,
    pad_short: bool = False,
) -> list[tuple[int, int]]:
    """Generate ``(start, end)`` index slices for overlapping temporal windows."""
    if window_length <= 0 or stride <= 0:
        raise ValueError("window_length and stride must be positive.")
    if total_steps <= 0:
        return []
    if total_steps < window_length:
        return [(0, total_steps)] if pad_short else []

    windows: list[tuple[int, int]] = []
    start = 0
    while start + window_length <= total_steps:
        windows.append((start, start + window_length))
        start += stride

    # Include tail window if the final frames were not fully covered
    if windows and windows[-1][1] < total_steps:
        tail_start = total_steps - window_length
        if tail_start > windows[-1][0]:
            windows.append((tail_start, total_steps))

    return windows


def sample_uniform_indices(total_steps: int, num_samples: int = 10) -> np.ndarray:
    """Uniformly sample ``num_samples`` indices across ``[0, total_steps - 1]``."""
    if total_steps <= 0 or num_samples <= 0:
        return np.array([], dtype=np.int64)
    if total_steps <= num_samples:
        return np.arange(total_steps, dtype=np.int64)
    return np.linspace(0, total_steps - 1, num=num_samples, dtype=np.int64)


def read_video_frames_at_indices(
    video_path: str | Path,
    target_fps: float = 25.0,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], np.ndarray, dict[str, Any]]:
    """Read RGB frames from a video resampled to ``target_fps`` via OpenCV.

    Returns ``(frames_rgb, frame_indices, metadata)``.
    """
    import cv2  # Local import so pure-math tests work without OpenCV

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 0.0 or np.isnan(src_fps):
            src_fps = target_fps
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        target_indices = compute_target_frame_indices(num_frames, src_fps, target_fps)
        if max_frames is not None and len(target_indices) > max_frames:
            target_indices = target_indices[:max_frames]

        unique_needed = set(int(i) for i in target_indices.tolist())
        decoded_cache: dict[int, np.ndarray] = {}

        frame_idx = 0
        max_needed = max(unique_needed) if unique_needed else -1
        while frame_idx <= max_needed:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx in unique_needed:
                decoded_cache[frame_idx] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_idx += 1

        frames_rgb: list[np.ndarray] = []
        valid_indices: list[int] = []
        for idx in target_indices.tolist():
            if idx in decoded_cache:
                frames_rgb.append(decoded_cache[idx])
                valid_indices.append(idx)

        meta = {
            "src_fps": src_fps,
            "target_fps": target_fps,
            "src_num_frames": num_frames,
            "sampled_num_frames": len(frames_rgb),
            "width": width,
            "height": height,
        }
        return frames_rgb, np.asarray(valid_indices, dtype=np.int64), meta
    finally:
        cap.release()
