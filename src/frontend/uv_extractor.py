"""Resilient per-frame & batched GPU canonical UV texture extraction via polimi-ispl/CUPID."""

from __future__ import annotations

import abc
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class UVExtractionResult:
    """Output of per-frame UV extraction with frame coverage and failure telemetry."""

    uv_maps: np.ndarray            # (T, H, W, 3) uint8; zeros for failed frames
    valid_mask: np.ndarray         # (T,) bool
    failed_indices: list[int] = field(default_factory=list)
    error_counts: dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    @property
    def coverage(self) -> float:
        return float(self.valid_mask.mean()) if len(self.valid_mask) > 0 else 0.0


class UVExtractorBase(abc.ABC):
    """Abstract base class for per-frame 224x224 canonical UV texture extraction."""

    def __init__(self, uv_size: int = 224) -> None:
        self.uv_size = uv_size

    @abc.abstractmethod
    def extract_frame_uv(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        """Return a ``(uv_size, uv_size, 3)`` uint8 UV texture map, or ``None`` if no face."""

    def extract_sequence(self, frames_rgb: list[np.ndarray]) -> UVExtractionResult:
        """Extract UV maps for a frame sequence without crashing on low-quality frames."""
        t0 = time.perf_counter()
        n_frames = len(frames_rgb)
        uv_maps = np.zeros((n_frames, self.uv_size, self.uv_size, 3), dtype=np.uint8)
        valid_mask = np.zeros(n_frames, dtype=np.bool_)
        failed_indices: list[int] = []
        errors: Counter[str] = Counter()

        for idx, frame in enumerate(frames_rgb):
            try:
                uv = self.extract_frame_uv(frame)
                if uv is None:
                    failed_indices.append(idx)
                    errors["no_face_detected"] += 1
                    continue
                if uv.shape != (self.uv_size, self.uv_size, 3):
                    import cv2

                    uv = cv2.resize(uv, (self.uv_size, self.uv_size), interpolation=cv2.INTER_LINEAR)
                uv_maps[idx] = uv.astype(np.uint8)
                valid_mask[idx] = True
            except Exception as exc:  # noqa: BLE001 — resilient batch extraction
                failed_indices.append(idx)
                errors[type(exc).__name__] += 1

        return UVExtractionResult(
            uv_maps=uv_maps,
            valid_mask=valid_mask,
            failed_indices=failed_indices,
            error_counts=dict(errors),
            elapsed_sec=time.perf_counter() - t0,
        )


class MockUVExtractor(UVExtractorBase):
    """Deterministic CPU UV extractor for local testing and pipeline dry runs."""

    def __init__(self, uv_size: int = 224, fail_every_n: int | None = None) -> None:
        super().__init__(uv_size=uv_size)
        self.fail_every_n = fail_every_n
        self._counter = 0

    def extract_frame_uv(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        self._counter += 1
        if self.fail_every_n is not None and (self._counter % self.fail_every_n == 0):
            return None
        h, w = frame_rgb.shape[:2]
        y_idx = np.linspace(0, max(0, h - 1), self.uv_size).astype(np.int64)
        x_idx = np.linspace(0, max(0, w - 1), self.uv_size).astype(np.int64)
        return frame_rgb[np.ix_(y_idx, x_idx)].astype(np.uint8)


class TDDFAV3UVExtractor(UVExtractorBase):
    """Batched GPU UV extractor backed by ``polimi-ispl/CUPID`` (``cupid.uv_extractor.FastestUVExtractor``).

    Runs RetinaFace -> 106-pt landmarks -> canonical 224x224 alignment -> 3DDFA-V3 UV rendering
    on GPU in batches, falling back to per-frame extraction if a batch encounters a failed frame.
    """

    def __init__(
        self,
        cupid_repo: str | Path,
        tddfa_repo: str | Path | None = None,
        weights_dir: str | Path | None = None,
        device: str = "cuda",
        uv_size: int = 224,
        batch_size: int = 32,
    ) -> None:
        super().__init__(uv_size=uv_size)
        self.cupid_repo = Path(cupid_repo)
        self.weights_dir = str(weights_dir) if weights_dir else None
        self.device = device
        self.batch_size = batch_size
        self._extractor: Any = None
        self._batch_prep: Any = None
        self._initialize_backend()

    def _initialize_backend(self) -> None:
        if self.cupid_repo.exists() and str(self.cupid_repo) not in sys.path:
            sys.path.insert(0, str(self.cupid_repo))

        try:
            from cupid import weights as cupid_weights  # type: ignore
            from cupid.uv_extractor import FastestUVExtractor, batch_resize_normalize_pad  # type: ignore

            # Resolve weights_dir: check directly, then 'assets/' subfolder, else auto-download via HF Hub
            w_dir: str | None = None
            if self.weights_dir:
                candidate = Path(self.weights_dir)
                marker = cupid_weights.RETINAFACE_FILE
                if (candidate / marker).exists():
                    w_dir = str(candidate)
                elif (candidate / "assets" / marker).exists():
                    w_dir = str(candidate / "assets")
                elif (candidate.parent / marker).exists():
                    w_dir = str(candidate.parent)
            self._extractor = FastestUVExtractor(device=self.device, weights_dir=w_dir)
            self._batch_prep = batch_resize_normalize_pad
        except Exception as exc:
            raise ImportError(
                f"Could not initialize CUPID FastestUVExtractor from {self.cupid_repo}. "
                "Make sure polimi-ispl/CUPID and nvdiffrast are installed (run 01_setup_and_smoke_test.ipynb)."
            ) from exc

    @torch.inference_mode()
    def _extract_batch_tensor(self, batch_rgb: list[np.ndarray]) -> np.ndarray:
        """Run CUPID's GPU UV extractor on a batch of same-sized RGB uint8 frames."""
        frames_np = np.stack(batch_rgb, axis=0)  # (B, H, W, 3) uint8
        video_frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).to(self.device)  # (B, 3, H, W)
        orig_h, orig_w = video_frames.shape[2], video_frames.shape[3]

        transformed_batch, pads = self._batch_prep(video_frames, max_size=self._extractor.max_size)
        aligned_faces = self._extractor.extract_aligned_faces(
            video_frames, transformed_batch, pads, orig_h, orig_w
        )
        uv = self._extractor.extract_uv(aligned_faces)  # (B, 3, 224, 224) float in [0, 1]
        uv_uint8 = (uv.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        return uv_uint8.permute(0, 2, 3, 1).cpu().numpy()  # (B, 224, 224, 3)

    def extract_frame_uv(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        uv_batch = self._extract_batch_tensor([frame_rgb])
        if uv_batch is None or len(uv_batch) == 0:
            return None
        uv = uv_batch[0]
        if int(uv.max()) == 0:
            return None
        return uv

    def extract_sequence(self, frames_rgb: list[np.ndarray]) -> UVExtractionResult:
        """Fast GPU batched UV extraction with automatic per-frame fallback on errors."""
        t0 = time.perf_counter()
        n_frames = len(frames_rgb)
        uv_maps = np.zeros((n_frames, self.uv_size, self.uv_size, 3), dtype=np.uint8)
        valid_mask = np.zeros(n_frames, dtype=np.bool_)
        failed_indices: list[int] = []
        errors: Counter[str] = Counter()

        for start in range(0, n_frames, self.batch_size):
            end = min(start + self.batch_size, n_frames)
            chunk = frames_rgb[start:end]
            try:
                uv_chunk = self._extract_batch_tensor(chunk)
                if len(uv_chunk) == len(chunk):
                    for local_i, uv in enumerate(uv_chunk):
                        g_idx = start + local_i
                        if int(uv.max()) == 0:
                            failed_indices.append(g_idx)
                            errors["no_face_detected"] += 1
                        else:
                            uv_maps[g_idx] = uv
                            valid_mask[g_idx] = True
                    continue
            except (ImportError, ModuleNotFoundError):
                raise
            except Exception:  # noqa: BLE001 — fall back to per-frame to isolate bad frames
                pass

            # Per-frame fallback for this chunk
            for local_i, frame in enumerate(chunk):
                g_idx = start + local_i
                try:
                    uv = self.extract_frame_uv(frame)
                    if uv is None:
                        failed_indices.append(g_idx)
                        errors["no_face_detected"] += 1
                    else:
                        uv_maps[g_idx] = uv
                        valid_mask[g_idx] = True
                except (ImportError, ModuleNotFoundError):
                    raise
                except Exception as exc:  # noqa: BLE001
                    failed_indices.append(g_idx)
                    errors[type(exc).__name__] += 1

        return UVExtractionResult(
            uv_maps=uv_maps,
            valid_mask=valid_mask,
            failed_indices=failed_indices,
            error_counts=dict(errors),
            elapsed_sec=time.perf_counter() - t0,
        )
