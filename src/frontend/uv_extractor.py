"""Resilient per-frame canonical UV texture map extraction (RetinaFace + 3DDFA-V3)."""

from __future__ import annotations

import abc
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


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
        # Deterministic resize/crop proxy without requiring OpenCV
        h, w = frame_rgb.shape[:2]
        y_idx = np.linspace(0, max(0, h - 1), self.uv_size).astype(np.int64)
        x_idx = np.linspace(0, max(0, w - 1), self.uv_size).astype(np.int64)
        return frame_rgb[np.ix_(y_idx, x_idx)].astype(np.uint8)


class TDDFAV3UVExtractor(UVExtractorBase):
    """Adapter around ``polimi-ispl/CUPID`` & ``3DDFA-V3`` on Colab GPU.

    Lazily imports the cloned external repositories from ``cupid_repo`` / ``tddfa_repo``
    so this codebase stays lightweight and testable on CPU.
    """

    def __init__(
        self,
        cupid_repo: str | Path,
        tddfa_repo: str | Path,
        weights_dir: str | Path | None = None,
        device: str = "cuda",
        uv_size: int = 224,
    ) -> None:
        super().__init__(uv_size=uv_size)
        self.cupid_repo = Path(cupid_repo)
        self.tddfa_repo = Path(tddfa_repo)
        self.weights_dir = Path(weights_dir) if weights_dir else None
        self.device = device
        self._backend: Any = None
        self._initialize_backend()

    def _initialize_backend(self) -> None:
        for repo in (self.cupid_repo, self.tddfa_repo):
            if repo.exists() and str(repo) not in sys.path:
                sys.path.insert(0, str(repo))

        # Try CUPID's bundled UV pipeline first, then 3DDFA-V3 directly.
        # Exact class/module names can be adapted in 01_setup_and_smoke_test.ipynb
        # once polimi-ispl/CUPID is cloned on Colab.
        try:
            from uv_extractor import UVExtractor as CupidUVPipeline  # type: ignore

            self._backend = CupidUVPipeline(device=self.device)
            self._backend_type = "cupid"
            return
        except ImportError:
            pass

        try:
            from face_box import face_box  # type: ignore
            from model.recon import face_model  # type: ignore

            self._backend = {"face_box": face_box, "face_model": face_model}
            self._backend_type = "tddfa_v3"
            return
        except ImportError as exc:
            raise ImportError(
                f"Could not import CUPID or 3DDFA-V3 UV extractor from "
                f"{self.cupid_repo} / {self.tddfa_repo}. "
                "Run notebooks/01_setup_and_smoke_test.ipynb first to clone external repos."
            ) from exc

    def extract_frame_uv(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        if self._backend_type == "cupid":
            return self._backend(frame_rgb)
        raise NotImplementedError(
            "Direct 3DDFA-V3 fallback hook requires wiring the repo's exact args; "
            "verify polimi-ispl/CUPID's UV extraction entrypoint in 01_setup_and_smoke_test.ipynb."
        )
