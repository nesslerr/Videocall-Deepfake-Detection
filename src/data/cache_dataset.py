"""PyTorch Dataset and identity-balanced sampler for cached CUPID embeddings."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .sampling import generate_windows


def save_video_cache(
    cache_path: str | Path,
    cls_tokens: np.ndarray,
    valid_mask: np.ndarray,
    frame_indices: np.ndarray,
    metadata: dict[str, Any],
    mouth_tokens: np.ndarray | None = None,
    eye_tokens: np.ndarray | None = None,
    patch_tokens: np.ndarray | None = None,
) -> None:
    """Persist per-video frozen CUPID embeddings and telemetry to compressed ``.npz``."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "cls_tokens": cls_tokens.astype(np.float16),
        "valid_mask": valid_mask.astype(np.bool_),
        "frame_indices": frame_indices.astype(np.int64),
        "metadata_json": np.array(json.dumps(metadata)),
    }
    if mouth_tokens is not None:
        payload["mouth_tokens"] = mouth_tokens.astype(np.float16)
    if eye_tokens is not None:
        payload["eye_tokens"] = eye_tokens.astype(np.float16)
    if patch_tokens is not None:
        payload["patch_tokens"] = patch_tokens.astype(np.float16)
    np.savez_compressed(path, **payload)


def load_video_cache(cache_path: str | Path) -> dict[str, Any]:
    """Load a cached video ``.npz`` file into float32 numpy arrays and metadata."""
    with np.load(cache_path, allow_pickle=False) as data:
        result: dict[str, Any] = {
            "cls_tokens": data["cls_tokens"].astype(np.float32),
            "valid_mask": data["valid_mask"].astype(np.bool_),
            "frame_indices": data["frame_indices"].astype(np.int64),
            "metadata": json.loads(str(data["metadata_json"].item())),
        }
        if "mouth_tokens" in data:
            result["mouth_tokens"] = data["mouth_tokens"].astype(np.float32)
        if "eye_tokens" in data:
            result["eye_tokens"] = data["eye_tokens"].astype(np.float32)
        if "patch_tokens" in data:
            result["patch_tokens"] = data["patch_tokens"].astype(np.float32)
    return result


def build_frame_features(
    cache_data: dict[str, Any],
    input_mode: str = "cls",
) -> np.ndarray:
    """Assemble per-frame feature matrix ``(T, D)`` from cached CUPID tokens.

    Supported ``input_mode`` values:
    - ``"cls"``: global `[CLS]` token ``(T, 192)``
    - ``"mouth_mean"``: mean-pooled canonical mouth-region UV patches ``(T, 192)``
    - ``"mouth_flat"``: flattened mouth-region UV patches ``(T, K * 192)``
    - ``"cls_and_mouth"``: concatenation of `[CLS]` and mean mouth patch ``(T, 384)``
    """
    cls_tokens = cache_data["cls_tokens"]
    if input_mode == "cls":
        return cls_tokens

    if input_mode in ("mouth_mean", "mouth_flat", "cls_and_mouth"):
        if "mouth_tokens" not in cache_data:
            raise KeyError(f"input_mode='{input_mode}' requires 'mouth_tokens' in cache.")
        mouth_tokens = cache_data["mouth_tokens"]  # (T, K, 192)
        if input_mode == "mouth_mean":
            return mouth_tokens.mean(axis=1)
        if input_mode == "mouth_flat":
            t_len = mouth_tokens.shape[0]
            return mouth_tokens.reshape(t_len, -1)
        return np.concatenate([cls_tokens, mouth_tokens.mean(axis=1)], axis=-1)

    if input_mode in ("eye_mean", "eye_flat", "cls_and_eye"):
        if "eye_tokens" not in cache_data:
            raise KeyError(f"input_mode='{input_mode}' requires 'eye_tokens' in cache.")
        eye_tokens = cache_data["eye_tokens"]  # (T, K_eye, 192)
        if input_mode == "eye_mean":
            return eye_tokens.mean(axis=1)
        if input_mode == "eye_flat":
            t_len = eye_tokens.shape[0]
            return eye_tokens.reshape(t_len, -1)
        return np.concatenate([cls_tokens, eye_tokens.mean(axis=1)], axis=-1)

    raise ValueError(f"Unsupported input_mode: {input_mode}")


class CachedWindowDataset(Dataset):
    """Windowed sequence dataset over cached real-only (or evaluation) CUPID embeddings."""

    def __init__(
        self,
        cache_paths: list[str | Path],
        window_length: int = 75,
        stride: int = 37,
        input_mode: str = "cls",
        min_valid_ratio: float = 0.5,
        real_only: bool = True,
        pad_short: bool = False,
    ) -> None:
        self.window_length = window_length
        self.stride = stride
        self.input_mode = input_mode
        self.min_valid_ratio = min_valid_ratio
        self.pad_short = pad_short

        self.video_entries: list[dict[str, Any]] = []
        self.window_index: list[tuple[int, int, int]] = []  # (video_idx, start, end)
        self.subject_to_label: dict[str, int] = {}

        for path in cache_paths:
            data = load_video_cache(path)
            meta = data["metadata"]
            if real_only and bool(meta.get("is_fake", False)):
                continue

            valid_mask = data["valid_mask"]
            total_steps = len(valid_mask)
            windows = generate_windows(
                total_steps=total_steps,
                window_length=window_length,
                stride=stride,
                pad_short=pad_short,
            )

            valid_windows: list[tuple[int, int]] = []
            for start, end in windows:
                ratio = float(valid_mask[start:end].mean()) if end > start else 0.0
                if ratio >= min_valid_ratio:
                    valid_windows.append((start, end))

            if not valid_windows:
                continue

            subject_id = str(meta.get("subject_id", "unknown"))
            if subject_id not in self.subject_to_label:
                self.subject_to_label[subject_id] = len(self.subject_to_label)

            vid_idx = len(self.video_entries)
            self.video_entries.append(
                {
                    "cache_path": str(path),
                    "video_id": str(meta.get("video_id", Path(path).stem)),
                    "subject_id": subject_id,
                    "label": self.subject_to_label[subject_id],
                    "is_fake": bool(meta.get("is_fake", False)),
                }
            )
            for start, end in valid_windows:
                self.window_index.append((vid_idx, start, end))

    def __len__(self) -> int:
        return len(self.window_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        vid_idx, start, end = self.window_index[idx]
        entry = self.video_entries[vid_idx]
        data = load_video_cache(entry["cache_path"])
        feats = build_frame_features(data, input_mode=self.input_mode)[start:end]
        valid = data["valid_mask"][start:end]

        if feats.shape[0] < self.window_length:
            pad_len = self.window_length - feats.shape[0]
            feats = np.pad(feats, ((0, pad_len), (0, 0)), mode="edge")
            valid = np.pad(valid, (0, pad_len), mode="constant", constant_values=False)

        return {
            "features": torch.from_numpy(feats.astype(np.float32)),
            "valid_mask": torch.from_numpy(valid.astype(np.bool_)),
            "subject_label": torch.tensor(entry["label"], dtype=torch.long),
            "subject_id": entry["subject_id"],
            "video_id": entry["video_id"],
            "is_fake": entry["is_fake"],
        }


class IdentityBalancedBatchSampler(Sampler[list[int]]):
    """MOTIF-style identity-balanced sampler: ``N_id × N_vid × N_win`` per batch.

    Samples windows across distinct videos of each identity so most positive
    contrastive pairs are cross-video, avoiding recording-specific shortcuts.
    """

    def __init__(
        self,
        dataset: CachedWindowDataset,
        num_identities: int = 8,
        videos_per_identity: int = 4,
        windows_per_video: int = 2,
        batches_per_epoch: int | None = None,
        seed: int = 42,
    ) -> None:
        self.num_identities = num_identities
        self.videos_per_identity = videos_per_identity
        self.windows_per_video = windows_per_video
        self.seed = seed
        self._epoch = 0

        # Group window dataset indices as subject_label -> video_idx -> [window_dataset_idx]
        self.subject_videos: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for ds_idx, (vid_idx, _, _) in enumerate(dataset.window_index):
            subj_label = dataset.video_entries[vid_idx]["label"]
            self.subject_videos[subj_label][vid_idx].append(ds_idx)

        self.eligible_subjects = sorted(self.subject_videos.keys())
        if len(self.eligible_subjects) < 2:
            raise ValueError(
                f"IdentityBalancedBatchSampler needs >= 2 subjects, got {len(self.eligible_subjects)}."
            )

        batch_size = min(num_identities, len(self.eligible_subjects)) * videos_per_identity * windows_per_video
        self.batches_per_epoch = batches_per_epoch or max(1, len(dataset) // max(1, batch_size))

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        n_id = min(self.num_identities, len(self.eligible_subjects))

        for _ in range(self.batches_per_epoch):
            chosen_subjects = rng.sample(self.eligible_subjects, k=n_id)
            batch: list[int] = []
            for subj in chosen_subjects:
                vid_map = self.subject_videos[subj]
                vid_ids = list(vid_map.keys())
                if len(vid_ids) >= self.videos_per_identity:
                    chosen_vids = rng.sample(vid_ids, k=self.videos_per_identity)
                else:
                    chosen_vids = rng.choices(vid_ids, k=self.videos_per_identity)

                for vid in chosen_vids:
                    win_indices = vid_map[vid]
                    if len(win_indices) >= self.windows_per_video:
                        batch.extend(rng.sample(win_indices, k=self.windows_per_video))
                    else:
                        batch.extend(rng.choices(win_indices, k=self.windows_per_video))

            yield batch
