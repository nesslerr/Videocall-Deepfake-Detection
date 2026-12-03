"""Single-frame CUPID and lightweight temporal-pooling baselines for empirical comparison."""

from __future__ import annotations

import numpy as np

from src.data.sampling import generate_windows, sample_uniform_indices


def _l2_normalize(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


class CupidSingleFrameBaseline:
    """Original CUPID deployment scorer (arXiv:2606.20302v2 Sec. III-C).

    Uniformly samples ``frame_budget`` valid frames (default 10) per video and
    returns unit-norm `[CLS]` embeddings for pairwise max-cosine scoring.
    """

    def __init__(self, frame_budget: int = 10) -> None:
        self.frame_budget = frame_budget

    def extract_video_descriptors(
        self,
        cls_tokens: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        valid_tokens = cls_tokens[valid_mask]
        if len(valid_tokens) == 0:
            return np.zeros((0, cls_tokens.shape[-1]), dtype=np.float32)
        indices = sample_uniform_indices(len(valid_tokens), self.frame_budget)
        return _l2_normalize(valid_tokens[indices].astype(np.float32))


class TemporalPoolingBaseline:
    """Parameter-free temporal pooling baseline (mean or mean+std over windows).

    Tests whether a learned Temporal Transformer genuinely improves over simple
    window-level aggregation of frozen CUPID UV embeddings.
    """

    def __init__(
        self,
        window_length: int = 75,
        stride: int = 37,
        mode: str = "mean",
        min_valid_ratio: float = 0.5,
    ) -> None:
        if mode not in {"mean", "mean_std"}:
            raise ValueError(f"Unsupported pooling mode: {mode}")
        self.window_length = window_length
        self.stride = stride
        self.mode = mode
        self.min_valid_ratio = min_valid_ratio

    def extract_video_descriptors(
        self,
        frame_features: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        windows = generate_windows(
            total_steps=len(valid_mask),
            window_length=self.window_length,
            stride=self.stride,
            pad_short=True,
        )
        descriptors: list[np.ndarray] = []
        for start, end in windows:
            mask_w = valid_mask[start:end]
            if len(mask_w) == 0 or float(mask_w.mean()) < self.min_valid_ratio:
                continue
            feats_w = frame_features[start:end][mask_w]
            mean_v = feats_w.mean(axis=0)
            if self.mode == "mean_std":
                std_v = feats_w.std(axis=0)
                vec = np.concatenate([mean_v, std_v], axis=-1)
            else:
                vec = mean_v
            descriptors.append(vec.astype(np.float32))

        if not descriptors:
            valid_feats = frame_features[valid_mask]
            if len(valid_feats) == 0:
                out_dim = frame_features.shape[-1] * (2 if self.mode == "mean_std" else 1)
                return np.zeros((0, out_dim), dtype=np.float32)
            mean_v = valid_feats.mean(axis=0)
            vec = (
                np.concatenate([mean_v, valid_feats.std(axis=0)], axis=-1)
                if self.mode == "mean_std"
                else mean_v
            )
            descriptors.append(vec.astype(np.float32))

        return _l2_normalize(np.stack(descriptors, axis=0))
