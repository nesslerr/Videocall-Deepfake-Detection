"""Per-POI reference matching, covariance whitening, and leave-one-out calibration (MOTIF Sec. II-D)."""

from __future__ import annotations

import numpy as np


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def fit_whitening_matrix(
    ref_embeddings: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """Estimate regularized inverse-square-root covariance ``Sigma^{-1/2}`` for a POI's reference set.

    Args:
        ref_embeddings: ``(N_r, C)`` array of reference embeddings for a single POI.
        eps: Diagonal ridge regularization for numerical stability when ``N_r < C``.
    """
    arr = np.asarray(ref_embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        dim = arr.shape[-1] if arr.ndim >= 1 else 1
        return np.eye(dim, dtype=np.float64)

    dim = arr.shape[1]
    cov = np.cov(arr, rowvar=False, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov = cov + eps * np.eye(dim, dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, eps)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return inv_sqrt.astype(np.float64)


def whiten_and_normalize(
    embeddings: np.ndarray,
    inv_sqrt_cov: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply MOTIF Eq. (5): ``omega(z) = (Sigma^{-1/2} z) / ||Sigma^{-1/2} z||_2``."""
    arr = np.asarray(embeddings, dtype=np.float64)
    projected = arr @ inv_sqrt_cov.T
    return _l2_normalize(projected, eps=eps).astype(np.float32)


def max_cosine_score(
    ref_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    use_whitening: bool = True,
    eps: float = 1e-4,
    inv_sqrt_cov: np.ndarray | None = None,
) -> float:
    """Compute max pairwise cosine similarity (CUPID Eq. 13 / MOTIF Eq. 6).

    Higher score = query is closer to the POI's authentic reference distribution.
    """
    if len(ref_embeddings) == 0 or len(query_embeddings) == 0:
        return float("nan")

    if use_whitening:
        w_mat = inv_sqrt_cov if inv_sqrt_cov is not None else fit_whitening_matrix(ref_embeddings, eps=eps)
        r_vec = whiten_and_normalize(ref_embeddings, w_mat)
        q_vec = whiten_and_normalize(query_embeddings, w_mat)
    else:
        r_vec = _l2_normalize(np.asarray(ref_embeddings, dtype=np.float32))
        q_vec = _l2_normalize(np.asarray(query_embeddings, dtype=np.float32))

    sim_matrix = r_vec @ q_vec.T  # (N_r, N_q)
    return float(np.max(sim_matrix))


def compute_loo_calibration(
    ref_videos_embeddings: list[np.ndarray],
    use_whitening: bool = True,
    eps: float = 1e-4,
) -> tuple[float, float]:
    """Leave-one-out reference calibration (MOTIF Eq. 7).

    Scores each reference video ``V_i`` against ``D_ref \\ {V_i}`` to estimate
    genuine intra-POI score mean ``mu_b`` and standard deviation ``sigma_b``.
    """
    valid_vids = [v for v in ref_videos_embeddings if len(v) > 0]
    if len(valid_vids) < 2:
        return 0.0, 1.0

    loo_scores: list[float] = []
    for i, query_v in enumerate(valid_vids):
        others = np.concatenate([v for j, v in enumerate(valid_vids) if j != i], axis=0)
        score = max_cosine_score(others, query_v, use_whitening=use_whitening, eps=eps)
        if np.isfinite(score):
            loo_scores.append(score)

    if len(loo_scores) < 2:
        return 0.0, 1.0

    mu = float(np.mean(loo_scores))
    sigma = float(np.std(loo_scores, ddof=0))
    return mu, max(sigma, 1e-6)


def fuse_calibrated_branches(
    branch_raw_scores: dict[str, float],
    branch_stats: dict[str, tuple[float, float]],
) -> float:
    """Calibrate per-branch scores into z-score units and fuse via arithmetic mean."""
    z_vals: list[float] = []
    for name, raw_score in branch_raw_scores.items():
        if not np.isfinite(raw_score):
            continue
        mu, sigma = branch_stats.get(name, (0.0, 1.0))
        z_vals.append((raw_score - mu) / max(sigma, 1e-6))
    return float(np.mean(z_vals)) if z_vals else float("nan")
