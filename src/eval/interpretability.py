"""Spatio-temporal interpretability extending CUPID's UV residual maps across consecutive video frames.

Combines:
1. Per-frame centroid-anchored latent residual decoding in canonical UV space
   (CUPID Section III-D, extended to every consecutive frame t = 1..T at 25 FPS).
2. Continuous full-face and mouth-region UV anomaly curves E_face(t), E_mouth(t).
3. Per-window Temporal Transformer z-scores (z_cls, z_mouth, z_fusion) across time.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.models.cupid_encoder import IMAGENET_MEAN, IMAGENET_STD


def _unpatchify(patches: torch.Tensor, patch_size: int = 16, grid_size: int = 14) -> torch.Tensor:
    """Convert ``(B, N_patches, 3 * P * P)`` to ``(B, 3, H, W)``."""
    bsz, n_p, dim = patches.shape
    c = dim // (patch_size * patch_size)
    x = patches.reshape(bsz, grid_size, grid_size, patch_size, patch_size, c)
    x = torch.einsum("nhwpqc->nchpwq", x)
    return x.reshape(bsz, c, grid_size * patch_size, grid_size * patch_size)


@torch.no_grad()
def decode_cupid_tokens(
    external_model: nn.Module,
    tokens: torch.Tensor,
    patch_size: int = 16,
    grid_size: int = 14,
) -> torch.Tensor:
    """Decode full unmasked CUPID last-layer tokens ``(B, 197, 192)`` into UV RGB ``(B, 3, 224, 224)``.

    Automatically adapts to ``polimi-ispl/CUPID``'s decoder method signature
    (``decoder.forward_no_masking``, ``decoder(tokens)``, or ``decoder(tokens, backward_indexes)``).
    """
    decoder = getattr(external_model, "decoder", None)
    if decoder is None:
        raise AttributeError("Loaded CUPID external_model does not expose a `.decoder` attribute.")

    out: Any = None
    if hasattr(decoder, "forward_no_masking") and callable(decoder.forward_no_masking):
        # Official polimi-ispl/CUPID MAE decoder uses sequence-first (197, B, C)
        pos_emb = getattr(decoder, "pos_embedding", None)
        if pos_emb is not None and pos_emb.ndim == 3 and pos_emb.shape[0] == tokens.shape[1]:
            out = decoder.forward_no_masking(tokens.transpose(0, 1))
        else:
            try:
                out = decoder.forward_no_masking(tokens)
            except RuntimeError:
                out = decoder.forward_no_masking(tokens.transpose(0, 1))
    else:
        sig = inspect.signature(decoder.forward)
        params = [p for p in sig.parameters.values() if p.name != "self"]
        if len(params) == 1 or (len(params) >= 2 and params[1].default is not inspect.Parameter.empty):
            # Official CUPID MAE decoder often expects (T, B, C) or (B, T, C); handle both cleanly
            try:
                out = decoder(tokens)
            except Exception:
                out = decoder(tokens.transpose(0, 1))
        else:
            # Decoder requires backward_indexes (identity permutation for unmasked decoding)
            bsz, seq_len, _ = tokens.shape
            n_patches = seq_len - 1
            # Try (B, N) first, then (N, B) (timm/Icarus MAE convention)
            try:
                idx = torch.arange(n_patches, device=tokens.device).unsqueeze(0).expand(bsz, -1)
                out = decoder(tokens, idx)
            except Exception:
                idx = torch.arange(n_patches, device=tokens.device).unsqueeze(1).expand(-1, bsz)
                out = decoder(tokens.transpose(0, 1), idx)

    if isinstance(out, tuple):
        out = out[0]

    # Normalize output layout to (B, 3, H, W)
    if out.ndim == 3:
        # Either (B, 196, 768) or (B, 197, 768) or (196, B, 768)
        if out.shape[0] != tokens.shape[0] and out.shape[1] == tokens.shape[0]:
            out = out.transpose(0, 1)
        if out.shape[1] == grid_size * grid_size + 1:
            out = out[:, 1:, :]
        img = _unpatchify(out, patch_size=patch_size, grid_size=grid_size)
    elif out.ndim == 4:
        if out.shape[1] == 3:
            img = out
        elif out.shape[-1] == 3:
            img = out.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Unexpected 4D decoder output shape: {tuple(out.shape)}")
    else:
        raise ValueError(f"Unexpected decoder output shape: {tuple(out.shape)}")

    # Un-normalize from ImageNet stats back to [0, 1] RGB
    mean = torch.tensor(IMAGENET_MEAN, device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
    if float(img.min()) < -0.2 or float(img.max()) > 1.2:
        img = img * std + mean
    return img.clamp(0.0, 1.0)


@torch.no_grad()
def encode_full_tokens_sequence(
    cupid_encoder: Any,
    uv_maps_uint8: np.ndarray,
    batch_size: int = 64,
    device: str = "cuda",
) -> torch.Tensor:
    """Extract full last-layer CUPID token sequences ``(T, 197, 192)`` on CPU tensor."""
    ext = cupid_encoder.external_model
    if ext is None:
        raise RuntimeError("Spatio-temporal interpretability requires the official CUPID model (`external_model`).")

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    chunks: list[torch.Tensor] = []
    n = len(uv_maps_uint8)
    for start in range(0, n, batch_size):
        batch_np = uv_maps_uint8[start : start + batch_size]
        x = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = (x.clamp(0.0, 1.0) - mean) / std
        enc_out = ext.encoder.forward_no_masking(x)
        if isinstance(enc_out, tuple):
            enc_out = enc_out[0]
        # Ensure (B, 197, 192)
        if enc_out.ndim == 3 and enc_out.shape[0] != x.shape[0] and enc_out.shape[1] == x.shape[0]:
            enc_out = enc_out.transpose(0, 1)
        chunks.append(enc_out.detach().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def compute_reference_baseline(
    external_model: nn.Module,
    ref_tokens: torch.Tensor,
    max_pairs: int = 64,
    batch_size: int = 32,
    device: str = "cuda",
) -> tuple[torch.Tensor, np.ndarray]:
    """Compute canonical reference centroid R_bar ``(197, 192)`` and reference decoded baseline U_R ``(3, 224, 224)``.

    Implements CUPID Section III-D:
      R_bar = mean_i(Z_i^R)
      U^(R) = mean_{i != j} D(R_bar + Z_j^R - Z_i^R)
    """
    r_bar = ref_tokens.mean(dim=0)  # (197, 192)
    n_ref = ref_tokens.shape[0]
    rng = np.random.default_rng(42)

    pairs: list[tuple[int, int]] = []
    if n_ref >= 2:
        all_pairs = [(i, j) for i in range(n_ref) for j in range(n_ref) if i != j]
        if len(all_pairs) > max_pairs:
            chosen = rng.choice(len(all_pairs), size=max_pairs, replace=False)
            pairs = [all_pairs[int(k)] for k in chosen]
        else:
            pairs = all_pairs
    else:
        pairs = [(0, 0)]

    deltas = torch.stack([r_bar + (ref_tokens[j] - ref_tokens[i]) for i, j in pairs], dim=0)
    u_sum = torch.zeros((3, 224, 224), dtype=torch.float32, device=device)
    for start in range(0, len(deltas), batch_size):
        chunk = deltas[start : start + batch_size].to(device)
        dec = decode_cupid_tokens(external_model, chunk)
        u_sum += dec.sum(dim=0)
    u_ref = (u_sum / len(deltas)).cpu().numpy()  # (3, 224, 224)
    return r_bar, u_ref


@torch.no_grad()
def compute_per_frame_uv_residuals(
    external_model: nn.Module,
    test_tokens: torch.Tensor,
    ref_tokens: torch.Tensor,
    r_bar: torch.Tensor,
    u_ref: np.ndarray,
    num_ref_anchors: int = 8,
    batch_size: int = 64,
    device: str = "cuda",
) -> np.ndarray:
    """Compute per-frame canonical UV residual heatmaps ``M_t`` of shape ``(T, 224, 224)``.

    For each consecutive frame ``t``, averages centroid-anchored decodings across
    ``num_ref_anchors`` evenly spaced reference frames:
      U_t^(T) = mean_i D(R_bar + Z_t^T - Z_i^R)
      M_t = mean_rgb(|U_t^(T) - U^(R)|)
    """
    n_ref = ref_tokens.shape[0]
    anchor_idx = np.linspace(0, n_ref - 1, num=min(num_ref_anchors, n_ref), dtype=int)
    anchors = ref_tokens[anchor_idx]  # (K, 197, 192)
    k_anchors = anchors.shape[0]

    u_ref_t = torch.from_numpy(u_ref).to(device)  # (3, 224, 224)
    r_bar_d = r_bar.to(device)
    anchors_d = anchors.to(device)

    n_frames = test_tokens.shape[0]
    residuals = np.zeros((n_frames, 224, 224), dtype=np.float32)

    # Decode in batches of (frame, anchor) pairs
    frames_per_step = max(1, batch_size // k_anchors)
    for start in range(0, n_frames, frames_per_step):
        end = min(n_frames, start + frames_per_step)
        zt = test_tokens[start:end].to(device)  # (F, 197, 192)
        f_len = zt.shape[0]
        # Broadcast: (F, K, 197, 192) -> (F*K, 197, 192)
        shifted = r_bar_d.view(1, 1, -1, zt.shape[-1]) + (zt.unsqueeze(1) - anchors_d.unsqueeze(0))
        flat = shifted.reshape(f_len * k_anchors, zt.shape[1], zt.shape[2])
        dec = decode_cupid_tokens(external_model, flat)  # (F*K, 3, 224, 224)
        u_t = dec.reshape(f_len, k_anchors, 3, 224, 224).mean(dim=1)  # (F, 3, 224, 224)
        res_rgb = torch.abs(u_t - u_ref_t.unsqueeze(0)).mean(dim=1)  # (F, 224, 224)
        residuals[start:end] = res_rgb.cpu().numpy()

    return residuals


def compute_regional_temporal_curves(
    residuals: np.ndarray,
    mouth_rows: tuple[int, int] = (8, 11),
    mouth_cols: tuple[int, int] = (4, 9),
    patch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Summarize per-frame UV residual maps ``(T, 224, 224)`` into full-face and mouth curves."""
    y0, y1 = mouth_rows[0] * patch_size, (mouth_rows[1] + 1) * patch_size
    x0, x1 = mouth_cols[0] * patch_size, (mouth_cols[1] + 1) * patch_size
    return {
        "full_face": residuals.mean(axis=(1, 2)),
        "mouth_region": residuals[:, y0:y1, x0:x1].mean(axis=(1, 2)),
    }
