"""Frozen CUPID ViT-MAE encoder wrapper (unmasked full-UV inference mode)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_mouth_patch_indices(
    grid_size: int = 14,
    row_range: tuple[int, int] = (8, 11),
    col_range: tuple[int, int] = (4, 9),
) -> list[int]:
    """Return 0-based flat spatial patch indices (within ``[0, grid_size^2 - 1]``)
    covering the canonical mouth region in a 224x224 UV texture map.
    """
    r0, r1 = row_range
    c0, c1 = col_range
    if not (0 <= r0 <= r1 < grid_size and 0 <= c0 <= c1 < grid_size):
        raise ValueError(
            f"Mouth patch box rows={row_range}, cols={col_range} out of bounds for grid={grid_size}."
        )
    return [r * grid_size + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


class _ViTBlock(nn.Module):
    """Standard pre-norm ViT encoder block matching CUPID's MAE backbone (C=192, heads=3)."""

    def __init__(self, embed_dim: int = 192, num_heads: int = 3, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class FrozenCupidEncoder(nn.Module):
    """Frozen CUPID ViT-MAE encoder operating on full (unmasked) 224x224 UV texture maps.

    Architecture matches CUPID (arXiv:2606.20302v2):
    - Input: ``(B, 3, 224, 224)`` ImageNet-normalized UV texture map
    - Patch size: ``16 x 16`` -> ``196`` patch tokens + ``1`` CLS token = ``197`` tokens
    - Encoder: ``12`` Transformer blocks, ``C = 192``, ``3`` attention heads
    - Always runs in ``eval()`` + ``torch.no_grad()`` without MAE masking.
    """

    def __init__(
        self,
        uv_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        num_layers: int = 12,
        num_heads: int = 3,
        mouth_rows: tuple[int, int] = (8, 11),
        mouth_cols: tuple[int, int] = (4, 9),
        eye_rows: tuple[int, int] | None = None,
        eye_cols: tuple[int, int] | None = None,
        weights_path: str | Path | None = None,
        external_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.uv_size = uv_size
        self.patch_size = patch_size
        self.grid_size = uv_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim
        self.mouth_patch_indices = get_mouth_patch_indices(
            grid_size=self.grid_size,
            row_range=mouth_rows,
            col_range=mouth_cols,
        )
        self.eye_patch_indices: list[int] | None = (
            get_mouth_patch_indices(
                grid_size=self.grid_size,
                row_range=eye_rows,
                col_range=eye_cols,
            )
            if (eye_rows is not None and eye_cols is not None)
            else None
        )

        self.register_buffer(
            "norm_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "norm_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.external_model = external_model
        if external_model is None:
            self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
            self.blocks = nn.ModuleList(
                [_ViTBlock(embed_dim=embed_dim, num_heads=num_heads) for _ in range(num_layers)]
            )
            self.norm = nn.LayerNorm(embed_dim)

            if weights_path is not None:
                self.load_cupid_weights(weights_path)

        # Freeze all parameters and enforce eval() mode
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    @classmethod
    def from_cupid_repo(
        cls,
        cupid_repo: str | Path,
        weights_path: str | Path | None = None,
        device: str = "cuda",
        mouth_rows: tuple[int, int] = (8, 11),
        mouth_cols: tuple[int, int] = (4, 9),
        eye_rows: tuple[int, int] | None = None,
        eye_cols: tuple[int, int] | None = None,
    ) -> "FrozenCupidEncoder":
        """Load the official ``polimi-ispl/CUPID`` MAE model via ``cupid.mae.load_trained_model``."""
        repo = Path(cupid_repo)
        if repo.exists() and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        from cupid import weights as cupid_weights  # type: ignore
        from cupid.mae import load_trained_model  # type: ignore

        ckpt = str(weights_path) if (weights_path and Path(weights_path).exists()) else cupid_weights.get_cupid_checkpoint(None)
        cupid_model, _ = load_trained_model(ckpt, device=device)
        cupid_model.eval()
        return cls(
            mouth_rows=mouth_rows,
            mouth_cols=mouth_cols,
            eye_rows=eye_rows,
            eye_cols=eye_cols,
            external_model=cupid_model,
        )

    def train(self, mode: bool = True) -> "FrozenCupidEncoder":
        # Keep frozen CUPID encoder permanently in eval() mode
        return super().train(False)

    def load_cupid_weights(self, weights_path: str | Path) -> dict[str, Any]:
        """Fallback loader for standalone CPU tests."""
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        cleaned = {}
        for k, v in state.items():
            key = k
            for prefix in ("module.", "encoder."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
            if not key.startswith("decoder"):
                cleaned[key] = v
        incompatible = self.load_state_dict(cleaned, strict=False)
        return {
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys),
        }

    @torch.no_grad()
    def forward_tokens(self, uv_images: torch.Tensor) -> torch.Tensor:
        """Encode full unmasked ImageNet-normalized UV maps ``(B, 3, H, W)`` into ``(B, 197, 192)``."""
        self.eval()
        if self.external_model is not None:
            # Official polimi-ispl/CUPID MAE_Encoder.forward_no_masking returns (T=197, B, C=192)
            encoded = self.external_model.encoder.forward_no_masking(uv_images)
            return encoded.permute(1, 0, 2).contiguous()

        x = self.patch_embed(uv_images)  # (B, C, 14, 14)
        x = x.flatten(2).transpose(1, 2)  # (B, 196, C)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, 197, C)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    @torch.no_grad()
    def extract_embeddings(
        self,
        uv_images: torch.Tensor,
        return_all_patches: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Extract unit-norm ``[CLS]``, canonical mouth-region patch tokens, and optional full patches."""
        tokens = self.forward_tokens(uv_images)  # (B, 197, 192)
        cls_raw = tokens[:, 0, :]
        cls_norm = F.normalize(cls_raw, p=2, dim=-1)
        patches = tokens[:, 1:, :]  # (B, 196, 192)
        mouth_patches = patches[:, self.mouth_patch_indices, :]  # (B, K, 192)

        output: dict[str, torch.Tensor] = {
            "cls": cls_norm,
            "cls_raw": cls_raw,
            "mouth_patches": mouth_patches,
        }
        if self.eye_patch_indices is not None:
            output["eye_patches"] = patches[:, self.eye_patch_indices, :]
        if return_all_patches:
            output["patches"] = patches
        return output

    @torch.no_grad()
    def extract_video_embeddings(
        self,
        uv_maps_uint8: np.ndarray,
        valid_mask: np.ndarray,
        batch_size: int = 64,
        device: str | torch.device = "cpu",
        return_all_patches: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run batched frozen CUPID extraction over a video's UV map sequence ``(T, H, W, 3)``."""
        t_len = len(uv_maps_uint8)
        k_mouth = len(self.mouth_patch_indices)
        cls_out = np.zeros((t_len, self.embed_dim), dtype=np.float32)
        mouth_out = np.zeros((t_len, k_mouth, self.embed_dim), dtype=np.float32)
        eye_out = (
            np.zeros((t_len, len(self.eye_patch_indices), self.embed_dim), dtype=np.float32)
            if self.eye_patch_indices is not None
            else None
        )
        patches_out = (
            np.zeros((t_len, self.num_patches, self.embed_dim), dtype=np.float32)
            if return_all_patches
            else None
        )

        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) == 0:
            res: dict[str, np.ndarray] = {"cls_tokens": cls_out, "mouth_tokens": mouth_out}
            if eye_out is not None:
                res["eye_tokens"] = eye_out
            if patches_out is not None:
                res["patch_tokens"] = patches_out
            return res

        self.to(device)
        for start in range(0, len(valid_indices), batch_size):
            batch_idx = valid_indices[start : start + batch_size]
            batch_np = uv_maps_uint8[batch_idx].astype(np.float32) / 255.0
            batch_t = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(device)
            # Match polimi-ispl/CUPID pipeline.py: ImageNet normalization on [0, 1] UV maps
            batch_t = (batch_t.clamp(0.0, 1.0) - self.norm_mean) / self.norm_std
            feats = self.extract_embeddings(batch_t, return_all_patches=return_all_patches)
            cls_out[batch_idx] = feats["cls"].cpu().numpy()
            mouth_out[batch_idx] = feats["mouth_patches"].cpu().numpy()
            if eye_out is not None:
                eye_out[batch_idx] = feats["eye_patches"].cpu().numpy()
            if patches_out is not None:
                patches_out[batch_idx] = feats["patches"].cpu().numpy()

        res = {"cls_tokens": cls_out, "mouth_tokens": mouth_out}
        if eye_out is not None:
            res["eye_tokens"] = eye_out
        if patches_out is not None:
            res["patch_tokens"] = patches_out
        return res
