"""MOTIF-inspired Temporal Transformer operating over cached CUPID UV embedding sequences."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_contiguous_span_mask(
    batch_size: int,
    seq_len: int,
    mask_ratio: float = 0.5,
    span_length: int = 15,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create a boolean temporal drop mask ``(B, L)`` where ``True`` means masked/dropped.

    Follows MOTIF (arXiv:2610.09830v1): masks contiguous spans of ``span_length`` frames
    covering ``mask_ratio`` of the window during training so positive pairs cannot be
    trivially matched. Guarantees at least one unmasked frame per sample.
    """
    if mask_ratio <= 0.0 or seq_len <= 1:
        return torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    target_masked = min(seq_len - 1, max(1, int(round(seq_len * mask_ratio))))
    effective_span = max(1, min(span_length, target_masked))
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    for b in range(batch_size):
        masked_count = 0
        attempts = 0
        while masked_count < target_masked and attempts < seq_len * 2:
            remaining = target_masked - masked_count
            cur_span = min(effective_span, remaining)
            max_start = max(0, seq_len - cur_span)
            start = int(torch.randint(0, max_start + 1, (1,)).item())
            mask[b, start : start + cur_span] = True
            masked_count = int(mask[b].sum().item())
            attempts += 1

        # Guarantee at least one visible frame
        if mask[b].all():
            keep_idx = int(torch.randint(0, seq_len, (1,)).item())
            mask[b, keep_idx] = False

    return mask


class _TemporalBlock(nn.Module):
    """Pre-norm Transformer encoder block operating strictly along the temporal axis."""

    def __init__(
        self,
        hidden_dim: int = 192,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.drop(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class TemporalTransformer(nn.Module):
    """MOTIF-inspired Temporal Transformer mapping ``(B, L, D_in)`` -> unit-norm ``(B, C)``.

    Default specs match MOTIF:
    - ``12`` Transformer blocks, ``hidden_dim = 192``, ``3`` attention heads
    - Linear per-frame tokenizer + learnable ``[CLS]`` token + learnable positional embeddings
    - Returns multi-layer ``[CLS]`` embeddings at ``contrastive_layers`` (default ``{3, 6, 9, 12}``)
    - Applies contiguous temporal span masking **at training time only**.
    """

    def __init__(
        self,
        input_dim: int = 192,
        max_seq_len: int = 75,
        hidden_dim: int = 192,
        num_layers: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        contrastive_layers: tuple[int, ...] | list[int] = (3, 6, 9, 12),
        temporal_mask_ratio: float = 0.5,
        temporal_mask_span: int = 15,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.max_seq_len = max_seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.contrastive_layers = tuple(sorted(set(int(k) for k in contrastive_layers)))
        self.temporal_mask_ratio = temporal_mask_ratio
        self.temporal_mask_span = temporal_mask_span

        self.tokenizer = nn.Linear(input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len + 1, hidden_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                _TemporalBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _interpolate_pos_embed(self, seq_len: int) -> torch.Tensor:
        if seq_len == self.max_seq_len:
            return self.pos_embed
        cls_pos = self.pos_embed[:, :1, :]
        frame_pos = self.pos_embed[:, 1:, :].transpose(1, 2)  # (1, C, L_max)
        frame_pos = F.interpolate(frame_pos, size=seq_len, mode="linear", align_corners=False)
        return torch.cat([cls_pos, frame_pos.transpose(1, 2)], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        apply_masking: bool | None = None,
    ) -> dict[str, torch.Tensor | dict[int, torch.Tensor]]:
        """Forward pass.

        Args:
            x: ``(B, L, D_in)`` frame-level feature sequence.
            valid_mask: optional ``(B, L)`` bool tensor where ``True`` = valid frame.
            apply_masking: if ``None``, applies contiguous span masking iff ``self.training``.
        """
        bsz, seq_len, _ = x.shape
        device = x.device

        tokens = self.tokenizer(x)  # (B, L, C)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls_tok, tokens], dim=1)  # (B, L+1, C)
        seq = self.pos_drop(seq + self._interpolate_pos_embed(seq_len))

        # Key padding mask: True = ignore position in MultiheadAttention
        frame_ignore = (
            ~valid_mask.to(dtype=torch.bool, device=device)
            if valid_mask is not None
            else torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        )

        use_span_mask = self.training if apply_masking is None else apply_masking
        if use_span_mask and self.temporal_mask_ratio > 0.0:
            span_mask = apply_contiguous_span_mask(
                batch_size=bsz,
                seq_len=seq_len,
                mask_ratio=self.temporal_mask_ratio,
                span_length=self.temporal_mask_span,
                device=device,
            )
            frame_ignore = frame_ignore | span_mask

        # CLS token is never masked/ignored
        cls_ignore = torch.zeros((bsz, 1), dtype=torch.bool, device=device)
        key_padding_mask = torch.cat([cls_ignore, frame_ignore], dim=1)  # (B, L+1)

        layer_embeddings: dict[int, torch.Tensor] = {}
        for layer_idx, blk in enumerate(self.blocks, start=1):
            seq = blk(seq, key_padding_mask=key_padding_mask)
            if layer_idx in self.contrastive_layers:
                cls_k = self.final_norm(seq[:, 0, :]) if layer_idx == self.num_layers else seq[:, 0, :]
                layer_embeddings[layer_idx] = F.normalize(cls_k, p=2, dim=-1)

        final_cls = F.normalize(self.final_norm(seq[:, 0, :]), p=2, dim=-1)
        return {
            "embedding": final_cls,
            "layer_embeddings": layer_embeddings,
        }
