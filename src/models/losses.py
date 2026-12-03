"""Multi-layer NT-Xent identity-contrastive loss with Multi-Similarity hard pair mining."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mine_multi_similarity_pairs(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-Similarity Miner (Wang et al., CVPR 2019; used in both CUPID and MOTIF).

    Retains:
    - Hard positives: same-ID pairs with ``s_pos < max_neg_sim + epsilon``
    - Hard negatives: diff-ID pairs with ``s_neg > min_pos_sim - epsilon``

    Returns boolean masks ``(pos_mask, neg_mask)`` of shape ``(B, B)``.
    """
    sim = embeddings @ embeddings.T  # unit-norm cosine similarity (B, B)
    bsz = embeddings.shape[0]
    eye = torch.eye(bsz, dtype=torch.bool, device=embeddings.device)

    same_id = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    diff_id = (labels.unsqueeze(0) != labels.unsqueeze(1)) & (~eye)

    # Per-anchor hardest negative similarity & hardest positive similarity
    neg_sim_for_max = sim.masked_fill(~diff_id, -2.0)
    max_neg_sim, _ = neg_sim_for_max.max(dim=1, keepdim=True)

    pos_sim_for_min = sim.masked_fill(~same_id, 2.0)
    min_pos_sim, _ = pos_sim_for_min.min(dim=1, keepdim=True)

    hard_pos = same_id & (sim < (max_neg_sim + epsilon))
    hard_neg = diff_id & (sim > (min_pos_sim - epsilon))

    # Fallback: if an anchor has positives/negatives in the batch but none passed the
    # threshold, retain all its positives/negatives to avoid degenerate zero-pair rows.
    no_hard_pos = (~hard_pos.any(dim=1, keepdim=True)) & same_id.any(dim=1, keepdim=True)
    no_hard_neg = (~hard_neg.any(dim=1, keepdim=True)) & diff_id.any(dim=1, keepdim=True)
    hard_pos = torch.where(no_hard_pos, same_id, hard_pos)
    hard_neg = torch.where(no_hard_neg, diff_id, hard_neg)

    return hard_pos, hard_neg


class MultiLayerNTXentLoss(nn.Module):
    """Multi-layer NT-Xent contrastive objective (MOTIF Eq. 3 / CUPID Eq. 9–10)."""

    def __init__(
        self,
        temperature: float = 0.1,
        miner_epsilon: float | None = 0.1,
        layer_weights: dict[int, float] | None = None,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.miner_epsilon = miner_epsilon
        self.layer_weights = layer_weights

    def single_layer_loss(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, p=2, dim=-1)
        bsz = z.shape[0]
        eye = torch.eye(bsz, dtype=torch.bool, device=z.device)

        if self.miner_epsilon is not None:
            pos_mask, neg_mask = mine_multi_similarity_pairs(z, labels, epsilon=self.miner_epsilon)
        else:
            pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
            neg_mask = (labels.unsqueeze(0) != labels.unsqueeze(1)) & (~eye)

        logits = (z @ z.T) / self.temperature
        # Stabilize log-sum-exp per row
        active_mask = pos_mask | neg_mask
        logits_masked = logits.masked_fill(~active_mask, float("-inf"))
        row_max = logits_masked.max(dim=1, keepdim=True).values
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        exp_logits = torch.exp(logits - row_max) * active_mask.float()
        log_denom = torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12)) + row_max

        log_prob = logits - log_denom
        pos_counts = pos_mask.sum(dim=1)
        valid_anchors = pos_counts > 0
        if not valid_anchors.any():
            return z.sum() * 0.0

        anchor_loss = -(log_prob * pos_mask.float()).sum(dim=1)[valid_anchors] / pos_counts[valid_anchors].float()
        return anchor_loss.mean()

    def forward(
        self,
        layer_embeddings: dict[int, torch.Tensor],
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[int, float]]:
        total_loss = torch.tensor(0.0, device=labels.device)
        total_weight = 0.0
        per_layer: dict[int, float] = {}

        for layer_idx, emb in layer_embeddings.items():
            w = 1.0 if self.layer_weights is None else float(self.layer_weights.get(layer_idx, 1.0))
            loss_k = self.single_layer_loss(emb, labels)
            total_loss = total_loss + w * loss_k
            total_weight += w
            per_layer[layer_idx] = float(loss_k.detach().item())

        if total_weight > 0:
            total_loss = total_loss / total_weight
        return total_loss, per_layer
