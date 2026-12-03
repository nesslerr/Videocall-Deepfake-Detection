"""Frozen CUPID UV-MAE encoder, MOTIF-inspired Temporal Transformer, losses, and baselines."""

from .baselines import CupidSingleFrameBaseline, TemporalPoolingBaseline
from .cupid_encoder import FrozenCupidEncoder, get_mouth_patch_indices
from .losses import MultiLayerNTXentLoss, mine_multi_similarity_pairs
from .temporal_transformer import TemporalTransformer, apply_contiguous_span_mask

__all__ = [
    "FrozenCupidEncoder",
    "get_mouth_patch_indices",
    "TemporalTransformer",
    "apply_contiguous_span_mask",
    "MultiLayerNTXentLoss",
    "mine_multi_similarity_pairs",
    "CupidSingleFrameBaseline",
    "TemporalPoolingBaseline",
]
