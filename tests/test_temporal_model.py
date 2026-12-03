"""Unit tests for frozen CUPID encoder, Temporal Transformer, span masking, and NT-Xent loss."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.models.baselines import CupidSingleFrameBaseline, TemporalPoolingBaseline
from src.models.cupid_encoder import FrozenCupidEncoder, get_mouth_patch_indices
from src.models.losses import MultiLayerNTXentLoss
from src.models.temporal_transformer import TemporalTransformer, apply_contiguous_span_mask


class TestModelsAndLosses(unittest.TestCase):
    def test_frozen_cupid_encoder_shapes_and_frozen_state(self) -> None:
        mouth_idx = get_mouth_patch_indices(grid_size=14, row_range=(8, 11), col_range=(4, 9))
        self.assertEqual(len(mouth_idx), 24)  # 4 rows x 6 cols

        enc = FrozenCupidEncoder(num_layers=2)  # lightweight depth for fast CPU test
        self.assertFalse(enc.training)
        enc.train(True)
        self.assertFalse(enc.training)  # permanently frozen in eval()
        for p in enc.parameters():
            self.assertFalse(p.requires_grad)

        uv = torch.rand(2, 3, 224, 224)
        out = enc.extract_embeddings(uv, return_all_patches=True)
        self.assertEqual(out["cls"].shape, (2, 192))
        self.assertEqual(out["mouth_patches"].shape, (2, 24, 192))
        self.assertEqual(out["patches"].shape, (2, 196, 192))
        norms = torch.norm(out["cls"], dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_contiguous_span_mask_bounds(self) -> None:
        mask = apply_contiguous_span_mask(batch_size=4, seq_len=75, mask_ratio=0.5, span_length=15)
        self.assertEqual(mask.shape, (4, 75))
        # Every sample must retain at least one visible frame
        self.assertTrue(bool((~mask).any(dim=1).all()))
        # Approximately 50% masked
        mean_ratio = float(mask.float().mean().item())
        self.assertGreater(mean_ratio, 0.35)
        self.assertLess(mean_ratio, 0.65)

    def test_temporal_transformer_forward_and_backward(self) -> None:
        torch.manual_seed(0)
        model = TemporalTransformer(
            input_dim=192,
            max_seq_len=75,
            hidden_dim=192,
            num_layers=4,
            num_heads=3,
            contrastive_layers=(2, 4),
            temporal_mask_ratio=0.5,
            temporal_mask_span=15,
        )
        criterion = MultiLayerNTXentLoss(temperature=0.1, miner_epsilon=0.1)

        # 4 identities x 2 windows = batch size 8
        x = torch.randn(8, 75, 192)
        valid_mask = torch.ones(8, 75, dtype=torch.bool)
        valid_mask[0, -5:] = False  # simulate 5 failed frames
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)

        out = model(x, valid_mask=valid_mask, apply_masking=True)
        self.assertEqual(out["embedding"].shape, (8, 192))
        self.assertEqual(set(out["layer_embeddings"].keys()), {2, 4})

        loss, per_layer = criterion(out["layer_embeddings"], labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(per_layer.keys()), {2, 4})

        loss.backward()
        grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_baselines(self) -> None:
        cls_tokens = np.random.randn(100, 192).astype(np.float32)
        valid = np.ones(100, dtype=np.bool_)
        cupid_b = CupidSingleFrameBaseline(frame_budget=10)
        desc_c = cupid_b.extract_video_descriptors(cls_tokens, valid)
        self.assertEqual(desc_c.shape, (10, 192))

        pool_b = TemporalPoolingBaseline(window_length=50, stride=25, mode="mean_std")
        desc_p = pool_b.extract_video_descriptors(cls_tokens, valid)
        self.assertEqual(desc_p.shape[1], 384)


if __name__ == "__main__":
    unittest.main()
