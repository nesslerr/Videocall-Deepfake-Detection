"""Unit tests for dataset indexing, identity-disjoint splitting, FPS resampling, and caching."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.cache_dataset import (
    CachedWindowDataset,
    IdentityBalancedBatchSampler,
    build_frame_features,
    load_video_cache,
    save_video_cache,
)
from src.data.datasets import index_vcf_dataset, split_by_identity
from src.data.sampling import (
    compute_target_frame_indices,
    generate_windows,
    sample_uniform_indices,
)
from src.frontend.uv_extractor import MockUVExtractor


class TestSamplingAndDatasets(unittest.TestCase):
    def test_fps_resampling_60_and_30_to_25(self) -> None:
        # 3 seconds at 60 FPS = 180 frames -> 75 frames at 25 FPS
        idx60 = compute_target_frame_indices(num_frames=180, src_fps=60.0, target_fps=25.0)
        self.assertEqual(len(idx60), 75)
        self.assertTrue(np.all(np.diff(idx60) >= 0))
        self.assertLess(int(idx60[-1]), 180)

        # 3 seconds at 30 FPS = 90 frames -> 75 frames at 25 FPS
        idx30 = compute_target_frame_indices(num_frames=90, src_fps=30.0, target_fps=25.0)
        self.assertEqual(len(idx30), 75)

    def test_window_generation_and_uniform_sampling(self) -> None:
        windows = generate_windows(total_steps=150, window_length=75, stride=37)
        self.assertEqual(windows[0], (0, 75))
        self.assertEqual(windows[-1], (75, 150))
        self.assertGreaterEqual(len(windows), 3)

        short_empty = generate_windows(total_steps=40, window_length=75, stride=37, pad_short=False)
        self.assertEqual(short_empty, [])
        short_padded = generate_windows(total_steps=40, window_length=75, stride=37, pad_short=True)
        self.assertEqual(short_padded, [(0, 40)])

        unif = sample_uniform_indices(100, 10)
        self.assertEqual(len(unif), 10)
        self.assertEqual(int(unif[0]), 0)
        self.assertEqual(int(unif[-1]), 99)

    def test_vcf_indexing_and_identity_disjoint_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for comp in ("raw", "c40"):
                for gen in ("targets", "simswap_224"):
                    for subj in ("id01", "id02", "id03", "id04", "id05"):
                        # Mirror real vcf.tar.gz layout with extra vcf/ and mp4/ folders
                        p = root / "vcf" / comp / gen / "360x640" / "mp4" / "th" / f"{subj}_clip1.mp4"
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(b"")

            records = index_vcf_dataset(root)
            self.assertEqual(len(records), 20)
            reals = [r for r in records if not r.is_fake]
            fakes = [r for r in records if r.is_fake]
            self.assertEqual(len(reals), 10)
            self.assertEqual(len(fakes), 10)
            self.assertEqual({r.compression for r in records}, {"raw", "c40"})
            self.assertEqual({r.resolution for r in records}, {"360x640"})
            self.assertEqual({r.background_type for r in records}, {"th"})

            splits = split_by_identity(records, train_ratio=0.6, val_ratio=0.2, seed=42)
            train_ids = {r.subject_id for r in splits["train"]}
            val_ids = {r.subject_id for r in splits["val"]}
            test_ids = {r.subject_id for r in splits["test"]}
            self.assertTrue(train_ids.isdisjoint(val_ids))
            self.assertTrue(train_ids.isdisjoint(test_ids))
            self.assertTrue(val_ids.isdisjoint(test_ids))

    def test_cache_roundtrip_and_identity_balanced_sampler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for subj_idx in range(3):
                for vid_idx in range(2):
                    p = Path(tmp) / f"s{subj_idx}_v{vid_idx}.npz"
                    save_video_cache(
                        cache_path=p,
                        cls_tokens=np.random.randn(100, 192).astype(np.float32),
                        mouth_tokens=np.random.randn(100, 24, 192).astype(np.float32),
                        valid_mask=np.ones(100, dtype=np.bool_),
                        frame_indices=np.arange(100, dtype=np.int64),
                        metadata={
                            "video_id": f"s{subj_idx}_v{vid_idx}",
                            "subject_id": f"subj_{subj_idx}",
                            "is_fake": False,
                        },
                    )
                    paths.append(p)

            loaded = load_video_cache(paths[0])
            self.assertEqual(build_frame_features(loaded, "cls").shape, (100, 192))
            self.assertEqual(build_frame_features(loaded, "mouth_mean").shape, (100, 192))
            self.assertEqual(build_frame_features(loaded, "cls_and_mouth").shape, (100, 384))

            ds = CachedWindowDataset(paths, window_length=50, stride=25, input_mode="cls")
            self.assertGreater(len(ds), 0)
            sampler = IdentityBalancedBatchSampler(ds, num_identities=2, videos_per_identity=2, windows_per_video=2)
            batch_indices = next(iter(sampler))
            self.assertEqual(len(batch_indices), 8)

    def test_mock_uv_extractor_resilience(self) -> None:
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(10)]
        ext = MockUVExtractor(uv_size=224, fail_every_n=5)
        res = ext.extract_sequence(frames)
        self.assertEqual(res.uv_maps.shape, (10, 224, 224, 3))
        self.assertAlmostEqual(res.coverage, 0.8)
        self.assertEqual(res.error_counts.get("no_face_detected"), 2)


if __name__ == "__main__":
    unittest.main()
