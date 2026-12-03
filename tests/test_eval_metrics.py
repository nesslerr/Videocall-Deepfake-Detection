"""Unit tests for per-POI whitening, LOO calibration, fusion, and AUC/BA_max metrics."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.eval.matching import (
    compute_loo_calibration,
    fit_whitening_matrix,
    fuse_calibrated_branches,
    max_cosine_score,
)
from src.eval.metrics import (
    compute_auc_and_ba_max,
    evaluate_poi_and_dataset,
    evaluate_stratified,
)


class TestEvalAndMatching(unittest.TestCase):
    def test_whitening_and_max_cosine_separates_real_from_fake(self) -> None:
        rng = np.random.default_rng(42)
        base = rng.normal(size=(1, 32))
        ref_vids = [base + 0.05 * rng.normal(size=(8, 32)) for _ in range(5)]
        ref_all = np.concatenate(ref_vids, axis=0)

        real_q = base + 0.05 * rng.normal(size=(6, 32))
        fake_q = -base + 0.2 * rng.normal(size=(6, 32))

        w_mat = fit_whitening_matrix(ref_all, eps=1e-3)
        self.assertEqual(w_mat.shape, (32, 32))

        s_real = max_cosine_score(ref_all, real_q, use_whitening=True, inv_sqrt_cov=w_mat)
        s_fake = max_cosine_score(ref_all, fake_q, use_whitening=True, inv_sqrt_cov=w_mat)
        self.assertGreater(s_real, s_fake)

        mu, sigma = compute_loo_calibration(ref_vids, use_whitening=True, eps=1e-3)
        self.assertTrue(np.isfinite(mu))
        self.assertGreater(sigma, 0.0)

        fused = fuse_calibrated_branches(
            {"global": s_real, "mouth": s_real},
            {"global": (mu, sigma), "mouth": (mu, sigma)},
        )
        self.assertTrue(np.isfinite(fused))

    def test_auc_ba_max_and_stratified_metrics(self) -> None:
        # Perfectly separable scores (higher = real)
        is_fake = np.array([False, False, False, True, True, True])
        scores = np.array([0.9, 0.85, 0.8, 0.2, 0.15, 0.1])
        res = compute_auc_and_ba_max(is_fake, scores)
        self.assertAlmostEqual(res["auc"], 100.0, places=4)
        self.assertAlmostEqual(res["ba_max"], 100.0, places=4)

        df = pd.DataFrame(
            [
                {"subject_id": "p1", "is_fake": False, "score": 0.90, "compression": "raw", "resolution": "1080x1920", "background_type": "th", "manipulation_type": "real"},
                {"subject_id": "p1", "is_fake": True, "score": 0.20, "compression": "raw", "resolution": "1080x1920", "background_type": "th", "manipulation_type": "face_swap"},
                {"subject_id": "p2", "is_fake": False, "score": 0.70, "compression": "c40", "resolution": "270x480", "background_type": "th-bb", "manipulation_type": "real"},
                {"subject_id": "p2", "is_fake": True, "score": 0.30, "compression": "c40", "resolution": "270x480", "background_type": "th-bb", "manipulation_type": "lip_sync"},
            ]
        )
        overall = evaluate_poi_and_dataset(df)
        self.assertAlmostEqual(overall["AUC_poi"], 100.0, places=4)
        self.assertAlmostEqual(overall["BA_poi"], 100.0, places=4)
        self.assertEqual(overall["num_pois"], 2)

        strat = evaluate_stratified(df)
        self.assertTrue((strat["axis"] == "compression").any())
        self.assertTrue((strat["axis"] == "manipulation_type").any())


if __name__ == "__main__":
    unittest.main()
