"""POI reference matching, covariance whitening, LOO calibration, metrics, and plotting."""

from .matching import (
    compute_loo_calibration,
    fit_whitening_matrix,
    fuse_calibrated_branches,
    max_cosine_score,
    whiten_and_normalize,
)
from .metrics import (
    compute_auc_and_ba_max,
    evaluate_poi_and_dataset,
    evaluate_stratified,
)

__all__ = [
    "fit_whitening_matrix",
    "whiten_and_normalize",
    "max_cosine_score",
    "compute_loo_calibration",
    "fuse_calibrated_branches",
    "compute_auc_and_ba_max",
    "evaluate_poi_and_dataset",
    "evaluate_stratified",
]
