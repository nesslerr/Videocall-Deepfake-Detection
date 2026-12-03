"""POI-level and dataset-level AUC / BA_max metrics and stratified conferencing breakdowns."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def compute_auc_and_ba_max(
    is_fake: np.ndarray,
    authenticity_scores: np.ndarray,
) -> dict[str, float]:
    """Compute ROC-AUC and maximum Balanced Accuracy ``BA_max`` over all thresholds.

    Convention:
    - ``is_fake``: boolean array (``True`` = deepfake, ``False`` = real)
    - ``authenticity_scores``: continuous similarity score where **higher = more authentic (real)**,
      matching CUPID Eq. (6) and MOTIF Eq. (6): predict ``real`` iff ``score >= tau``.
    """
    is_fake_arr = np.asarray(is_fake, dtype=np.bool_)
    scores_arr = np.asarray(authenticity_scores, dtype=np.float64)

    finite = np.isfinite(scores_arr)
    is_fake_arr = is_fake_arr[finite]
    scores_arr = scores_arr[finite]

    if len(scores_arr) == 0 or is_fake_arr.all() or (~is_fake_arr).all():
        return {"auc": float("nan"), "ba_max": float("nan"), "best_threshold": float("nan"), "n": int(len(scores_arr))}

    # Positive class = real (1) so higher authenticity_score -> higher P(real)
    y_real = (~is_fake_arr).astype(np.int32)
    auc = float(roc_auc_score(y_real, scores_arr))
    fpr, tpr, thresholds = roc_curve(y_real, scores_arr)
    tnr = 1.0 - fpr
    ba_curve = 0.5 * (tpr + tnr)
    best_idx = int(np.argmax(ba_curve))

    return {
        "auc": auc * 100.0,
        "ba_max": float(ba_curve[best_idx]) * 100.0,
        "best_threshold": float(thresholds[best_idx]),
        "n": int(len(scores_arr)),
    }


def evaluate_poi_and_dataset(
    df_scores: pd.DataFrame,
    score_col: str = "score",
    fake_col: str = "is_fake",
    subject_col: str = "subject_id",
) -> dict[str, Any]:
    """Compute dataset-level (``AUC``, ``BA``) and per-POI (``AUC_poi``, ``BA_poi``) metrics."""
    valid_df = df_scores[np.isfinite(df_scores[score_col])].copy()
    dataset_metrics = compute_auc_and_ba_max(
        is_fake=valid_df[fake_col].to_numpy(),
        authenticity_scores=valid_df[score_col].to_numpy(),
    )

    poi_aucs: list[float] = []
    poi_bas: list[float] = []
    poi_thresholds: list[float] = []
    for _, grp in valid_df.groupby(subject_col):
        res = compute_auc_and_ba_max(
            is_fake=grp[fake_col].to_numpy(),
            authenticity_scores=grp[score_col].to_numpy(),
        )
        if np.isfinite(res["auc"]):
            poi_aucs.append(res["auc"])
            poi_bas.append(res["ba_max"])
            if np.isfinite(res["best_threshold"]):
                poi_thresholds.append(res["best_threshold"])

    auc_poi = float(np.mean(poi_aucs)) if poi_aucs else float("nan")
    ba_poi = float(np.mean(poi_bas)) if poi_bas else float("nan")
    ba_gap = (ba_poi - dataset_metrics["ba_max"]) if (np.isfinite(ba_poi) and np.isfinite(dataset_metrics["ba_max"])) else float("nan")

    return {
        "AUC": dataset_metrics["auc"],
        "BA": dataset_metrics["ba_max"],
        "dataset_threshold": dataset_metrics["best_threshold"],
        "AUC_poi": auc_poi,
        "BA_poi": ba_poi,
        "BA_gap": ba_gap,
        "poi_threshold_std": float(np.std(poi_thresholds)) if poi_thresholds else float("nan"),
        "num_pois": len(poi_aucs),
        "num_videos": int(len(valid_df)),
    }


def evaluate_stratified(
    df_scores: pd.DataFrame,
    group_cols: tuple[str, ...] = ("compression", "resolution", "background_type", "manipulation_type"),
    score_col: str = "score",
    fake_col: str = "is_fake",
    subject_col: str = "subject_id",
) -> pd.DataFrame:
    """Compute stratified AUC / BA_max metrics across conferencing axes.

    For ``manipulation_type``, follows MOTIF Sec. III-B: restricts each subject's fakes
    to that manipulation category while keeping all of that subject's real videos unchanged.
    """
    rows: list[dict[str, Any]] = []
    overall = evaluate_poi_and_dataset(df_scores, score_col=score_col, fake_col=fake_col, subject_col=subject_col)
    rows.append({"axis": "overall", "slice": "all", **overall})

    for col in group_cols:
        if col not in df_scores.columns:
            continue
        if col == "manipulation_type":
            reals = df_scores[~df_scores[fake_col]]
            fake_types = sorted(df_scores.loc[df_scores[fake_col], col].dropna().unique())
            for mtype in fake_types:
                fakes_sub = df_scores[df_scores[fake_col] & (df_scores[col] == mtype)]
                active_subjects = set(fakes_sub[subject_col].unique())
                reals_sub = reals[reals[subject_col].isin(active_subjects)]
                sub_df = pd.concat([reals_sub, fakes_sub], ignore_index=True)
                metrics = evaluate_poi_and_dataset(sub_df, score_col=score_col, fake_col=fake_col, subject_col=subject_col)
                rows.append({"axis": col, "slice": str(mtype), **metrics})
        else:
            for val, sub_df in df_scores.groupby(col):
                metrics = evaluate_poi_and_dataset(sub_df, score_col=score_col, fake_col=fake_col, subject_col=subject_col)
                rows.append({"axis": col, "slice": str(val), **metrics})

    return pd.DataFrame(rows)
