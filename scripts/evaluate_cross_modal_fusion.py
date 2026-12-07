"""Zero-GPU cross-modal late fusion: Canonical UV Texture (CUPID/Ours) + 3DMM Geometry (MOTIF).

Reads already-saved per-video LOO-calibrated score CSVs from ``results/<dataset>/``
and evaluates equal-weight (0.5 / 0.5) cross-modal combinations as well as a diagnostic
alpha weight sweep across VCF, DF-TIMIT HQ, and DF-TIMIT LQ.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import evaluate_poi_and_dataset, evaluate_stratified

DEFAULT_PAIRS: list[tuple[str, str, str]] = [
    ("cross_uv_cls_motif", "temporal_cls_75f", "motif_pure"),
    ("cross_uv_pool_motif", "temporal_pool", "motif_pure"),
    ("cross_uv_fusion_motif", "fusion_cls_mouth_75f", "motif_pure"),
]

META_COLS = [
    "video_id",
    "subject_id",
    "is_fake",
    "compression",
    "resolution",
    "background_type",
    "manipulation_type",
]


def load_and_align(
    results_dir: Path,
    model_a: str,
    model_b: str,
) -> pd.DataFrame:
    """Load two score CSVs and inner-join them on ``video_id`` with sanity checks."""
    path_a = results_dir / f"scores_{model_a}.csv"
    path_b = results_dir / f"scores_{model_b}.csv"
    if not path_a.exists():
        raise FileNotFoundError(f"Missing score CSV: {path_a}")
    if not path_b.exists():
        raise FileNotFoundError(f"Missing score CSV: {path_b}")

    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)

    keep_a = [c for c in META_COLS if c in df_a.columns] + ["score"]
    merged = df_a[keep_a].rename(columns={"score": "score_a"}).merge(
        df_b[["video_id", "score"]].rename(columns={"score": "score_b"}),
        on="video_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(df_a) or len(merged) != len(df_b):
        print(
            f"[WARN] Aligned {len(merged)} videos for ({model_a}={len(df_a)}, {model_b}={len(df_b)}) "
            f"in {results_dir.name}."
        )
    return merged


def evaluate_dataset_dir(
    results_dir: Path,
    alpha: float = 0.5,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all cross-modal fusion pairs + alpha sweep for one dataset directory."""
    summary_rows: list[dict[str, object]] = []
    sweep_rows: list[dict[str, object]] = []

    # First include individual single-modality reference rows for direct comparison
    for single_model in ("cupid_single", "motif_pure", "temporal_pool", "temporal_cls_75f", "fusion_cls_mouth_75f"):
        p = results_dir / f"scores_{single_model}.csv"
        if not p.exists():
            continue
        df_s = pd.read_csv(p)
        m = evaluate_poi_and_dataset(df_s)
        summary_rows.append(
            {
                "dataset": results_dir.name,
                "model": single_model,
                "kind": "single",
                **m,
            }
        )

    for fusion_name, model_a, model_b in DEFAULT_PAIRS:
        path_a = results_dir / f"scores_{model_a}.csv"
        path_b = results_dir / f"scores_{model_b}.csv"
        if not (path_a.exists() and path_b.exists()):
            print(f"[SKIP] {fusion_name} on {results_dir.name} (missing {model_a} or {model_b})")
            continue

        merged = load_and_align(results_dir, model_a, model_b)

        # Primary equal-weight (or user alpha) fusion
        df_fused = merged.drop(columns=["score_a", "score_b"]).copy()
        df_fused["score"] = alpha * merged["score_a"].to_numpy(dtype=np.float64) + (
            1.0 - alpha
        ) * merged["score_b"].to_numpy(dtype=np.float64)

        stratified = evaluate_stratified(df_fused)
        overall = stratified[stratified["axis"] == "overall"].iloc[0].to_dict()
        summary_rows.append(
            {
                "dataset": results_dir.name,
                "model": fusion_name,
                "kind": f"cross_modal(a={alpha:.2f})",
                "AUC": overall["AUC"],
                "BA": overall["BA"],
                "dataset_threshold": overall["dataset_threshold"],
                "AUC_poi": overall["AUC_poi"],
                "BA_poi": overall["BA_poi"],
                "BA_gap": overall["BA_gap"],
                "poi_threshold_std": overall["poi_threshold_std"],
                "num_pois": overall["num_pois"],
                "num_videos": overall["num_videos"],
            }
        )

        if save_outputs:
            df_fused.to_csv(results_dir / f"scores_{fusion_name}.csv", index=False)
            stratified.to_csv(results_dir / f"metrics_{fusion_name}.csv", index=False)

        # Diagnostic weight sweep: alpha * UV + (1 - alpha) * MOTIF
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            df_tmp = df_fused.copy()
            df_tmp["score"] = a * merged["score_a"].to_numpy(dtype=np.float64) + (
                1.0 - a
            ) * merged["score_b"].to_numpy(dtype=np.float64)
            m = evaluate_poi_and_dataset(df_tmp)
            sweep_rows.append(
                {
                    "dataset": results_dir.name,
                    "fusion": fusion_name,
                    "alpha_uv": a,
                    "AUC_poi": m["AUC_poi"],
                    "BA_poi": m["BA_poi"],
                    "AUC": m["AUC"],
                    "BA": m["BA"],
                    "BA_gap": m["BA_gap"],
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(sweep_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-modal late fusion: UV Texture + 3DMM MOTIF.")
    parser.add_argument(
        "--results-root",
        type=str,
        required=True,
        help="Root results directory containing vcf_dataset/, dftimit_hq/, dftimit_lq/.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["vcf_dataset", "dftimit_hq", "dftimit_lq"],
        help="Dataset subdirectories to evaluate.",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight on UV branch (default: 0.5).")
    parser.add_argument("--no-save", action="store_true", help="Do not write scores/metrics CSVs.")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    all_summaries: list[pd.DataFrame] = []
    all_sweeps: list[pd.DataFrame] = []

    for ds in args.datasets:
        ds_dir = results_root / ds
        if not ds_dir.exists():
            print(f"[SKIP] Directory not found: {ds_dir}")
            continue
        df_sum, df_swp = evaluate_dataset_dir(ds_dir, alpha=args.alpha, save_outputs=not args.no_save)
        all_summaries.append(df_sum)
        all_sweeps.append(df_swp)

        print(f"\n==================== {ds} ====================")
        cols = ["model", "kind", "AUC_poi", "BA_poi", "AUC", "BA", "BA_gap", "num_videos"]
        print(df_sum[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if not all_summaries:
        raise RuntimeError("No dataset directories were evaluated.")

    combined = pd.concat(all_summaries, ignore_index=True)
    sweep_combined = pd.concat(all_sweeps, ignore_index=True)

    # Cross-dataset mean table
    mean_df = (
        combined.groupby(["model", "kind"], as_index=False)[["AUC_poi", "BA_poi", "AUC", "BA", "BA_gap"]]
        .mean()
        .sort_values(by=["AUC_poi", "BA"], ascending=False)
    )
    print("\n==================== MEAN ACROSS DATASETS ====================")
    print(mean_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if not args.no_save:
        combined.to_csv(results_root / "cross_modal_fusion_summary.csv", index=False)
        sweep_combined.to_csv(results_root / "cross_modal_fusion_alpha_sweep.csv", index=False)
        print(f"\nSaved summary CSVs to {results_root}")


if __name__ == "__main__":
    main()
