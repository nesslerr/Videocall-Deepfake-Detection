"""Baseline evaluation CLI: Official polimi-ispl/MOTIF (pure 3DMM geometry) on held-out VCF test POIs.

Evaluates the pretrained ``polimi-ispl/MOTIF`` pipeline on the exact same 24 held-out
test POIs and the exact same 6 enrollment reference videos per POI used in Stage 4
(``scripts/evaluate_poi.py``), with full per-video ``--resume`` support.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.config import load_config
from src.data.datasets import VideoRecord, index_dftimit_dataset, index_vcf_dataset
from src.eval.metrics import evaluate_stratified
from src.eval.plotting import plot_stratified_bars


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate official polimi-ispl/MOTIF baseline on VCF test POIs.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, choices=["vcf", "dftimit"], default="vcf")
    parser.add_argument("--data-root", type=str, required=True, help="Local extracted dataset root.")
    parser.add_argument("--splits-file", type=str, default=None, help="Path to identity_splits.json (not needed with --all-subjects).")
    parser.add_argument("--all-subjects", action="store_true", help="Evaluate all subjects (zero-shot cross-dataset).")
    parser.add_argument(
        "--reference-scores-csv",
        type=str,
        default=None,
        help="Optional scores_cupid_single.csv from Stage 4 to match the exact 1,296 test / 144 ref videos 1-to-1.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for CSVs and plots.")
    parser.add_argument(
        "--motif-cache-dir",
        type=str,
        default=None,
        help="Directory to cache per-POI MOTIF reference sets (.npz). Defaults to <output-dir>/motif_refs.",
    )
    parser.add_argument("--resume", action="store_true", help="Skip already-scored video_ids in scores_motif_pure.jsonl.")
    parser.add_argument("--max-pois", type=int, default=None, help="Optional cap on number of POIs (for smoke test).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _extract_numeric_scores(result: Any) -> dict[str, float]:
    """Normalize MotifPipeline return types (float, dict, or dataclass) into score fields."""
    if isinstance(result, (int, float, np.floating)):
        return {"score": float(result)}

    data: dict[str, Any]
    if isinstance(result, dict):
        data = result
    elif hasattr(result, "__dict__"):
        data = vars(result)
    else:
        raise TypeError(f"Unsupported MOTIF score return type: {type(result)} -> {result!r}")

    def _pick(keys: tuple[str, ...]) -> float | None:
        for k in keys:
            if k in data and data[k] is not None:
                val = data[k]
                if isinstance(val, (int, float, np.floating)):
                    return float(val)
        return None

    fused = _pick(("score", "fused_score", "fusion_score", "z_fusion", "final_score", "combined_score"))
    glob = _pick(("global_score", "z_global", "global_z", "score_global"))
    mouth = _pick(("mouth_score", "z_mouth", "mouth_z", "score_mouth"))

    if fused is None:
        if glob is not None and mouth is not None:
            fused = 0.5 * (glob + mouth)
        else:
            raise KeyError(f"Could not find numeric score field in MOTIF result keys: {list(data.keys())}")

    out = {"score": fused}
    if glob is not None:
        out["global_score"] = glob
    if mouth is not None:
        out["mouth_score"] = mouth
    return out


class MotifBaselineAdapter:
    """Thin adapter around official ``polimi-ispl/MOTIF`` ``MotifPipeline``."""

    def __init__(self, device: str = "cuda") -> None:
        try:
            from motif import MotifPipeline  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - external package
            raise ImportError(
                "Could not import MotifPipeline from polimi-ispl/MOTIF. "
                "Install it with: pip install --no-deps -e /content/external/MOTIF"
            ) from exc

        sig = inspect.signature(MotifPipeline.__init__)
        kwargs: dict[str, Any] = {}
        if "device" in sig.parameters:
            kwargs["device"] = device
        self.pipeline = MotifPipeline(**kwargs)
        self._ref_method = self._find_method(("extract_reference", "extract_reference_set", "build_reference", "enroll"))
        self._score_method = self._find_method(("score_video", "score", "score_file", "predict"))
        if self._score_method is None:
            pub = [m for m in dir(self.pipeline) if not m.startswith("_")]
            raise AttributeError(f"Could not locate scoring method on MotifPipeline. Public attrs: {pub}")
        print(
            f"[MotifBaselineAdapter] ref_method={getattr(self._ref_method, '__name__', None)}"
            f"{inspect.signature(self._ref_method) if self._ref_method else ''}, "
            f"score_method={self._score_method.__name__}{inspect.signature(self._score_method)}"
        )

    def _find_method(self, names: tuple[str, ...]):
        for name in names:
            fn = getattr(self.pipeline, name, None)
            if callable(fn):
                return fn
        return None

    def extract_reference(self, ref_paths: list[str], save_path: Path) -> Any:
        if self._ref_method is None:
            return ref_paths

        if save_path.exists():
            # Try loading cached reference set if MotifPipeline accepts a path or has load_reference
            loader = self._find_method(("load_reference", "load_reference_set"))
            if loader is not None:
                return loader(str(save_path))
            return str(save_path)

        sig = inspect.signature(self._ref_method)
        params = list(sig.parameters.keys())
        kwargs: dict[str, Any] = {}

        if "reference" in params:
            kwargs["reference"] = ref_paths
        elif "reference_videos" in params:
            kwargs["reference_videos"] = ref_paths
        elif "video_paths" in params:
            kwargs["video_paths"] = ref_paths
        elif "videos" in params:
            kwargs["videos"] = ref_paths

        for out_key in ("output", "output_path", "save_path", "path"):
            if out_key in params:
                kwargs[out_key] = str(save_path)
                break

        if kwargs:
            ref_obj = self._ref_method(**kwargs)
        else:
            ref_obj = self._ref_method(ref_paths)

        if save_path.exists():
            return str(save_path)
        return ref_obj

    def score_video(self, ref_handle: Any, test_video_path: str) -> dict[str, float]:
        assert self._score_method is not None
        sig = inspect.signature(self._score_method)
        params = list(sig.parameters.keys())
        kwargs: dict[str, Any] = {}

        is_path_ref = isinstance(ref_handle, (str, Path))
        is_list_ref = isinstance(ref_handle, list)

        if is_list_ref:
            for k in ("reference", "reference_videos", "ref_videos"):
                if k in params:
                    kwargs[k] = ref_handle
                    break
        else:
            for k in ("reference_set", "reference", "ref_set", "reference_path"):
                if k in params:
                    kwargs[k] = str(ref_handle) if is_path_ref else ref_handle
                    break

        for k in ("test", "test_video", "query", "query_video", "video", "video_path"):
            if k in params:
                kwargs[k] = test_video_path
                break

        if len(kwargs) >= 2:
            raw = self._score_method(**kwargs)
        else:
            raw = self._score_method(ref_handle, test_video_path)
        return _extract_numeric_scores(raw)


def _select_ref_and_test_records(
    records: list[VideoRecord],
    test_subjects: set[str],
    num_ref: int,
    seed: int,
    reference_scores_csv: str | None = None,
) -> dict[str, tuple[list[VideoRecord], list[VideoRecord]]]:
    """Partition each test POI's videos into exact (ref_records, test_records)."""
    by_subject: dict[str, list[VideoRecord]] = defaultdict(list)
    for rec in records:
        if rec.subject_id in test_subjects:
            by_subject[rec.subject_id].append(rec)

    known_test_ids: set[str] | None = None
    if reference_scores_csv and Path(reference_scores_csv).exists():
        df_ref = pd.read_csv(reference_scores_csv)
        known_test_ids = set(df_ref["video_id"].astype(str).tolist())
        print(f"Matched exact test video IDs from {reference_scores_csv} ({len(known_test_ids)} test videos).")

    rng = random.Random(seed)
    partitions: dict[str, tuple[list[VideoRecord], list[VideoRecord]]] = {}
    for subj, items in sorted(by_subject.items()):
        reals = sorted([r for r in items if not r.is_fake], key=lambda r: r.video_id)
        fakes = sorted([r for r in items if r.is_fake], key=lambda r: r.video_id)
        if len(reals) < 2 or not fakes:
            continue

        if known_test_ids is not None:
            ref_recs = [r for r in reals if r.video_id not in known_test_ids]
            test_recs = [r for r in reals if r.video_id in known_test_ids] + [
                r for r in fakes if r.video_id in known_test_ids
            ]
        else:
            rng.shuffle(reals)
            n_enroll = min(num_ref, max(1, len(reals) // 2))
            ref_recs = reals[:n_enroll]
            test_recs = reals[n_enroll:] + fakes

        if ref_recs and test_recs:
            partitions[subj] = (ref_recs, test_recs)
    return partitions


def _save_metrics_and_plots(df_scores: pd.DataFrame, out_dir: Path, tag: str) -> None:
    df_scores.to_csv(out_dir / f"scores_{tag}.csv", index=False)
    stratified = evaluate_stratified(df_scores)
    stratified.to_csv(out_dir / f"metrics_{tag}.csv", index=False)
    print(f"\n=== {tag} ===")
    print(stratified[["axis", "slice", "AUC_poi", "BA_poi", "AUC", "BA", "num_videos"]].to_string(index=False))
    for axis in ("compression", "resolution", "background_type", "manipulation_type"):
        if (stratified["axis"] == axis).any():
            plot_stratified_bars(
                stratified,
                axis=axis,
                metric="AUC_poi",
                save_path=out_dir / f"{tag}_auc_poi_by_{axis}.png",
            )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    eval_cfg = cfg["evaluation"]

    records = index_dftimit_dataset(args.data_root) if args.dataset == "dftimit" else index_vcf_dataset(args.data_root)
    if args.all_subjects:
        test_subjects = {r.subject_id for r in records}
    else:
        if not args.splits_file:
            raise ValueError("--splits-file is required unless --all-subjects is set.")
        manifest = json.loads(Path(args.splits_file).read_text(encoding="utf-8"))
        test_subjects = set(manifest.get("test", []))
        if not test_subjects:
            raise ValueError(f"No 'test' subjects found in {args.splits_file}")
    partitions = _select_ref_and_test_records(
        records=records,
        test_subjects=test_subjects,
        num_ref=int(eval_cfg["num_ref_videos"]),
        seed=int(cfg["seed"]),
        reference_scores_csv=args.reference_scores_csv,
    )
    if args.max_pois is not None:
        partitions = dict(list(partitions.items())[: args.max_pois])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    motif_cache_dir = Path(args.motif_cache_dir or (out_dir / "motif_refs"))
    motif_cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "scores_motif_pure.jsonl"

    completed_rows: dict[str, dict[str, Any]] = {}
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "video_id" in row and np.isfinite(row.get("score", float("nan"))):
                completed_rows[str(row["video_id"])] = row
        print(f"[--resume] Loaded {len(completed_rows)} already-scored videos from {jsonl_path}")

    adapter = MotifBaselineAdapter(device=args.device)

    total_test = sum(len(t) for _, t in partitions.values())
    print(f"Evaluating official MOTIF on {len(partitions)} test POIs ({total_test} test videos)...")

    failed = 0
    with open(jsonl_path, "a", encoding="utf-8") as log_f:
        for subj, (ref_recs, test_recs) in tqdm(partitions.items(), desc="MOTIF POIs"):
            pending = [r for r in test_recs if r.video_id not in completed_rows]
            if not pending:
                continue

            ref_paths = [r.path for r in ref_recs]
            ref_save = motif_cache_dir / f"ref_{subj}.npz"
            ref_handle = adapter.extract_reference(ref_paths, save_path=ref_save)

            for rec in tqdm(pending, desc=f"POI {subj[:8]}", leave=False):
                try:
                    scores = adapter.score_video(ref_handle, rec.path)
                    row = {
                        "video_id": rec.video_id,
                        "subject_id": rec.subject_id,
                        "is_fake": bool(rec.is_fake),
                        "score": scores["score"],
                        "global_score": scores.get("global_score", float("nan")),
                        "mouth_score": scores.get("mouth_score", float("nan")),
                        "compression": rec.compression,
                        "resolution": rec.resolution,
                        "background_type": rec.background_type,
                        "manipulation_type": rec.manipulation_type,
                    }
                    completed_rows[rec.video_id] = row
                    log_f.write(json.dumps(row) + "\n")
                    log_f.flush()
                except Exception as exc:
                    failed += 1
                    print(f"[WARN] MOTIF failed on {rec.video_id}: {type(exc).__name__}: {exc}")

    df_all = pd.DataFrame(list(completed_rows.values()))
    if df_all.empty:
        raise RuntimeError("No MOTIF scores were produced.")

    _save_metrics_and_plots(df_all, out_dir=out_dir, tag="motif_pure")

    if "global_score" in df_all.columns and df_all["global_score"].notna().all():
        df_g = df_all.copy()
        df_g["score"] = df_g["global_score"]
        _save_metrics_and_plots(df_g, out_dir=out_dir, tag="motif_global")

    if "mouth_score" in df_all.columns and df_all["mouth_score"].notna().all():
        df_m = df_all.copy()
        df_m["score"] = df_m["mouth_score"]
        _save_metrics_and_plots(df_m, out_dir=out_dir, tag="motif_mouth")

    print(f"\nDone. scored={len(df_all)}/{total_test}, failed={failed}.")


if __name__ == "__main__":
    main()
