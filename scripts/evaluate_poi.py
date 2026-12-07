"""Stage 4 CLI: POI evaluation (AUC, BA_poi, dataset BA) and stratified conferencing breakdowns."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.cache_dataset import build_frame_features, load_video_cache
from src.data.sampling import generate_windows
from src.eval.matching import compute_loo_calibration, fit_whitening_matrix, max_cosine_score
from src.eval.metrics import evaluate_stratified
from src.eval.plotting import plot_stratified_bars
from src.models.baselines import CupidSingleFrameBaseline, TemporalPoolingBaseline
from src.models.temporal_transformer import TemporalTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate POI detectors on cached CUPID embeddings.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--cache-dir", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["cupid_single", "temporal_pool", "temporal_transformer"], required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Required when mode=temporal_transformer.")
    parser.add_argument("--tag", type=str, default=None, help="Output filename tag (defaults to checkpoint experiment_name or mode).")
    parser.add_argument("--input-mode", type=str, default=None, help="Optional input_mode override for temporal_pool (e.g. eye_mean, mouth_mean).")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--all-subjects", action="store_true", help="Evaluate all subjects instead of only test split in identity_splits.json.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def _extract_transformer_descriptors(
    model: TemporalTransformer,
    feats: np.ndarray,
    valid_mask: np.ndarray,
    window_length: int,
    stride: int,
    device: str,
) -> np.ndarray:
    windows = generate_windows(len(valid_mask), window_length=window_length, stride=stride, pad_short=True)
    if not windows:
        return np.zeros((0, model.hidden_dim), dtype=np.float32)

    batch_x, batch_m = [], []
    for start, end in windows:
        f_w = feats[start:end]
        m_w = valid_mask[start:end]
        if len(f_w) < window_length:
            pad = window_length - len(f_w)
            f_w = np.pad(f_w, ((0, pad), (0, 0)), mode="edge")
            m_w = np.pad(m_w, (0, pad), mode="constant", constant_values=False)
        batch_x.append(f_w)
        batch_m.append(m_w)

    x_t = torch.from_numpy(np.stack(batch_x).astype(np.float32)).to(device)
    m_t = torch.from_numpy(np.stack(batch_m).astype(np.bool_)).to(device)
    out = model(x_t, valid_mask=m_t, apply_masking=False)
    return out["embedding"].cpu().numpy()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    eval_cfg = cfg["evaluation"]
    samp = cfg["sampling"]

    cache_dir = Path(args.cache_dir)
    cache_paths = sorted(cache_dir.glob("*.npz"))
    if not cache_paths:
        raise FileNotFoundError(f"No .npz cache files in {args.cache_dir}")

    allowed_subjects: set[str] | None = None
    manifest_path = cache_dir / "identity_splits.json"
    if manifest_path.exists() and not args.all_subjects:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        allowed_subjects = set(manifest.get("test", []))
        print(f"Using held-out test split from identity_splits.json ({len(allowed_subjects)} POIs).")

    model = None
    input_mode = args.input_mode or "cls"
    eval_window_length = int(samp["window_length"])
    eval_window_stride = int(samp["window_stride"])
    run_tag = args.tag or args.mode
    if args.mode == "temporal_transformer":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for mode=temporal_transformer")
        ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        ckpt_cfg = ckpt["config"]
        tm_cfg = ckpt_cfg["temporal_model"]
        input_mode = str(tm_cfg["input_mode"])
        eval_window_length = int(ckpt_cfg["sampling"]["window_length"])
        eval_window_stride = int(ckpt_cfg["sampling"]["window_stride"])
        if args.tag is None:
            run_tag = str(ckpt_cfg.get("experiment_name", args.mode))
        sample_cache = load_video_cache(cache_paths[0])
        input_dim = int(build_frame_features(sample_cache, input_mode=input_mode).shape[-1])
        model = TemporalTransformer(
            input_dim=input_dim,
            max_seq_len=eval_window_length,
            hidden_dim=int(tm_cfg["hidden_dim"]),
            num_layers=int(tm_cfg["num_layers"]),
            num_heads=int(tm_cfg["num_heads"]),
            contrastive_layers=tm_cfg["contrastive_layers"],
        ).to(args.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

    cupid_baseline = CupidSingleFrameBaseline(frame_budget=int(eval_cfg["cupid_single_frame_budget"]))
    pool_baseline = TemporalPoolingBaseline(
        window_length=int(samp["window_length"]),
        stride=int(samp["window_stride"]),
        mode="mean",
    )

    # Group cached videos by subject_id
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in cache_paths:
        data = load_video_cache(path)
        meta = data["metadata"]
        if allowed_subjects is not None and str(meta["subject_id"]) not in allowed_subjects:
            continue
        if args.mode == "cupid_single":
            desc = cupid_baseline.extract_video_descriptors(data["cls_tokens"], data["valid_mask"])
        elif args.mode == "temporal_pool":
            feats = build_frame_features(data, input_mode=input_mode)
            desc = pool_baseline.extract_video_descriptors(feats, data["valid_mask"])
        else:
            assert model is not None
            feats = build_frame_features(data, input_mode=input_mode)
            desc = _extract_transformer_descriptors(
                model,
                feats,
                data["valid_mask"],
                window_length=eval_window_length,
                stride=eval_window_stride,
                device=args.device,
            )
        by_subject[str(meta["subject_id"])].append({"meta": meta, "descriptors": desc})

    rng = random.Random(int(cfg["seed"]))
    num_ref = int(eval_cfg["num_ref_videos"])
    use_whitening = bool(eval_cfg["use_whitening"]) and (args.mode != "cupid_single")
    use_loo = bool(eval_cfg["use_loo_calibration"]) and (args.mode != "cupid_single")
    eps = float(eval_cfg["whitening_eps"])

    score_rows: list[dict[str, Any]] = []
    for subject_id, items in sorted(by_subject.items()):
        reals = [it for it in items if not bool(it["meta"].get("is_fake", False))]
        fakes = [it for it in items if bool(it["meta"].get("is_fake", False))]
        if len(reals) < 2 or not fakes:
            continue

        rng.shuffle(reals)
        n_enroll = min(num_ref, max(1, len(reals) // 2))
        ref_items = reals[:n_enroll]
        test_items = reals[n_enroll:] + fakes

        ref_list = [it["descriptors"] for it in ref_items if len(it["descriptors"]) > 0]
        if not ref_list:
            continue
        ref_all = np.concatenate(ref_list, axis=0)
        inv_sqrt = fit_whitening_matrix(ref_all, eps=eps) if use_whitening else None
        mu, sigma = compute_loo_calibration(ref_list, use_whitening=use_whitening, eps=eps) if use_loo else (0.0, 1.0)

        for it in test_items:
            raw_s = max_cosine_score(ref_all, it["descriptors"], use_whitening=use_whitening, eps=eps, inv_sqrt_cov=inv_sqrt)
            final_s = (raw_s - mu) / sigma if (use_loo and np.isfinite(raw_s)) else raw_s
            meta = it["meta"]
            score_rows.append(
                {
                    "video_id": meta.get("video_id"),
                    "subject_id": subject_id,
                    "is_fake": bool(meta.get("is_fake", False)),
                    "score": final_s,
                    "raw_score": raw_s,
                    "compression": meta.get("compression", "unknown"),
                    "resolution": meta.get("resolution", "unknown"),
                    "background_type": meta.get("background_type", "unknown"),
                    "manipulation_type": meta.get("manipulation_type", "unknown"),
                    "coverage": meta.get("coverage", float("nan")),
                }
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_scores = pd.DataFrame(score_rows)
    df_scores.to_csv(out_dir / f"scores_{run_tag}.csv", index=False)

    stratified = evaluate_stratified(df_scores)
    stratified.to_csv(out_dir / f"metrics_{run_tag}.csv", index=False)
    print(f"=== {run_tag} ===")
    print(stratified[["axis", "slice", "AUC_poi", "BA_poi", "AUC", "BA", "num_videos"]].to_string(index=False))

    for axis in ("compression", "resolution", "background_type", "manipulation_type"):
        if (stratified["axis"] == axis).any():
            plot_stratified_bars(
                stratified,
                axis=axis,
                metric="AUC_poi",
                save_path=out_dir / f"{run_tag}_auc_poi_by_{axis}.png",
            )


if __name__ == "__main__":
    main()
