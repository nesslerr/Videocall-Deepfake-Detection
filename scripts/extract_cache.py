"""Stage 1 & 2 CLI: Resumable timestamp-aware UV extraction and frozen CUPID embedding caching."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.config import load_config
from src.data.cache_dataset import save_video_cache
from src.data.datasets import index_deepspeak_v2, index_dftimit_dataset, index_vcf_dataset, split_by_identity
from src.data.sampling import read_video_frames_at_indices
from src.frontend.uv_extractor import MockUVExtractor, TDDFAV3UVExtractor
from src.models.cupid_encoder import FrozenCupidEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract UV maps and cache frozen CUPID embeddings.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, choices=["vcf", "deepspeak", "dftimit"], required=True)
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset root directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override cache output directory.")
    parser.add_argument("--max-videos", type=int, default=None, help="Limit number of videos (smoke test).")
    parser.add_argument("--resume", action="store_true", help="Skip videos whose .npz cache already exists.")
    parser.add_argument(
        "--skip-train-fakes",
        action="store_true",
        help="Keep all real videos + only fake videos belonging to held-out test subjects (saves ~65% time/storage).",
    )
    parser.add_argument("--mock", action="store_true", help="Use MockUVExtractor + random CUPID weights (CPU dry run).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    samp = cfg["sampling"]
    cupid_cfg = cfg["cupid"]

    if args.dataset == "vcf":
        data_root = Path(args.data_root or paths["vcf_root"])
        records = index_vcf_dataset(data_root)
        default_out = Path(paths["cache_dir"]) / "vcf_dataset"
    elif args.dataset == "dftimit":
        if not args.data_root:
            raise ValueError("--data-root is required when --dataset dftimit")
        data_root = Path(args.data_root)
        records = index_dftimit_dataset(data_root)
        default_out = Path(paths["cache_dir"]) / f"dftimit_{data_root.name}"
    else:
        data_root = Path(args.data_root or paths["deepspeak_root"])
        records = index_deepspeak_v2(data_root)
        default_out = Path(paths["cache_dir"]) / "deepspeak_v2"

    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "extraction_telemetry.jsonl"

    # Compute and persist deterministic identity-disjoint train/val/test split
    split_cfg = cfg.get("splits", {})
    splits = split_by_identity(
        records,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        seed=int(cfg["seed"]),
    )
    split_manifest = {
        k: sorted({r.subject_id for r in v}) for k, v in splits.items()
    }
    with open(out_dir / "identity_splits.json", "w", encoding="utf-8") as sf:
        json.dump(split_manifest, sf, indent=2)

    if args.skip_train_fakes:
        test_subjects = set(split_manifest["test"])
        total_before = len(records)
        records = [r for r in records if (not r.is_fake) or (r.subject_id in test_subjects)]
        print(
            f"[--skip-train-fakes] Filtered {total_before} -> {len(records)} videos "
            f"(all reals + fakes for {len(test_subjects)} test subjects)."
        )

    if args.max_videos is not None:
        records = records[: args.max_videos]

    eye_rows = tuple(cupid_cfg["eye_patch_rows"]) if "eye_patch_rows" in cupid_cfg else None
    eye_cols = tuple(cupid_cfg["eye_patch_cols"]) if "eye_patch_cols" in cupid_cfg else None

    if args.mock:
        uv_extractor = MockUVExtractor(uv_size=samp["cupid_uv_size"])
        encoder = FrozenCupidEncoder(
            uv_size=samp["cupid_uv_size"],
            patch_size=cupid_cfg["patch_size"],
            embed_dim=cupid_cfg["embed_dim"],
            num_layers=cupid_cfg["num_layers"],
            num_heads=cupid_cfg["num_heads"],
            mouth_rows=tuple(cupid_cfg["mouth_patch_rows"]),
            mouth_cols=tuple(cupid_cfg["mouth_patch_cols"]),
            eye_rows=eye_rows,
            eye_cols=eye_cols,
        )
    else:
        uv_extractor = TDDFAV3UVExtractor(
            cupid_repo=paths["cupid_repo"],
            weights_dir=paths["tddfa_weights_dir"],
            device=args.device,
            uv_size=samp["cupid_uv_size"],
        )
        encoder = FrozenCupidEncoder.from_cupid_repo(
            cupid_repo=paths["cupid_repo"],
            weights_path=paths["cupid_weights"],
            device=args.device,
            mouth_rows=tuple(cupid_cfg["mouth_patch_rows"]),
            mouth_cols=tuple(cupid_cfg["mouth_patch_cols"]),
            eye_rows=eye_rows,
            eye_cols=eye_cols,
        )

    skipped = 0
    processed = 0
    failed = 0

    with open(telemetry_path, "a", encoding="utf-8") as log_f:
        for rec in tqdm(records, desc=f"Caching {args.dataset}"):
            cache_file = out_dir / f"{rec.video_id}.npz"
            if args.resume and cache_file.exists():
                skipped += 1
                continue

            t0 = time.perf_counter()
            try:
                frames_rgb, frame_indices, video_meta = read_video_frames_at_indices(
                    rec.path,
                    target_fps=float(samp["target_fps"]),
                )
                uv_res = uv_extractor.extract_sequence(frames_rgb)
                t_enc0 = time.perf_counter()
                emb = encoder.extract_video_embeddings(
                    uv_maps_uint8=uv_res.uv_maps,
                    valid_mask=uv_res.valid_mask,
                    batch_size=int(cupid_cfg["extract_batch_size"]),
                    device=args.device,
                    return_all_patches=bool(cupid_cfg["save_full_patches"]),
                )
                enc_sec = time.perf_counter() - t_enc0
                total_sec = time.perf_counter() - t0

                meta = {
                    **rec.to_dict(),
                    **video_meta,
                    "coverage": uv_res.coverage,
                    "uv_elapsed_sec": uv_res.elapsed_sec,
                    "encoder_elapsed_sec": enc_sec,
                    "total_elapsed_sec": total_sec,
                    "error_counts": uv_res.error_counts,
                }
                save_video_cache(
                    cache_path=cache_file,
                    cls_tokens=emb["cls_tokens"],
                    mouth_tokens=emb["mouth_tokens"],
                    eye_tokens=emb.get("eye_tokens"),
                    patch_tokens=emb.get("patch_tokens"),
                    valid_mask=uv_res.valid_mask,
                    frame_indices=frame_indices,
                    metadata=meta,
                )
                log_f.write(json.dumps({"status": "ok", **meta}) + "\n")
                log_f.flush()
                processed += 1
            except Exception as exc:  # noqa: BLE001 — never crash batch runs
                failed += 1
                log_f.write(
                    json.dumps(
                        {
                            "status": "error",
                            "video_id": rec.video_id,
                            "path": rec.path,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    + "\n"
                )
                log_f.flush()

    print(f"Done. processed={processed}, skipped={skipped}, failed={failed}. Logs: {telemetry_path}")


if __name__ == "__main__":
    main()
