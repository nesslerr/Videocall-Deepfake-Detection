"""Apples-to-apples end-to-end inference time benchmark on a single GPU.

Measures wall-clock per-video inference time (mean, std, median, min, max) on the
exact same N raw VCF ``.mp4`` videos (10 s @ 30 FPS -> 250 frames @ 25 FPS) for:
  1. ``cupid_single`` (10 uniform frames + UV + frozen CUPID + max-cosine)
  2. ``motif_pure`` (official polimi-ispl/MOTIF end-to-end 3DMM + 2-branch TT)
  3. ``temporal_pool`` (250 frames + UV + frozen CUPID + 75f mean + whitening/LOO)
  4. ``temporal_cls_75f`` (250 frames + UV + frozen CUPID + 1-branch TT + whitening/LOO)
  5. ``fusion_cls_mouth_75f`` (250 frames + UV + frozen CUPID + 2-branch TT + fusion)

Reference enrollment is performed once beforehand (realistic deployment setting),
and 1 warmup video is run before timing to exclude CUDA/JIT initialization overhead.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.datasets import index_vcf_dataset
from src.data.sampling import generate_windows, read_video_frames_at_indices, sample_uniform_indices
from src.eval.matching import fit_whitening_matrix, max_cosine_score
from src.frontend.uv_extractor import TDDFAV3UVExtractor
from src.models.baselines import CupidSingleFrameBaseline, TemporalPoolingBaseline
from src.models.cupid_encoder import FrozenCupidEncoder
from src.models.temporal_transformer import TemporalTransformer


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
    return model(x_t, valid_mask=m_t, apply_masking=False)["embedding"].cpu().numpy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark end-to-end per-video inference times on a single GPU.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-root", type=str, required=True, help="Local extracted VCF dataset root.")
    parser.add_argument("--output-csv", type=str, required=True, help="Path to save timing summary CSV.")
    parser.add_argument("--num-videos", type=int, default=20, help="Number of test videos to time (after 1 warmup).")
    parser.add_argument("--skip-motif", action="store_true", help="Skip official MOTIF if not installed.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _load_tt_checkpoint(ckpt_path: Path, device: str) -> tuple[TemporalTransformer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt["config"]
    tm_cfg = ckpt_cfg["temporal_model"]
    model = TemporalTransformer(
        input_dim=192,
        max_seq_len=int(ckpt_cfg["sampling"]["window_length"]),
        hidden_dim=int(tm_cfg["hidden_dim"]),
        num_layers=int(tm_cfg["num_layers"]),
        num_heads=int(tm_cfg["num_heads"]),
        contrastive_layers=tm_cfg["contrastive_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt_cfg


def _summarize(name: str, gpu_name: str, times: list[float], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    arr = np.asarray(times, dtype=np.float64)
    row: dict[str, Any] = {
        "model": name,
        "gpu": gpu_name,
        "num_videos": len(times),
        "mean_sec": round(float(arr.mean()), 4),
        "std_sec": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "median_sec": round(float(np.median(arr)), 4),
        "min_sec": round(float(arr.min()), 4),
        "max_sec": round(float(arr.max()), 4),
        "realtime_factor_10s": round(10.0 / float(arr.mean()), 2) if arr.mean() > 0 else float("nan"),
    }
    if extra:
        row.update(extra)
    return row


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    samp = cfg["sampling"]
    cupid_cfg = cfg["cupid"]

    gpu_name = torch.cuda.get_device_name(0) if (args.device.startswith("cuda") and torch.cuda.is_available()) else "CPU"
    print(f"Benchmarking on device: {gpu_name}")

    # Pick 1 subject with >= 6 real videos for enrollment + N diverse test videos
    records = index_vcf_dataset(args.data_root)
    reals = [r for r in records if not r.is_fake]
    fakes = [r for r in records if r.is_fake]
    first_subj = reals[0].subject_id
    ref_videos = [r.path for r in reals if r.subject_id == first_subj][:6]

    # Sample balanced resolutions/compressions for timing videos (1 warmup + num_videos timed)
    pool = [r.path for r in fakes if r.subject_id == first_subj] + [r.path for r in reals if r.subject_id != first_subj]
    step = max(1, len(pool) // (args.num_videos + 1))
    selected = pool[::step][: args.num_videos + 1]
    warmup_video = selected[0]
    bench_videos = selected[1 : args.num_videos + 1]
    print(f"Selected 1 warmup + {len(bench_videos)} benchmark videos (10 s VCF clips).")

    # Initialize UV + frozen CUPID frontend (exact same arguments as scripts/extract_cache.py)
    uv_extractor = TDDFAV3UVExtractor(
        cupid_repo=paths["cupid_repo"],
        weights_dir=paths["tddfa_weights_dir"],
        device=args.device,
        uv_size=int(samp["cupid_uv_size"]),
    )
    cupid_encoder = FrozenCupidEncoder.from_cupid_repo(
        cupid_repo=paths["cupid_repo"],
        weights_path=paths["cupid_weights"],
        device=args.device,
        mouth_rows=tuple(cupid_cfg["mouth_patch_rows"]),
        mouth_cols=tuple(cupid_cfg["mouth_patch_cols"]),
    )

    ckpt_dir = Path(paths["checkpoint_dir"])
    cls_model, cls_cfg = _load_tt_checkpoint(ckpt_dir / "temporal_cls_75f" / "best.pt", args.device)
    mouth_model, _ = _load_tt_checkpoint(ckpt_dir / "temporal_mouth_75f" / "best.pt", args.device)

    win_len = int(cls_cfg["sampling"]["window_length"])
    win_stride = int(cls_cfg["sampling"]["window_stride"])
    cupid_budget = int(cfg["evaluation"]["cupid_single_frame_budget"])
    eps = float(cfg["evaluation"]["whitening_eps"])
    batch_size = int(cupid_cfg["extract_batch_size"])

    cupid_baseline = CupidSingleFrameBaseline(frame_budget=cupid_budget)
    pool_baseline = TemporalPoolingBaseline(window_length=win_len, stride=win_stride, mode="mean")

    # Dummy pre-enrolled reference matrices (36 windows x 192, realistic 6-video enrollment size)
    rng = np.random.default_rng(42)
    ref_single = rng.normal(size=(60, 192)).astype(np.float32)
    ref_single /= np.linalg.norm(ref_single, axis=-1, keepdims=True)
    ref_win = rng.normal(size=(36, 192)).astype(np.float32)
    ref_win /= np.linalg.norm(ref_win, axis=-1, keepdims=True)
    inv_sqrt = fit_whitening_matrix(ref_win, eps=eps)

    def _run_cupid_single(video_path: str) -> float:
        _sync(args.device)
        t0 = time.perf_counter()
        # Read video metadata & uniformly sample exactly 10 frames (CUPID paper protocol)
        import cv2
        cap = cv2.VideoCapture(video_path)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = sample_uniform_indices(max(1, n_total), cupid_budget)
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        uv_res = uv_extractor.extract_sequence(frames)
        enc = cupid_encoder.extract_video_embeddings(
            uv_maps_uint8=uv_res.uv_maps,
            valid_mask=uv_res.valid_mask,
            batch_size=batch_size,
            device=args.device,
            return_all_patches=False,
        )
        desc = cupid_baseline.extract_video_descriptors(enc["cls_tokens"], uv_res.valid_mask)
        _ = max_cosine_score(ref_single, desc, use_whitening=False)
        _sync(args.device)
        return time.perf_counter() - t0

    def _run_full_temporal(video_path: str) -> dict[str, float]:
        _sync(args.device)
        t0 = time.perf_counter()
        frames, _, _ = read_video_frames_at_indices(video_path, target_fps=float(samp["target_fps"]))
        uv_res = uv_extractor.extract_sequence(frames)
        enc = cupid_encoder.extract_video_embeddings(
            uv_maps_uint8=uv_res.uv_maps,
            valid_mask=uv_res.valid_mask,
            batch_size=batch_size,
            device=args.device,
            return_all_patches=False,
        )
        _sync(args.device)
        t_frontend = time.perf_counter() - t0

        cls_tokens = enc["cls_tokens"]
        mouth_mean = enc["mouth_tokens"].mean(axis=1)
        valid_mask = uv_res.valid_mask

        # temporal_pool head
        t1 = time.perf_counter()
        d_pool = pool_baseline.extract_video_descriptors(cls_tokens, valid_mask)
        _ = max_cosine_score(ref_win, d_pool, use_whitening=True, eps=eps, inv_sqrt_cov=inv_sqrt)
        t_pool_head = time.perf_counter() - t1

        # temporal_cls_75f head
        _sync(args.device)
        t2 = time.perf_counter()
        d_cls = _extract_transformer_descriptors(cls_model, cls_tokens, valid_mask, win_len, win_stride, args.device)
        s_cls = max_cosine_score(ref_win, d_cls, use_whitening=True, eps=eps, inv_sqrt_cov=inv_sqrt)
        _sync(args.device)
        t_cls_head = time.perf_counter() - t2

        # mouth_75f head (for 2-branch fusion)
        _sync(args.device)
        t3 = time.perf_counter()
        d_mouth = _extract_transformer_descriptors(mouth_model, mouth_mean, valid_mask, win_len, win_stride, args.device)
        s_mouth = max_cosine_score(ref_win, d_mouth, use_whitening=True, eps=eps, inv_sqrt_cov=inv_sqrt)
        _ = 0.5 * (s_cls + s_mouth)
        _sync(args.device)
        t_mouth_head = time.perf_counter() - t3

        return {
            "frontend": t_frontend,
            "temporal_pool": t_frontend + t_pool_head,
            "temporal_cls_75f": t_frontend + t_cls_head,
            "fusion_cls_mouth_75f": t_frontend + t_cls_head + t_mouth_head,
            "tt_head_only": t_cls_head + t_mouth_head,
        }

    # Warmup CUPID + Temporal models
    print("Running warmup video for CUPID & temporal models...")
    _run_cupid_single(warmup_video)
    _run_full_temporal(warmup_video)

    t_single, t_pool, t_cls, t_fusion, t_front, t_heads = [], [], [], [], [], []
    for i, vp in enumerate(bench_videos, 1):
        ts = _run_cupid_single(vp)
        tf = _run_full_temporal(vp)
        t_single.append(ts)
        t_pool.append(tf["temporal_pool"])
        t_cls.append(tf["temporal_cls_75f"])
        t_fusion.append(tf["fusion_cls_mouth_75f"])
        t_front.append(tf["frontend"])
        t_heads.append(tf["tt_head_only"])
        print(
            f"[{i:02d}/{len(bench_videos)}] cupid_single={ts:.3f}s | "
            f"temporal_cls_75f={tf['temporal_cls_75f']:.3f}s | "
            f"fusion_cls_mouth_75f={tf['fusion_cls_mouth_75f']:.3f}s (TT heads={tf['tt_head_only']*1000:.1f}ms)"
        )

    rows = [
        _summarize("cupid_single (10f)", gpu_name, t_single),
        _summarize("temporal_pool (250f)", gpu_name, t_pool),
        _summarize("temporal_cls_75f (250f)", gpu_name, t_cls),
        _summarize(
            "fusion_cls_mouth_75f (250f)",
            gpu_name,
            t_fusion,
            extra={"mean_tt_heads_ms": round(float(np.mean(t_heads)) * 1000.0, 2)},
        ),
    ]

    # Benchmark official polimi-ispl/MOTIF on the exact same 20 videos
    if not args.skip_motif:
        try:
            from motif import MotifPipeline  # type: ignore[import-not-found]
            print("\nLoading official MotifPipeline for apples-to-apples timing...")
            motif_pipe = MotifPipeline()
            motif_ref = motif_pipe.extract_reference_set(ref_videos)
            # Warmup
            _ = motif_pipe.score(motif_ref, warmup_video)
            t_motif = []
            for i, vp in enumerate(bench_videos, 1):
                _sync(args.device)
                tm0 = time.perf_counter()
                _ = motif_pipe.score(motif_ref, vp)
                _sync(args.device)
                dt = time.perf_counter() - tm0
                t_motif.append(dt)
                print(f"[{i:02d}/{len(bench_videos)}] motif_pure={dt:.3f}s")
            rows.insert(1, _summarize("motif_pure (250f)", gpu_name, t_motif))
        except Exception as exc:
            print(f"[WARN] Skipped motif_pure benchmark: {type(exc).__name__}: {exc}")

    df = pd.DataFrame(rows)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\n=== INFERENCE TIME BENCHMARK ({gpu_name}, {len(bench_videos)} × 10s VCF videos) ===")
    print(df.to_string(index=False))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
