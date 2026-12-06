"""CLI to generate spatio-temporal interpretability figures and side-by-side video (Real vs. Fake).

Produces:
  1. ``filmstrip_real_vs_fake.png``: 8 consecutive/evenly spaced frames showing original frame,
     canonical UV texture, and per-frame decoded UV residual heatmap M_t (shared colorbar,
     mouth-region box overlaid) for a genuine vs. deepfake video of the same held-out test POI.
  2. ``temporal_curves_real_vs_fake.png``: Continuous 25 FPS Full-Face & Mouth-Region UV residual
     anomaly curves over time (0-10 s) + per-window 2-branch Temporal Transformer z-scores.
  3. ``spatiotemporal_real_vs_fake.mp4``: Side-by-side 25 FPS animated video for presentations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.datasets import index_vcf_dataset
from src.data.sampling import generate_windows, read_video_frames_at_indices, sample_uniform_indices
from src.eval.interpretability import (
    compute_per_frame_uv_residuals,
    compute_reference_baseline,
    compute_regional_temporal_curves,
    encode_full_tokens_sequence,
)
from src.eval.matching import compute_loo_calibration, fit_whitening_matrix, max_cosine_score
from src.frontend.uv_extractor import TDDFAV3UVExtractor
from src.models.cupid_encoder import FrozenCupidEncoder
from src.models.temporal_transformer import TemporalTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate spatio-temporal UV interpretability visualizations.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-root", type=str, required=True, help="Local extracted VCF dataset root.")
    parser.add_argument("--splits-file", type=str, required=True, help="Path to identity_splits.json.")
    parser.add_argument("--reference-scores-csv", type=str, default=None, help="Optional scores_cupid_single.csv.")
    parser.add_argument("--subject-id", type=str, default=None, help="Optional test POI subject_id (defaults to first).")
    parser.add_argument("--compression", type=str, default="c23", help="Preferred compression slice (raw/c23/c40).")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save PNGs and MP4.")
    parser.add_argument("--make-video", action="store_true", help="Also render side-by-side 25 FPS MP4 video.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _load_tt(ckpt_path: Path, device: str) -> tuple[TemporalTransformer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    c = ckpt["config"]
    tm = c["temporal_model"]
    m = TemporalTransformer(
        input_dim=192,
        max_seq_len=int(c["sampling"]["window_length"]),
        hidden_dim=int(tm["hidden_dim"]),
        num_layers=int(tm["num_layers"]),
        num_heads=int(tm["num_heads"]),
        contrastive_layers=tm["contrastive_layers"],
    ).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, c


@torch.no_grad()
def _window_z_scores(
    model: TemporalTransformer,
    feats: np.ndarray,
    valid_mask: np.ndarray,
    ref_all: np.ndarray,
    inv_sqrt: np.ndarray,
    mu: float,
    sigma: float,
    win_len: int,
    stride: int,
    device: str,
) -> tuple[list[float], list[float]]:
    """Return ``(window_center_sec, per_window_z_scores)``."""
    windows = generate_windows(len(valid_mask), window_length=win_len, stride=stride, pad_short=True)
    centers, z_vals = [], []
    for start, end in windows:
        fw = feats[start:end]
        mw = valid_mask[start:end]
        if len(fw) < win_len:
            pad = win_len - len(fw)
            fw = np.pad(fw, ((0, pad), (0, 0)), mode="edge")
            mw = np.pad(mw, (0, pad), mode="constant", constant_values=False)
        xt = torch.from_numpy(fw[None].astype(np.float32)).to(device)
        mt = torch.from_numpy(mw[None].astype(np.bool_)).to(device)
        emb = model(xt, valid_mask=mt, apply_masking=False)["embedding"].cpu().numpy()
        raw_s = max_cosine_score(ref_all, emb, use_whitening=True, inv_sqrt_cov=inv_sqrt)
        centers.append(0.5 * (start + end) / 25.0)
        z_vals.append((raw_s - mu) / sigma)
    return centers, z_vals


def _render_side_by_side_video(
    real_frames: list[np.ndarray],
    fake_frames: list[np.ndarray],
    real_uvs: np.ndarray,
    fake_uvs: np.ndarray,
    real_res: np.ndarray,
    fake_res: np.ndarray,
    vmax: float,
    mouth_box_px: tuple[int, int, int, int],
    out_mp4: Path,
    fps: float = 25.0,
) -> None:
    """Write a 25 FPS side-by-side MP4: [Real Frame | Real UV | Real Heatmap] vs [Fake ...]."""
    n_frames = min(len(real_frames), len(fake_frames), len(real_res), len(fake_res))
    tile = 224
    # 2 rows (Real top, Fake bottom) x 3 cols (Frame, UV, Residual Heatmap) = 672 x 448 + 40px header
    w, h = tile * 3, tile * 2 + 44
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    x0, y0, x1, y1 = mouth_box_px

    def _colorize(hm: np.ndarray) -> np.ndarray:
        norm = np.clip(hm / max(vmax, 1e-6), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 255, 255), 1)
        return bgr

    for t in range(n_frames):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(
            canvas,
            f"t = {t / fps:04.2f}s | Top: REAL  Bottom: FAKE  (Cols: Frame | UV Map | UV Residual)",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        for row_idx, (fr, uv, res, label) in enumerate(
            [(real_frames[t], real_uvs[t], real_res[t], "REAL"), (fake_frames[t], fake_uvs[t], fake_res[t], "FAKE")]
        ):
            y_off = 44 + row_idx * tile
            f_bgr = cv2.cvtColor(cv2.resize(fr, (tile, tile)), cv2.COLOR_RGB2BGR)
            u_bgr = cv2.cvtColor(uv, cv2.COLOR_RGB2BGR)
            h_bgr = _colorize(res)
            cv2.putText(f_bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if label == "REAL" else (0, 0, 255), 2)
            canvas[y_off : y_off + tile, 0:tile] = f_bgr
            canvas[y_off : y_off + tile, tile : 2 * tile] = u_bgr
            canvas[y_off : y_off + tile, 2 * tile : 3 * tile] = h_bgr
        writer.write(canvas)
    writer.release()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    samp = cfg["sampling"]
    cupid_cfg = cfg["cupid"]

    manifest = json.loads(Path(args.splits_file).read_text(encoding="utf-8"))
    test_subjects = sorted(manifest.get("test", []))
    subj = args.subject_id or test_subjects[0]
    print(f"Generating spatio-temporal interpretability for held-out test POI: {subj}")

    records = [r for r in index_vcf_dataset(args.data_root) if r.subject_id == subj]
    reals = sorted([r for r in records if not r.is_fake], key=lambda r: r.video_id)
    fakes = sorted([r for r in records if r.is_fake], key=lambda r: r.video_id)

    if args.reference_scores_csv and Path(args.reference_scores_csv).exists():
        test_ids = set(pd.read_csv(args.reference_scores_csv)["video_id"].astype(str).tolist())
        ref_recs = [r for r in reals if r.video_id not in test_ids]
        test_reals = [r for r in reals if r.video_id in test_ids]
        test_fakes = [r for r in fakes if r.video_id in test_ids]
    else:
        ref_recs = reals[:6]
        test_reals = reals[6:]
        test_fakes = fakes

    # Pick 1 real and 1 fake matching preferred compression (and matching resolution if possible)
    real_rec = next((r for r in test_reals if r.compression == args.compression), test_reals[0])
    fake_rec = next(
        (r for r in test_fakes if r.compression == real_rec.compression and r.resolution == real_rec.resolution),
        next((r for r in test_fakes if r.compression == real_rec.compression), test_fakes[0]),
    )
    print(f"  Ref videos: {len(ref_recs)}")
    print(f"  Test REAL : {real_rec.video_id}")
    print(f"  Test FAKE : {fake_rec.video_id}")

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

    # 1. Extract reference tokens (10 uniform frames/ref video for residual centroid + full 25 FPS for TT whitening)
    ref_token_chunks = []
    ref_cls_vids, ref_mouth_vids, ref_masks = [], [], []
    for r in ref_recs:
        frames, _, _ = read_video_frames_at_indices(r.path, target_fps=float(samp["target_fps"]))
        uv_res = uv_extractor.extract_sequence(frames)
        # 10 uniform frames for CUPID residual prototype
        idx10 = sample_uniform_indices(len(uv_res.uv_maps), 10)
        ref_token_chunks.append(encode_full_tokens_sequence(cupid_encoder, uv_res.uv_maps[idx10], device=args.device))
        emb = cupid_encoder.extract_video_embeddings(
            uv_maps_uint8=uv_res.uv_maps,
            valid_mask=uv_res.valid_mask,
            batch_size=int(cupid_cfg["extract_batch_size"]),
            device=args.device,
            return_all_patches=False,
        )
        ref_cls_vids.append(emb["cls_tokens"])
        ref_mouth_vids.append(emb["mouth_tokens"].mean(axis=1))
        ref_masks.append(uv_res.valid_mask)

    ref_tokens = torch.cat(ref_token_chunks, dim=0)
    r_bar, u_ref = compute_reference_baseline(cupid_encoder.external_model, ref_tokens, device=args.device)

    # 2. Extract full 25 FPS sequences & per-frame UV residual heatmaps for Real and Fake test videos
    def _process_test(rec):
        frames, _, _ = read_video_frames_at_indices(rec.path, target_fps=float(samp["target_fps"]))
        uv_res = uv_extractor.extract_sequence(frames)
        toks = encode_full_tokens_sequence(cupid_encoder, uv_res.uv_maps, device=args.device)
        res_maps = compute_per_frame_uv_residuals(
            cupid_encoder.external_model, toks, ref_tokens, r_bar, u_ref, num_ref_anchors=8, device=args.device
        )
        emb = cupid_encoder.extract_video_embeddings(
            uv_maps_uint8=uv_res.uv_maps,
            valid_mask=uv_res.valid_mask,
            batch_size=int(cupid_cfg["extract_batch_size"]),
            device=args.device,
            return_all_patches=False,
        )
        return frames, uv_res.uv_maps, uv_res.valid_mask, res_maps, emb["cls_tokens"], emb["mouth_tokens"].mean(axis=1)

    r_frames, r_uvs, r_mask, r_res, r_cls, r_mouth = _process_test(real_rec)
    f_frames, f_uvs, f_mask, f_res, f_cls, f_mouth = _process_test(fake_rec)

    mouth_rows = tuple(cupid_cfg["mouth_patch_rows"])
    mouth_cols = tuple(cupid_cfg["mouth_patch_cols"])
    r_curves = compute_regional_temporal_curves(r_res, mouth_rows=mouth_rows, mouth_cols=mouth_cols)
    f_curves = compute_regional_temporal_curves(f_res, mouth_rows=mouth_rows, mouth_cols=mouth_cols)

    # 3. Compute per-window Temporal Transformer z-scores (z_cls, z_mouth, z_fusion)
    ckpt_dir = Path(paths["checkpoint_dir"])
    cls_model, cls_cfg = _load_tt(ckpt_dir / "temporal_cls_75f" / "best.pt", args.device)
    mouth_model, _ = _load_tt(ckpt_dir / "temporal_mouth_75f" / "best.pt", args.device)
    win_len = int(cls_cfg["sampling"]["window_length"])
    win_stride = int(cls_cfg["sampling"]["window_stride"])
    eps = float(cfg["evaluation"]["whitening_eps"])

    def _fit_branch_ref(model, feat_list, mask_list):
        ref_desc_list = []
        for f_arr, m_arr in zip(feat_list, mask_list):
            windows = generate_windows(len(m_arr), window_length=win_len, stride=win_stride, pad_short=True)
            bx = np.stack([f_arr[s:e] for s, e in windows]).astype(np.float32)
            bm = np.stack([m_arr[s:e] for s, e in windows]).astype(np.bool_)
            with torch.no_grad():
                d = model(torch.from_numpy(bx).to(args.device), valid_mask=torch.from_numpy(bm).to(args.device), apply_masking=False)["embedding"].cpu().numpy()
            ref_desc_list.append(d)
        ref_all = np.concatenate(ref_desc_list, axis=0)
        inv_sqrt = fit_whitening_matrix(ref_all, eps=eps)
        mu, sigma = compute_loo_calibration(ref_desc_list, use_whitening=True, eps=eps)
        return ref_all, inv_sqrt, mu, sigma

    c_ref_all, c_inv, c_mu, c_sig = _fit_branch_ref(cls_model, ref_cls_vids, ref_masks)
    m_ref_all, m_inv, m_mu, m_sig = _fit_branch_ref(mouth_model, ref_mouth_vids, ref_masks)

    t_win, r_zc = _window_z_scores(cls_model, r_cls, r_mask, c_ref_all, c_inv, c_mu, c_sig, win_len, win_stride, args.device)
    _, r_zm = _window_z_scores(mouth_model, r_mouth, r_mask, m_ref_all, m_inv, m_mu, m_sig, win_len, win_stride, args.device)
    _, f_zc = _window_z_scores(cls_model, f_cls, f_mask, c_ref_all, c_inv, c_mu, c_sig, win_len, win_stride, args.device)
    _, f_zm = _window_z_scores(mouth_model, f_mouth, f_mask, m_ref_all, m_inv, m_mu, m_sig, win_len, win_stride, args.device)
    r_zf = [0.5 * (a + b) for a, b in zip(r_zc, r_zm)]
    f_zf = [0.5 * (a + b) for a, b in zip(f_zc, f_zm)]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Shared colorbar ceiling (99th percentile across both Real and Fake so colors are directly comparable)
    vmax = float(np.percentile(np.concatenate([r_res.ravel(), f_res.ravel()]), 99.0))
    x0, x1 = mouth_cols[0] * 16, (mouth_cols[1] + 1) * 16
    y0, y1 = mouth_rows[0] * 16, (mouth_rows[1] + 1) * 16

    # 4. Figure 1: Filmstrip of 6 consecutive-spaced timestamps (Real vs Fake)
    n_show = 6
    show_idx = np.linspace(10, min(len(r_res), len(f_res)) - 10, num=n_show, dtype=int)
    fig, axes = plt.subplots(4, n_show, figsize=(2.6 * n_show, 10.2), constrained_layout=True)
    row_titles = ["REAL — Frame", "REAL — UV Residual", "FAKE — Frame", "FAKE — UV Residual"]
    im = None
    for col, t in enumerate(show_idx):
        axes[0, col].imshow(cv2.resize(r_frames[t], (224, 224)))
        axes[0, col].set_title(f"t = {t / 25.0:.1f}s", fontsize=10)
        im = axes[1, col].imshow(r_res[t], cmap="inferno", vmin=0.0, vmax=vmax)
        axes[1, col].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="cyan", linewidth=1.2))
        axes[2, col].imshow(cv2.resize(f_frames[t], (224, 224)))
        axes[3, col].imshow(f_res[t], cmap="inferno", vmin=0.0, vmax=vmax)
        axes[3, col].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="cyan", linewidth=1.2))
    for r_i, title in enumerate(row_titles):
        axes[r_i, 0].set_ylabel(title, fontsize=10, fontweight="bold")
        for c_i in range(n_show):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
    if im is not None:
        fig.colorbar(im, ax=axes[[1, 3], :], shrink=0.6, label="Canonical UV Latent Residual |U_t - U_ref|")
    fig.suptitle(f"Spatio-Temporal UV Interpretability — POI {subj[:8]} ({real_rec.compression}, {real_rec.resolution})", fontsize=12, fontweight="bold")
    filmstrip_path = out_dir / f"filmstrip_{subj[:8]}.png"
    fig.savefig(filmstrip_path, dpi=180)
    plt.close(fig)
    print(f"Saved filmstrip: {filmstrip_path}")

    # 5. Figure 2: Continuous Temporal Anomaly Curves + Per-Window Fusion Z-Scores
    t_axis_r = np.arange(len(r_res)) / 25.0
    t_axis_f = np.arange(len(f_res)) / 25.0
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.5, 8.5), sharex=True, constrained_layout=True)

    ax1.plot(t_axis_r, r_curves["full_face"], label="REAL (Full-Face UV Residual)", color="#1f77b4", lw=1.8)
    ax1.plot(t_axis_f, f_curves["full_face"], label="FAKE (Full-Face UV Residual)", color="#d62728", lw=1.8)
    ax1.set_ylabel("Mean UV Residual")
    ax1.set_title("Per-Frame Canonical UV Residual Energy (Higher = Stronger Deviation from POI Reference)")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    ax2.plot(t_axis_r, r_curves["mouth_region"], label="REAL (Mouth-Region UV Residual)", color="#2ca02c", lw=1.8)
    ax2.plot(t_axis_f, f_curves["mouth_region"], label="FAKE (Mouth-Region UV Residual)", color="#ff7f0e", lw=1.8)
    ax2.set_ylabel("Mouth UV Residual")
    ax2.set_title("Per-Frame Mouth-Region UV Residual Energy (rows [8,11], cols [4,9])")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    ax3.plot(t_win, r_zf, "o-", label="REAL — 2-Branch Fusion z-score", color="#1f77b4", lw=2.0)
    ax3.plot(t_win, f_zf, "s-", label="FAKE — 2-Branch Fusion z-score", color="#d62728", lw=2.0)
    ax3.axhline(0.0, color="gray", ls="--", lw=1.0, label="Genuine POI Mean (z = 0)")
    ax3.set_xlabel("Video Time (seconds @ 25 FPS)")
    ax3.set_ylabel("LOO Calibrated z-score")
    ax3.set_title("Per-Window 2-Branch Temporal Transformer Scores (Lower = More Anomalous / Likely Fake)")
    ax3.legend(loc="lower right")
    ax3.grid(alpha=0.3)

    curves_path = out_dir / f"temporal_curves_{subj[:8]}.png"
    fig.savefig(curves_path, dpi=180)
    plt.close(fig)
    print(f"Saved temporal curves: {curves_path}")

    if args.make_video:
        mp4_path = out_dir / f"spatiotemporal_{subj[:8]}.mp4"
        _render_side_by_side_video(r_frames, f_frames, r_uvs, f_uvs, r_res, f_res, vmax, (x0, y0, x1, y1), mp4_path)
        print(f"Saved side-by-side 25 FPS video: {mp4_path}")


if __name__ == "__main__":
    main()
