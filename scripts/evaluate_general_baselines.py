"""Evaluate general (non-POI) video deepfake detectors on exact held-out VCF / DF-TIMIT test splits.

Supported general baselines (zero POI enrollment; supervised on FaceForensics++):
  1. ``efficientnet_ffpp`` — Spatial/frame-based EfficientNet-B0 trained on FF++ c23
     (``Xicor9/efficientnet-b0-ffpp-c23``, 10 uniform frames/video, mean P(real)).
  2. ``lipforensics`` — Spatio-temporal LipForensics (CVPR 2021, ``ahaliassos/LipForensics``
     with official ``lipforensics_ff.pth`` on 25-frame grayscale mouth crops, mean P(real)).

All scores follow the project convention: **higher score = more likely real** (matching
``src.eval.metrics.evaluate_stratified``). Fully resumable via JSONL logging.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm

from src.data.datasets import VideoRecord, index_dftimit_dataset, index_vcf_dataset
from src.data.sampling import read_video_frames_at_indices, sample_uniform_indices
from src.eval.metrics import evaluate_stratified
from src.eval.plotting import plot_stratified_bars

EFFNET_URL = "https://huggingface.co/Xicor9/efficientnet-b0-ffpp-c23/resolve/main/efficientnet_b0_ffpp_c23.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate general (non-POI) deepfake baselines.")
    parser.add_argument("--model", type=str, choices=["efficientnet_ffpp", "lipforensics"], required=True)
    parser.add_argument("--dataset", type=str, choices=["vcf", "dftimit"], default="vcf")
    parser.add_argument("--data-root", type=str, required=True, help="Local extracted dataset root.")
    parser.add_argument(
        "--reference-scores-csv",
        type=str,
        required=True,
        help="Stage 4 scores_cupid_single.csv to evaluate on the exact same test video IDs.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for CSVs and plots.")
    parser.add_argument(
        "--lipforensics-repo",
        type=str,
        default="/content/external/LipForensics",
        help="Path to cloned ahaliassos/LipForensics repo.",
    )
    parser.add_argument(
        "--lipforensics-weights",
        type=str,
        default=None,
        help="Path to lipforensics_ff.pth (auto-downloaded from HF ADPer/verity-weights if omitted).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSONL log.")
    parser.add_argument("--max-videos", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


class _FaceAndMouthCropper:
    """Fast GPU face + 5-landmark detector (MTCNN from facenet-pytorch) with center-crop fallback.

    Runs MTCNN on a downscaled copy (max side <= 360 px) and rescales boxes/landmarks
    back to full resolution for ~20-100x faster detection on 1080x1920 videos.
    """

    def __init__(self, device: str = "cuda", det_max_side: int = 360) -> None:
        from facenet_pytorch import MTCNN  # type: ignore[import-not-found]

        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=device, post_process=False)
        self.det_max_side = det_max_side

    def _detect_scaled(self, frame_rgb: np.ndarray, landmarks: bool = False):
        h, w = frame_rgb.shape[:2]
        scale = min(1.0, float(self.det_max_side) / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(frame_rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            small = frame_rgb

        if landmarks:
            boxes, probs, lms = self.mtcnn.detect(small, landmarks=True)
            if scale < 1.0:
                if boxes is not None:
                    boxes = boxes / scale
                if lms is not None:
                    lms = lms / scale
            return boxes, probs, lms

        boxes, probs = self.mtcnn.detect(small, landmarks=False)
        if scale < 1.0 and boxes is not None:
            boxes = boxes / scale
        return boxes, probs

    def crop_face_rgb(self, frame_rgb: np.ndarray, size: int = 224, margin: float = 0.25) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        boxes, _ = self._detect_scaled(frame_rgb, landmarks=False)
        if boxes is not None and len(boxes) > 0 and boxes[0] is not None:
            x1, y1, x2, y2 = boxes[0]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            side = max(bw, bh) * (1.0 + margin)
            xa = max(0, int(round(cx - side / 2)))
            ya = max(0, int(round(cy - side / 2)))
            xb = min(w, int(round(cx + side / 2)))
            yb = min(h, int(round(cy + side / 2)))
            if xb > xa + 8 and yb > ya + 8:
                return cv2.resize(frame_rgb[ya:yb, xa:xb], (size, size), interpolation=cv2.INTER_LINEAR)
        # Fallback: center square crop
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        return cv2.resize(frame_rgb[y0 : y0 + s, x0 : x0 + s], (size, size), interpolation=cv2.INTER_LINEAR)

    def crop_mouth_gray_sequence(self, frames_rgb: list[np.ndarray], size: int = 88) -> np.ndarray:
        """Extract temporally smooth 88x88 grayscale mouth crops using MTCNN 5-point landmarks."""
        crops: list[np.ndarray] = []
        last_box: tuple[int, int, int, int] | None = None

        # Run fast downscaled landmark detection every 5th frame (5 Hz) for speed & stability
        for idx, fr in enumerate(frames_rgb):
            h, w = fr.shape[:2]
            if idx % 5 == 0 or last_box is None:
                boxes, _, landmarks = self._detect_scaled(fr, landmarks=True)
                if (
                    boxes is not None
                    and landmarks is not None
                    and len(boxes) > 0
                    and boxes[0] is not None
                    and landmarks[0] is not None
                ):
                    lm = landmarks[0]  # (5, 2): left_eye, right_eye, nose, left_mouth, right_mouth
                    mc_x = 0.5 * (lm[3, 0] + lm[4, 0])
                    mc_y = 0.5 * (lm[3, 1] + lm[4, 1])
                    eye_dist = float(np.linalg.norm(lm[1] - lm[0]))
                    mouth_w = float(np.linalg.norm(lm[4] - lm[3]))
                    side = max(eye_dist * 1.15, mouth_w * 1.9, 32.0)
                    xa = max(0, int(round(mc_x - side / 2)))
                    ya = max(0, int(round(mc_y - side / 2)))
                    xb = min(w, int(round(mc_x + side / 2)))
                    yb = min(h, int(round(mc_y + side / 2)))
                    if xb > xa + 8 and yb > ya + 8:
                        last_box = (xa, ya, xb, yb)

            if last_box is not None:
                xa, ya, xb, yb = last_box
                roi = fr[ya:yb, xa:xb]
            else:
                s = min(h, w) // 3
                cx, cy = w // 2, int(h * 0.62)
                roi = fr[max(0, cy - s // 2) : min(h, cy + s // 2), max(0, cx - s // 2) : min(w, cx + s // 2)]

            gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
            crops.append(cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR))

        return np.stack(crops, axis=0)  # (T, 88, 88) uint8


class EfficientNetFFPPEvaluator:
    """Spatial general detector: EfficientNet-B0 trained on FaceForensics++ c23."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        state_dict = torch.hub.load_state_dict_from_url(EFFNET_URL, map_location=device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model.load_state_dict(state_dict, strict=True)
        self.model = model.to(device).eval()
        self.tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.no_grad()
    def score_video(self, video_path: str, cropper: _FaceAndMouthCropper, num_frames: int = 10) -> float:
        cap = cv2.VideoCapture(video_path)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idxs = sample_uniform_indices(max(1, n_total), num_frames)
        tensors = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                face = cropper.crop_face_rgb(rgb, size=224)
                tensors.append(self.tf(face))
        cap.release()
        if not tensors:
            return float("nan")
        batch = torch.stack(tensors, dim=0).to(self.device)
        logits = self.model(batch)
        probs = torch.softmax(logits, dim=-1)
        # Class 0 = Real, Class 1 = Fake -> return mean P(real) (higher = real)
        return float(probs[:, 0].mean().item())


class LipForensicsEvaluator:
    """Spatio-temporal general detector: LipForensics (CVPR 2021, trained on FF++)."""

    def __init__(self, repo_dir: str, weights_path: str | None, device: str = "cuda") -> None:
        self.device = device
        repo = Path(repo_dir)
        if not repo.exists():
            raise FileNotFoundError(f"LipForensics repo not found at {repo}. Clone ahaliassos/LipForensics first.")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        if weights_path is None or not Path(weights_path).exists():
            from huggingface_hub import hf_hub_download

            weights_path = hf_hub_download(
                repo_id="ADPer/verity-weights",
                filename="lipforensics/lipforensics_ff.pth",
            )
            print(f"[LipForensics] Downloaded official checkpoint: {weights_path}")

        from models.spatiotemporal_net import get_model  # type: ignore[import-not-found]

        # LipForensics' get_model() loads './models/configs/lrw_resnet18_mstcn.json' relative to CWD
        # and passes `device` to `storage.cuda(device)` which requires int (0) in PyTorch 2.6+
        prev_cwd = os.getcwd()
        try:
            os.chdir(repo)
            gpu_idx = 0 if device.startswith("cuda") else None
            self.model = get_model(weights_forgery_path=str(weights_path), device=gpu_idx).to(device).eval()
        finally:
            os.chdir(prev_cwd)

    @torch.no_grad()
    def score_video(self, video_path: str, cropper: _FaceAndMouthCropper, clip_len: int = 25) -> float:
        frames_rgb, _, _ = read_video_frames_at_indices(video_path, target_fps=25.0)
        if not frames_rgb:
            return float("nan")
        mouth_seq = cropper.crop_mouth_gray_sequence(frames_rgb, size=88)  # (T, 88, 88)
        t_len = mouth_seq.shape[0]
        if t_len < clip_len:
            pad = np.repeat(mouth_seq[-1:], clip_len - t_len, axis=0)
            mouth_seq = np.concatenate([mouth_seq, pad], axis=0)
            t_len = clip_len

        # Split into non-overlapping 25-frame clips (matching LipForensics evaluate.py)
        clips = []
        for start in range(0, t_len - clip_len + 1, clip_len):
            clip = mouth_seq[start : start + clip_len].astype(np.float32) / 255.0
            clip = (clip - 0.421) / 0.165
            clips.append(clip[None, ...])  # (1, 25, 88, 88)

        batch = torch.from_numpy(np.stack(clips, axis=0)).to(self.device)  # (N_clips, 1, 25, 88, 88)
        lengths = [clip_len] * batch.shape[0]
        logits = self.model(batch, lengths=lengths).squeeze(-1)
        prob_fake = torch.sigmoid(logits).mean().item()
        # Return P(real) = 1 - P(fake) so higher = more likely real
        return float(1.0 - prob_fake)


def main() -> None:
    args = parse_args()
    records = index_dftimit_dataset(args.data_root) if args.dataset == "dftimit" else index_vcf_dataset(args.data_root)

    df_ref = pd.read_csv(args.reference_scores_csv)
    target_ids = set(df_ref["video_id"].astype(str).tolist())
    test_records: list[VideoRecord] = [r for r in records if r.video_id in target_ids]
    print(f"[{args.model}] Matched {len(test_records)} / {len(target_ids)} exact test videos from {args.reference_scores_csv}.")
    if args.max_videos is not None:
        test_records = test_records[: args.max_videos]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"scores_{args.model}.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "video_id" in row and np.isfinite(row.get("score", float("nan"))):
                completed[str(row["video_id"])] = row
        print(f"[--resume] Loaded {len(completed)} already-scored videos from {jsonl_path}")

    cropper = _FaceAndMouthCropper(device=args.device)
    if args.model == "efficientnet_ffpp":
        evaluator: Any = EfficientNetFFPPEvaluator(device=args.device)
    else:
        evaluator = LipForensicsEvaluator(
            repo_dir=args.lipforensics_repo,
            weights_path=args.lipforensics_weights,
            device=args.device,
        )

    failed = 0
    pending = [r for r in test_records if r.video_id not in completed]
    with open(jsonl_path, "a", encoding="utf-8") as log_f:
        for rec in tqdm(pending, desc=f"Eval {args.model}"):
            try:
                score = evaluator.score_video(rec.path, cropper)
                if not np.isfinite(score):
                    failed += 1
                    continue
                row = {
                    "video_id": rec.video_id,
                    "subject_id": rec.subject_id,
                    "is_fake": bool(rec.is_fake),
                    "score": score,
                    "compression": rec.compression,
                    "resolution": rec.resolution,
                    "background_type": rec.background_type,
                    "manipulation_type": rec.manipulation_type,
                }
                completed[rec.video_id] = row
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
            except Exception as exc:
                failed += 1
                print(f"[WARN] {args.model} failed on {rec.video_id}: {type(exc).__name__}: {exc}")

    df_all = pd.DataFrame(list(completed.values()))
    if df_all.empty:
        raise RuntimeError(f"No scores produced for {args.model}.")

    df_all.to_csv(out_dir / f"scores_{args.model}.csv", index=False)
    strat = evaluate_stratified(df_all)
    strat.to_csv(out_dir / f"metrics_{args.model}.csv", index=False)
    print(f"\n=== {args.model} ({args.dataset}) ===")
    print(strat[["axis", "slice", "AUC_poi", "BA_poi", "AUC", "BA", "num_videos"]].to_string(index=False))

    for axis in ("compression", "resolution", "background_type", "manipulation_type"):
        if (strat["axis"] == axis).any():
            plot_stratified_bars(
                strat,
                axis=axis,
                metric="AUC_poi",
                save_path=out_dir / f"{args.model}_auc_poi_by_{axis}.png",
            )

    print(f"\nDone. scored={len(df_all)}/{len(test_records)}, failed={failed}.")


if __name__ == "__main__":
    main()
