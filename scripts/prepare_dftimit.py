"""Prepare DeepfakeTIMIT (fake) + VidTIMIT (real) on fast local SSD in HQ and LQ (H.264 crf40).

Matches the exact CUPID & MOTIF evaluation protocol for DF-TIMIT:
- HQ: original VidTIMIT spoken sentences (encoded lossless/crf18 at 25 FPS from JPEG frames)
      + original DeepfakeTIMIT lower_quality (64x64) and higher_quality (128x128) videos.
- LQ: H.264 re-encoded at crf40 (simulating low-bitrate video conferencing).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare DF-TIMIT HQ and LQ (crf40) dataset folders.")
    parser.add_argument("--deepfaketimit-archive", type=str, required=True, help="Path to DeepfakeTIMIT.tar.gz.")
    parser.add_argument("--vidtimit-dir", type=str, required=True, help="Directory with VidTIMIT <subject>.zip files.")
    parser.add_argument("--output-root", type=str, default="/content/data/dftimit", help="Target local SSD root.")
    parser.add_argument("--create-lq", action="store_true", help="Also generate H.264 crf40 LQ copies.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel ffmpeg workers.")
    return parser.parse_args()


def _run_ffmpeg(cmd: list[str]) -> None:
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr[-500:]}")


def _encode_jpg_folder_to_mp4(frame_dir: Path, dst_mp4: Path, fps: int = 25) -> None:
    if dst_mp4.exists() and dst_mp4.stat().st_size > 0:
        return
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    # VidTIMIT frames are numbered 001, 002, ... (with or without .jpg extension)
    frames = sorted(
        p for p in frame_dir.iterdir()
        if p.is_file() and (p.suffix.lower() in {".jpg", ".jpeg", ".png"} or p.name.isdigit())
    )
    if not frames:
        return
    list_file = dst_mp4.with_suffix(".txt")
    dur = 1.0 / fps
    lines = [f"file '{f.resolve()}'\nduration {dur:.6f}\n" for f in frames]
    # ffmpeg concat demuxer requires repeating the last frame entry
    lines.append(f"file '{frames[-1].resolve()}'\n")
    list_file.write_text("".join(lines), encoding="utf-8")
    tmp_mp4 = dst_mp4.with_suffix(".tmp.mp4")
    try:
        _run_ffmpeg(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-r", str(fps),
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                "-pix_fmt", "yuv420p", "-an", str(tmp_mp4),
            ]
        )
        tmp_mp4.replace(dst_mp4)
    finally:
        if list_file.exists():
            list_file.unlink()
        if tmp_mp4.exists():
            tmp_mp4.unlink()


def _transcode_crf40(src_video: Path, dst_mp4: Path) -> None:
    if dst_mp4.exists() and dst_mp4.stat().st_size > 0:
        return
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = dst_mp4.with_suffix(".tmp.mp4")
    try:
        _run_ffmpeg(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_video),
                "-c:v", "libx264", "-crf", "40", "-preset", "fast",
                "-pix_fmt", "yuv420p", "-an", str(tmp_mp4),
            ]
        )
        tmp_mp4.replace(dst_mp4)
    finally:
        if tmp_mp4.exists():
            tmp_mp4.unlink()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_root)
    raw_fake_dir = out_root / "_raw_fake"
    raw_real_dir = out_root / "_raw_real"
    hq_root = out_root / "hq"
    lq_root = out_root / "lq"

    # 1. Extract DeepfakeTIMIT.tar.gz
    if not raw_fake_dir.exists():
        print(f"Extracting {args.deepfaketimit_archive} -> {raw_fake_dir} ...")
        raw_fake_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.deepfaketimit_archive, "r:*") as tf:
            tf.extractall(raw_fake_dir)

    # Discover lower_quality and higher_quality fake videos & the 32 subject IDs
    subjects: set[str] = set()
    fake_count = 0
    for vp in sorted(raw_fake_dir.rglob("*")):
        if not vp.is_file() or vp.suffix.lower() not in {".avi", ".mp4"}:
            continue
        parts_lower = [p.lower() for p in vp.parts]
        if "lower_quality" in parts_lower:
            cat = "fake_lq"
        elif "higher_quality" in parts_lower:
            cat = "fake_hq"
        else:
            continue
        subj = vp.parent.name
        subjects.add(subj)
        dst = hq_root / cat / subj / vp.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(vp, dst)
        fake_count += 1

    print(f"Prepared {fake_count} HQ fake videos across {len(subjects)} DF-TIMIT subjects.")
    if not subjects:
        raise RuntimeError(f"No lower_quality/higher_quality fake videos found inside {raw_fake_dir}")

    # 2. Unzip only the 32 matching VidTIMIT subjects and encode spoken sentences -> 25 FPS mp4
    vidtimit_dir = Path(args.vidtimit_dir)
    real_jobs: list[tuple[Path, Path]] = []
    for subj in sorted(subjects):
        zpath = vidtimit_dir / f"{subj}.zip"
        if not zpath.exists():
            print(f"[WARN] Missing VidTIMIT archive for subject {subj}: {zpath}")
            continue
        subj_extract = raw_real_dir / subj
        if not subj_extract.exists():
            subj_extract.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(subj_extract)

        # Locate the `video/` folder inside extracted subject dir
        video_dirs = list(subj_extract.rglob("video"))
        if not video_dirs:
            print(f"[WARN] No 'video' directory found for subject {subj} under {subj_extract}")
            continue
        vdir = video_dirs[0]
        for sent_dir in sorted(vdir.iterdir()):
            if not sent_dir.is_dir():
                continue
            # Skip head-rotation calibration folders (head, head2, head3); keep spoken sentences
            if sent_dir.name.lower().startswith("head"):
                continue
            dst_mp4 = hq_root / "real" / subj / f"{sent_dir.name}.mp4"
            real_jobs.append((sent_dir, dst_mp4))

    print(f"Encoding {len(real_jobs)} VidTIMIT real spoken-sentence sequences to 25 FPS MP4 (HQ)...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_encode_jpg_folder_to_mp4, s, d, 25) for s, d in real_jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="VidTIMIT -> HQ MP4"):
            f.result()

    # 3. Optionally generate H.264 crf40 LQ copies for all HQ real + fake videos
    if args.create_lq:
        lq_jobs: list[tuple[Path, Path]] = []
        for cat in ("real", "fake_lq", "fake_hq"):
            cat_dir = hq_root / cat
            if not cat_dir.exists():
                continue
            for vp in sorted(cat_dir.rglob("*")):
                if vp.is_file() and vp.suffix.lower() in {".mp4", ".avi"}:
                    rel = vp.relative_to(hq_root).with_suffix(".mp4")
                    lq_jobs.append((vp, lq_root / rel))

        print(f"Transcoding {len(lq_jobs)} videos to LQ (H.264 crf40)...")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_transcode_crf40, s, d) for s, d in lq_jobs]
            for f in tqdm(as_completed(futs), total=len(futs), desc="HQ -> LQ (crf40)"):
                f.result()

    print(f"Done! HQ root: {hq_root}" + (f" | LQ root: {lq_root}" if args.create_lq else ""))


if __name__ == "__main__":
    main()
