"""Unified dataset adapters for VCF and DeepSpeak v2 with identity-disjoint splitting."""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


VCF_GEN_TO_MANIPULATION = {
    "targets": "real",
    "deeplivecam": "face_swap",
    "deeplivecam_enhance": "face_swap",
    "simswap_224": "face_swap",
    "simswap_512": "face_swap",
}

DEEPSPEAK_ENGINE_TO_MANIPULATION = {
    "real": "real",
    "facefusion": "face_swap",
    "inswapper": "face_swap",
    "simswap": "face_swap",
    "liveportrait": "reenactment",
    "hellomeme": "reenactment",
    "memo": "reenactment",
    "diff2lip": "lip_sync",
    "latentsync": "lip_sync",
    "wav2lip": "lip_sync",
    "videoretalking": "lip_sync",
}


@dataclass(frozen=True)
class VideoRecord:
    """Normalized metadata record for a single video across datasets."""

    video_id: str
    path: str
    dataset: str
    subject_id: str
    is_fake: bool
    manipulation_type: str
    gen_method: str
    compression: str = "raw"
    resolution: str = "unknown"
    background_type: str = "unknown"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_vcf_subject_parser(video_stem: str) -> str:
    """Extract subject ID from a VCF video filename stem.

    Handles common naming patterns such as ``id001_clip02``, ``subject03-01``,
    or ``personA_swap_personB`` (taking the target subject token).
    """
    # Split on underscore or hyphen and take the first non-empty token
    tokens = [t for t in re.split(r"[_\-]+", video_stem) if t]
    return tokens[0] if tokens else video_stem


def index_vcf_dataset(
    root_dir: str | Path,
    subject_parser: Callable[[str], str] = default_vcf_subject_parser,
    extensions: tuple[str, ...] = (".mp4", ".avi", ".mkv", ".mov"),
) -> list[VideoRecord]:
    """Index ``mirmashel/vcf_dataset`` following its 4-level directory hierarchy:

    ``{compression}/{gen_method}/{resolution}/{background_type}/{video_name}.mp4``
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"VCF dataset root not found: {root}")

    records: list[VideoRecord] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue

        rel_parts = path.relative_to(root).parts
        # Strip optional archive wrapper folders such as 'vcf' or 'mp4'
        # (e.g. vcf/c23/deeplivecam/1080x1920/mp4/th/<video>.mp4)
        dir_parts = tuple(
            p for p in rel_parts[:-1] if p.lower() not in {"vcf", "vcf_dataset", "mp4"}
        )
        if len(dir_parts) >= 4:
            compression, gen_method, resolution, background_type = dir_parts[-4:]
        else:
            padded = ("unknown",) * max(0, 4 - len(dir_parts)) + dir_parts
            compression, gen_method, resolution, background_type = padded[-4:]

        gen_lower = gen_method.lower()
        is_fake = gen_lower != "targets"
        manipulation_type = VCF_GEN_TO_MANIPULATION.get(
            gen_lower, "real" if not is_fake else "face_swap"
        )
        subject_id = subject_parser(path.stem)
        video_id = "__".join(rel_parts[:-1] + (path.stem,))

        records.append(
            VideoRecord(
                video_id=video_id,
                path=str(path),
                dataset="vcf_dataset",
                subject_id=subject_id,
                is_fake=is_fake,
                manipulation_type=manipulation_type,
                gen_method=gen_method,
                compression=compression,
                resolution=resolution,
                background_type=background_type,
            )
        )

    return records


def _infer_deepspeak_manipulation(row: dict[str, Any], is_fake: bool) -> tuple[str, str]:
    if not is_fake:
        return "real", "real"
    for key in ("engine", "method", "gen_method", "manipulation", "generator"):
        val = str(row.get(key, "")).strip().lower()
        if val:
            for engine_name, category in DEEPSPEAK_ENGINE_TO_MANIPULATION.items():
                if engine_name in val:
                    return category, val
            return "unknown_fake", val
    return "unknown_fake", "unknown"


def index_deepspeak_v2(
    root_dir: str | Path,
    metadata_file: str | Path | None = None,
) -> list[VideoRecord]:
    """Index ``faridlab/deepspeak_v2`` from a local Hugging Face export or metadata file.

    Supports CSV or JSONL metadata containing ``video-file`` (or ``video_file``/``path``),
    ``type`` (``"real"`` or ``"fake"``), and identity fields (``identity``, ``subject_id``,
    or ``speaker_id``).
    """
    root = Path(root_dir)
    if metadata_file is None:
        for candidate in ("metadata.csv", "metadata.jsonl", "annotations.csv", "annotations.jsonl"):
            if (root / candidate).exists():
                metadata_file = root / candidate
                break

    if metadata_file is None or not Path(metadata_file).exists():
        raise FileNotFoundError(
            f"DeepSpeak v2 metadata file not found under {root}. "
            "Pass metadata_file explicitly or export HF metadata to metadata.csv / metadata.jsonl."
        )

    meta_path = Path(metadata_file)
    rows: list[dict[str, Any]] = []
    if meta_path.suffix.lower() == ".jsonl":
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    elif meta_path.suffix.lower() == ".json":
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            rows = data if isinstance(data, list) else data.get("records", [])
    else:
        with open(meta_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    records: list[VideoRecord] = []
    for idx, row in enumerate(rows):
        rel_video = (
            row.get("video-file")
            or row.get("video_file")
            or row.get("path")
            or row.get("file")
        )
        if not rel_video:
            continue

        video_path = Path(rel_video)
        if not video_path.is_absolute():
            video_path = root / video_path

        label_str = str(row.get("type", row.get("label", "real"))).strip().lower()
        is_fake = label_str in {"fake", "1", "true", "manipulated"}

        subject_id = str(
            row.get("identity")
            or row.get("subject_id")
            or row.get("target_id")
            or row.get("speaker_id")
            or video_path.parent.name
        )
        manipulation_type, gen_method = _infer_deepspeak_manipulation(row, is_fake)
        video_id = f"deepspeak_{idx:06d}_{video_path.stem}"

        records.append(
            VideoRecord(
                video_id=video_id,
                path=str(video_path),
                dataset="deepspeak_v2",
                subject_id=subject_id,
                is_fake=is_fake,
                manipulation_type=manipulation_type,
                gen_method=gen_method,
                compression=str(row.get("compression", "raw")),
                resolution=str(row.get("resolution", "1280x720")),
                background_type=str(row.get("background_type", "webcam")),
                extra={k: v for k, v in row.items() if k not in {"video-file", "video_file"}},
            )
        )

    return records


def index_dftimit_dataset(root: str | Path) -> list[VideoRecord]:
    """Index prepared DeepfakeTIMIT + VidTIMIT videos (HQ or LQ crf40 tier).

    Expected layout produced by ``scripts/prepare_dftimit.py``::

        <root>/
          real/<subject_id>/<sentence>.mp4
          fake_lq/<subject_id>/<video>.{avi,mp4}
          fake_hq/<subject_id>/<video>.{avi,mp4}
    """
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"DF-TIMIT root does not exist: {root_path}")

    tier = "lq_c40" if "lq" in root_path.name.lower() else "hq"
    cat_map = {
        "real": (False, "real", "vidtimit_real"),
        "fake_lq": (True, "face_swap", "dftimit_64x64"),
        "fake_hq": (True, "face_swap", "dftimit_128x128"),
    }

    records: list[VideoRecord] = []
    for cat_dir_name, (is_fake, manip_type, gen_method) in cat_map.items():
        cat_dir = root_path / cat_dir_name
        if not cat_dir.exists():
            continue
        video_files = sorted(
            p for p in cat_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        )
        for vp in video_files:
            subject_id = vp.parent.name
            video_id = f"{tier}__{cat_dir_name}__{subject_id}__{vp.stem}"
            records.append(
                VideoRecord(
                    video_id=video_id,
                    path=str(vp),
                    dataset="dftimit",
                    subject_id=subject_id,
                    is_fake=is_fake,
                    manipulation_type=manip_type,
                    gen_method=gen_method,
                    compression=tier,
                    resolution="512x384",
                    background_type="studio",
                )
            )
    return records


def split_by_identity(
    records: list[VideoRecord],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[VideoRecord]]:
    """Split records into identity-disjoint ``train`` / ``val`` / ``test`` partitions.

    Ensures zero POI identity overlap across splits (POI-agnostic protocol).
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0):
        raise ValueError("Invalid split ratios.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0.")

    subjects = sorted({r.subject_id for r in records})
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n_total = len(subjects)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(0, int(round(n_total * val_ratio)))
    if n_train + n_val >= n_total and n_total >= 2:
        n_val = max(0, n_total - n_train - 1)

    train_ids = set(subjects[:n_train])
    val_ids = set(subjects[n_train : n_train + n_val])

    splits: dict[str, list[VideoRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        if rec.subject_id in train_ids:
            splits["train"].append(rec)
        elif rec.subject_id in val_ids:
            splits["val"].append(rec)
        else:
            splits["test"].append(rec)

    return splits
