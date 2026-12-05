"""Stage 3 CLI: Real-only Temporal Transformer training on cached CUPID UV embeddings."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.cache_dataset import (
    CachedWindowDataset,
    IdentityBalancedBatchSampler,
    load_video_cache,
)
from src.models.losses import MultiLayerNTXentLoss
from src.models.temporal_transformer import TemporalTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train real-only Temporal Transformer on cached CUPID embeddings.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--override", type=str, default=None, help="Optional ablation override YAML.")
    parser.add_argument("--cache-dir", type=str, required=True, help="Directory with cached .npz videos.")
    parser.add_argument("--save-dir", type=str, default=None, help="Checkpoint output directory.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _split_cache_paths_by_identity(
    cache_dir: Path,
    cache_paths: list[Path],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Split real-only cached videos into identity-disjoint train/val sets.

    If ``identity_splits.json`` exists in ``cache_dir``, uses its exact ``train`` and ``val``
    subject lists so held-out ``test`` subjects are strictly excluded from training.
    """
    import random

    manifest_path = cache_dir / "identity_splits.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_subjs = set(manifest.get("train", []))
        val_subjs = set(manifest.get("val", []))
        train_paths, val_paths = [], []
        for p in cache_paths:
            meta = load_video_cache(p)["metadata"]
            if bool(meta.get("is_fake", False)):
                continue
            subj = str(meta.get("subject_id", "unknown"))
            if subj in train_subjs:
                train_paths.append(p)
            elif subj in val_subjs:
                val_paths.append(p)
        return train_paths, val_paths

    subj_to_paths: dict[str, list[Path]] = {}
    for p in cache_paths:
        meta = load_video_cache(p)["metadata"]
        if bool(meta.get("is_fake", False)):
            continue
        subj = str(meta.get("subject_id", "unknown"))
        subj_to_paths.setdefault(subj, []).append(p)

    subjects = sorted(subj_to_paths.keys())
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_ratio))) if len(subjects) >= 4 else 0
    val_subjs = set(subjects[:n_val])

    train_paths, val_paths = [], []
    for subj, plist in subj_to_paths.items():
        if subj in val_subjs:
            val_paths.extend(plist)
        else:
            train_paths.extend(plist)
    return train_paths, val_paths


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.override)
    torch.manual_seed(int(cfg["seed"]))

    exp_name = cfg.get("experiment_name", f"temporal_{cfg['temporal_model']['input_mode']}_{cfg['sampling']['window_length']}f")
    save_dir = Path(args.save_dir or (Path(cfg["paths"]["checkpoint_dir"]) / exp_name))
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    cache_paths = sorted(Path(args.cache_dir).glob("*.npz"))
    if not cache_paths:
        raise FileNotFoundError(f"No .npz cache files found in {args.cache_dir}")

    train_paths, val_paths = _split_cache_paths_by_identity(Path(args.cache_dir), cache_paths, seed=int(cfg["seed"]))
    samp = cfg["sampling"]
    tm_cfg = cfg["temporal_model"]
    tr_cfg = cfg["training"]

    train_ds = CachedWindowDataset(
        cache_paths=train_paths,
        window_length=int(samp["window_length"]),
        stride=int(samp["window_stride"]),
        input_mode=str(tm_cfg["input_mode"]),
        min_valid_ratio=float(samp["min_valid_frame_ratio"]),
        real_only=True,
    )
    if len(train_ds) == 0:
        raise RuntimeError("No valid real training windows found. Check cache_dir and window_length.")

    sample_item = train_ds[0]
    input_dim = int(sample_item["features"].shape[-1])

    sampler = IdentityBalancedBatchSampler(
        dataset=train_ds,
        num_identities=int(tr_cfg["num_identities_per_batch"]),
        videos_per_identity=int(tr_cfg["videos_per_identity"]),
        windows_per_video=int(tr_cfg["windows_per_video"]),
        seed=int(cfg["seed"]),
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=int(tr_cfg["num_workers"]),
        pin_memory=(args.device != "cpu"),
    )

    val_loader = None
    val_sampler = None
    if val_paths:
        val_ds = CachedWindowDataset(
            cache_paths=val_paths,
            window_length=int(samp["window_length"]),
            stride=int(samp["window_stride"]),
            input_mode=str(tm_cfg["input_mode"]),
            min_valid_ratio=float(samp["min_valid_frame_ratio"]),
            real_only=True,
        )
        if len(val_ds) > 0:
            val_sampler = IdentityBalancedBatchSampler(
                dataset=val_ds,
                num_identities=int(tr_cfg["num_identities_per_batch"]),
                videos_per_identity=int(tr_cfg["videos_per_identity"]),
                windows_per_video=int(tr_cfg["windows_per_video"]),
                seed=int(cfg["seed"]) + 1000,
            )
            if len(val_sampler) > 0:
                val_loader = DataLoader(
                    val_ds,
                    batch_sampler=val_sampler,
                    num_workers=int(tr_cfg["num_workers"]),
                    pin_memory=(args.device != "cpu"),
                )
            else:
                val_sampler = None
                val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)

    model = TemporalTransformer(
        input_dim=input_dim,
        max_seq_len=int(samp["window_length"]),
        hidden_dim=int(tm_cfg["hidden_dim"]),
        num_layers=int(tm_cfg["num_layers"]),
        num_heads=int(tm_cfg["num_heads"]),
        mlp_ratio=float(tm_cfg["mlp_ratio"]),
        dropout=float(tm_cfg["dropout"]),
        contrastive_layers=tm_cfg["contrastive_layers"],
        temporal_mask_ratio=float(tm_cfg["temporal_mask_ratio"]),
        temporal_mask_span=int(tm_cfg["temporal_mask_span"]),
    ).to(args.device)

    criterion = MultiLayerNTXentLoss(
        temperature=float(tr_cfg["nt_xent_temperature"]),
        miner_epsilon=float(tr_cfg["ms_miner_epsilon"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        betas=tuple(tr_cfg["betas"]),
    )

    max_epochs = int(tr_cfg["max_epochs"])
    warmup_epochs = int(tr_cfg["warmup_epochs"])

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    precision = str(tr_cfg.get("precision", "fp32")).lower()
    if args.device.startswith("cuda") and precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("[train_temporal] GPU does not support bf16; falling back to fp16.")
        precision = "fp16"
    use_amp = args.device.startswith("cuda") and precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and precision == "fp16"))

    print(
        f"[{exp_name}] device={args.device}, precision={precision}, "
        f"train_videos={len(train_paths)} ({len(train_ds)} windows, {len(sampler)} batches/ep), "
        f"val_videos={len(val_paths)} ({len(val_ds) if val_paths else 0} windows)"
    )

    best_val_loss = float("inf")
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(max_epochs):
        sampler.set_epoch(epoch)
        model.train()
        train_loss_sum = 0.0
        steps = 0

        for batch in train_loader:
            feats = batch["features"].to(args.device, non_blocking=True)
            vmask = batch["valid_mask"].to(args.device, non_blocking=True)
            labels = batch["subject_label"].to(args.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(feats, valid_mask=vmask, apply_masking=True)
                loss, _ = criterion(out["layer_embeddings"], labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.detach().item())
            steps += 1

        scheduler.step()
        train_loss = train_loss_sum / max(1, steps)

        val_loss = train_loss
        if val_loader is not None:
            if val_sampler is not None:
                val_sampler.set_epoch(0)
            model.eval()
            val_sum = 0.0
            val_steps = 0
            with torch.no_grad():
                for batch in val_loader:
                    feats = batch["features"].to(args.device, non_blocking=True)
                    vmask = batch["valid_mask"].to(args.device, non_blocking=True)
                    labels = batch["subject_label"].to(args.device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        out = model(feats, valid_mask=vmask, apply_masking=False)
                        loss, _ = criterion(out["layer_embeddings"], labels)
                    val_sum += float(loss.item())
                    val_steps += 1
            val_loss = val_sum / max(1, val_steps)

        rec = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"]}
        history.append(rec)
        print(f"Epoch {epoch + 1:03d}/{max_epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "config": cfg, "epoch": epoch + 1}, save_dir / "best.pt")
        else:
            patience_counter += 1
            if patience_counter >= int(tr_cfg["early_stopping_patience"]):
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    with open(save_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved best checkpoint and logs to {save_dir}")


if __name__ == "__main__":
    main()
