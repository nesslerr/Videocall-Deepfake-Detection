"""Configuration loading and deep-merging utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(
    config_path: str | Path = "configs/default.yaml",
    override_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a base YAML config and optionally apply an ablation override YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    if override_path is not None:
        with open(override_path, "r", encoding="utf-8") as f:
            override: dict[str, Any] = yaml.safe_load(f) or {}
        cfg = deep_merge(cfg, override)

    return cfg
