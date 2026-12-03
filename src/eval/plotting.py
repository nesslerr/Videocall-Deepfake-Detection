"""Visualization helpers for stratified conferencing metrics and ablation comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_stratified_bars(
    stratified_df: pd.DataFrame,
    axis: str,
    metric: str = "AUC_poi",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a bar chart of ``metric`` across slices of a given conferencing ``axis``."""
    sub = stratified_df[stratified_df["axis"] == axis].copy()
    fig, ax = plt.subplots(figsize=(7, 4))
    if not sub.empty:
        ax.bar(sub["slice"].astype(str), sub[metric], color="#2b6cb0", edgecolor="#1a365d")
        for idx, val in enumerate(sub[metric]):
            if pd.notna(val):
                ax.text(idx, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel(f"{metric} (%)")
    ax.set_xlabel(axis.replace("_", " ").title())
    ax.set_title(title or f"{metric} by {axis.replace('_', ' ').title()}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
