"""Dataset indexing, timestamp-aware sampling, and cached embedding loaders."""

from .datasets import (
    VideoRecord,
    index_deepspeak_v2,
    index_vcf_dataset,
    split_by_identity,
)
from .sampling import (
    compute_target_frame_indices,
    generate_windows,
    sample_uniform_indices,
)

__all__ = [
    "VideoRecord",
    "index_vcf_dataset",
    "index_deepspeak_v2",
    "split_by_identity",
    "compute_target_frame_indices",
    "generate_windows",
    "sample_uniform_indices",
]
