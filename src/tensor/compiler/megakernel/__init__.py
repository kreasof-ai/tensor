"""megakernel components (target-independent TIRx analysis & boundary merging)."""

from .analysis import (
    Boundary,
    BufferAccess,
    SyncLevel,
    access_footprint,
    classify_boundary,
    classify_sequence,
)
from .cost_model import (
    KernelCost,
    cut_points,
    merge_is_beneficial,
    merged_us,
    sync_cost_us,
    unmerged_us,
)
from .profile import OccupancyTier, TargetHardwareProfile

__all__ = [
    "Boundary",
    "BufferAccess",
    "KernelCost",
    "OccupancyTier",
    "SyncLevel",
    "TargetHardwareProfile",
    "access_footprint",
    "classify_boundary",
    "classify_sequence",
    "cut_points",
    "merge_is_beneficial",
    "merged_us",
    "sync_cost_us",
    "unmerged_us",
]
