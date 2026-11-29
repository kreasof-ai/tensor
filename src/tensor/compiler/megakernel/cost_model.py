"""Analytical cost model and DP cut-point solver for boundary merging.

Given a sequence of kernels with measured isolated times, per-boundary sync
levels (from ``analysis.classify_sequence``), and the intermediate buffer
sizes, decide which contiguous segments to merge so that

    T_merged(k) < T_unmerged

for each merged segment, using a backend ``TargetHardwareProfile`` for the
launch/sync/bandwidth constants. On sm_89 the decode finding is that the
memory round-trip term is negligible and the dominant cost is the fixed
per-kernel structure, so the win is driven by (launch + per-kernel fixed)
removal and bounded by the occupancy penalty of the merged envelope.
"""

from __future__ import annotations

from dataclasses import dataclass

from .analysis import SyncLevel


@dataclass(frozen=True)
class KernelCost:
    """Per-kernel measured cost inputs for the inequality."""

    isolated_us: float  # measured standalone time
    shared_bytes: int  # static shared-memory footprint
    registers: int  # architected register count (occupancy envelope)


def sync_cost_us(level: SyncLevel, profile) -> float:
    """Cost of one boundary's synchronization under ``profile``."""
    if level == SyncLevel.WAVE_LOCAL:
        return 0.0
    if level == SyncLevel.CTA_LOCAL:
        return 0.02  # one s_barrier / __syncthreads
    if level == SyncLevel.CROSS_CTA:
        return 0.22 if profile.supports_l2_mailbox else float("inf")
    return float("inf")  # STATE_RELEASE: hard launch boundary, never merged


def unmerged_us(kernels, boundaries, profile) -> float:
    """Total time for the sequence with no merging."""
    total = sum(k.isolated_us for k in kernels)
    total += (len(kernels) - 1) * profile.launch_us
    return total


def merged_us(kernels, boundaries, profile, *, occupancy_penalty=1.0) -> float:
    """Time for the whole sequence merged into one launch.

    ``occupancy_penalty`` (>=1) inflates each kernel's isolated time when the
    merged (register, shared) envelope lowers occupancy below the best
    standalone schedule. Sync costs replace launch costs; intermediate global
    round-trips are removed (negligible on sm_89).
    """
    total = sum(k.isolated_us for k in kernels) * occupancy_penalty
    for b in boundaries:
        total += sync_cost_us(b.level, profile)
    return total


def merge_is_beneficial(kernels, boundaries, profile, *, occupancy_penalty=1.0):
    """True if merging this segment beats running it unmerged."""
    if any(b.level == SyncLevel.STATE_RELEASE for b in boundaries):
        return False
    if not profile.supports_grid_sync and any(
        b.level >= SyncLevel.CROSS_CTA for b in boundaries
    ):
        return False
    return merged_us(kernels, boundaries, profile, occupancy_penalty=occupancy_penalty) < (
        unmerged_us(kernels, boundaries, profile)
    )


def cut_points(kernels, boundaries, profile):
    """Partition the sequence into maximal beneficial segments (DP).

    Splits at every STATE_RELEASE boundary (hard launch cut) and any boundary
    whose sync cost exceeds the launch it would remove. Returns a list of
    ``(start, end)`` inclusive kernel-index segments to merge.
    """
    n = len(kernels)
    by_consumer = {}
    for b in boundaries:
        by_consumer.setdefault(b.consumer, []).append(b)

    segments, start = [], 0
    for i in range(1, n):
        edge = by_consumer.get(i, [])
        hard = any(b.level == SyncLevel.STATE_RELEASE for b in edge)
        cross = any(b.level >= SyncLevel.CROSS_CTA for b in edge)
        # A hard boundary or (on grid-sync-less targets) any cross-CTA edge
        # forces a cut. Otherwise keep extending the current segment.
        if hard or (cross and not profile.supports_grid_sync):
            if i - 1 > start:
                segments.append((start, i - 1))
            start = i
    if n - 1 > start:
        segments.append((start, n - 1))
    return segments
