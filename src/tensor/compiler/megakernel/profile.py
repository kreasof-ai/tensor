"""Backend-specific hardware profile for the megakernel cost/sync model.

The megakernel analysis (``analysis.py``) and cost model (``cost_model.py``)
are ~85% target-independent; the remaining 15% is supplied per backend through
this protocol. Implementations live in ``tensor.compiler.<backend>.target_profile``.

A profile answers two things the shared logic cannot know:
- whether a named buffer is persistent cross-launch state (forces a hard
  boundary), and
- the launch/sync/occupancy constants used by the cost inequality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class OccupancyTier:
    """One discrete occupancy tier: waves-per-SM at a VGPR/register budget."""

    max_registers: int
    waves_per_sm: int


class TargetHardwareProfile(Protocol):
    """Backend hooks consumed by the megakernel analysis and cost model."""

    #: True if the backend has a unified coherent L2 across all SMs/CUs, which
    #: lets CROSS_CTA merge via an in-kernel L2 mailbox instead of a grid sync.
    supports_l2_mailbox: bool

    #: True if cross-workgroup spin-wait / grid sync is expressible (False on
    #: WebGPU, which forbids it -> CROSS_CTA merges are statically rejected).
    supports_grid_sync: bool

    #: Maximum per-CTA shared memory in bytes (32 KiB WebGPU, 228 KiB sm_89,
    #: 160 KiB gfx950). Caps the shared-memory union of merged stages.
    max_shared_bytes: int

    #: Approximate fixed cost of one kernel launch boundary in microseconds.
    launch_us: float

    #: Discrete VGPR occupancy tiers (register budget -> waves/SM), used by the
    #: tier-aware cost inequality.
    occupancy_tiers: tuple[OccupancyTier, ...]

    def is_persistent_state(self, buffer: str) -> bool:
        """True if ``buffer`` is cross-launch persistent state (e.g. KV cache)."""
        ...
