"""CUDA (sm_89 / sm_90a) hardware profile for megakernel boundary merging.

Supplies the CUDA-specific hooks the shared ``tensor.compiler.megakernel``
analysis and cost model consume: unified-coherent-L2 mailbox support, grid
sync (cooperative groups / PDL), the sm_89 shared-memory envelope, and the
discrete register-occupancy tiers read from a ``.cubin`` descriptor.
"""

from __future__ import annotations

from ..megakernel.profile import OccupancyTier

# sm_89 (Ada / L40S): 228 KiB max shared per CTA (opt-in), unified coherent L2
# across SMs, cooperative grid sync + programmatic dependent launch available.
_MAX_SHARED_SM89 = 227 * 1024


class CudaTargetProfile:
    """``TargetHardwareProfile`` for NVIDIA CUDA."""

    def __init__(self, target: str = "sm_89", *, state_buffers=frozenset()):
        self.target = target
        self._state_buffers = frozenset(state_buffers)
        # Ada/Hopper have a unified coherent L2 and hardware grid sync + PDL.
        self.supports_l2_mailbox = True
        self.supports_grid_sync = True
        self.max_shared_bytes = _MAX_SHARED_SM89
        # Approximate CUDA graph launch-boundary cost; small because graphs
        # already amortize CPU launch overhead (the cost is GPU-side drain).
        self.launch_us = 1.8
        self.occupancy_tiers = (
            OccupancyTier(max_registers=64, waves_per_sm=8),
            OccupancyTier(max_registers=128, waves_per_sm=4),
            OccupancyTier(max_registers=168, waves_per_sm=3),
            OccupancyTier(max_registers=255, waves_per_sm=2),
        )

    def is_persistent_state(self, buffer: str) -> bool:
        """KV cache and convolution state buffers force a hard launch boundary."""
        return buffer in self._state_buffers or buffer.endswith(
            (".keys", ".values", ".conv_state")
        )


def profile_for(target: str, *, state_buffers=()) -> CudaTargetProfile:
    """Build the CUDA profile for ``target`` (e.g. ``"sm_89"``)."""
    return CudaTargetProfile(target, state_buffers=state_buffers)
