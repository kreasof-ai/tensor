# §6 Virtual-Grid Megakernel Transform — Design

## Problem
Adjacent decode kernels have heterogeneous launch shapes (grid 1-48, threads
64-256), so no two merge under a naive same-launch rule. The §6 transform unifies
them into ONE persistent kernel: a fixed grid+thread count, where each fused
stage's `blockIdx`/`threadIdx` references are rewritten as a virtual-block loop
over that stage's own work, sequenced with block barriers.

## Mechanism (3 passes)
1. **Strip-mine virtual grid**: replace each stage's `blockIdx.x` with a loop
   `for vb in range(physical_bid, stage_grid, NUM_CTAS)` so a fixed grid of
   NUM_CTAS CTAs covers the stage's original grid.
2. **Thread re-striding**: run every stage at the persistent thread count T_max.
   Stages written for t < T_max keep their original tx domain but guard threads
   tx >= t (or re-stride work); stages for t == T_max run unchanged.
3. **Barrier + buffer union**: sequence stages with `storage_sync`; union their
   shared allocations into one shared byte array sized max(stage_shared).

## Correctness gates (from manual §7)
- Only ForKind.PARALLEL spatial axes are strip-mined; SERIAL reductions keep order.
- WAR hazard: a stage mutating a buffer another stage reads across CTAs forces a cut.
- Occupancy: merged (register, shared) envelope must keep >= 1 CTA resident.
- Bitwise: greedy output must match the unfused program exactly.

## Status
Foundation (analysis/cost model/pair-merger) committed. Virtual-grid transform
is the multi-week core built here incrementally, validated per-stage against
the unfused kernels' exact output.
