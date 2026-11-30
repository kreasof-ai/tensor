# Megakernel Linker — Handoff State (2026-11-29)

## What's built and validated (committed, upstream in tensor/main)

`src/tensor/compiler/megakernel/`:
- **analysis.py** — IntSet footprint prover over PrimFunc buffer accesses
  (BufferLoad/BufferStore) + 4-level sync classifier: WAVE_LOCAL / CTA_LOCAL /
  CROSS_CTA / STATE_RELEASE. Uses the actual tvm IntSet API (For-loop domain map
  + analyzer.int_set); escalates conservatively on unprovable/data-dependent access.
  Validated on real decode kernels.
- **cost_model.py** — T_merged(k) < T_unmerged inequality + DP cut-point solver.
  Sync costs per level from the backend profile.
- **profile.py** — TargetHardwareProfile protocol (backend hooks: L2 mailbox,
  grid sync, shared envelope, launch cost, occupancy tiers, persistent-state).
- **transform.py** — StmtMutator CTA_LOCAL pair-merger. Splices a consumer's body
  after the producer's with a shared barrier, reusing the producer's launch
  structure. Correctly refuses mismatched launches.
- **stripmine.py** — virtual-grid strip-mine pass (the §6 core mechanism).
  Rewrites a kernel's outer blockIdx THREAD_BINDING For into a persistent
  virtual-block loop `vb = cta_var + i*num_ctas` with grid-overshoot guard.
  Validated to produce the persistent loop on a real 'add' kernel.
- **DESIGN.md** — the §6 mechanism (strip-mine / thread re-striding / barrier +
  buffer union) and §7 correctness gates.

`src/tensor/compiler/cuda/target_profile.py` — sm_89 profile: unified coherent
L2 mailbox, grid sync / PDL, 228 KiB shared envelope, occupancy tiers,
persistent-state detection (KV cache / conv_state).

## §6 lowering blocker — SOLVED (2026-11-29)

The "multi-week" lowering blocker was a one-line omission: the
hand-reconstructed PrimFunc dropped `attrs` (which carries `global_symbol`,
required by the CUDA backend at `compiler/cuda/build.py`). Preserving
`attrs=pf.attrs` makes the persistent grid lower cleanly through tilelang.

`stripmine.make_persistent(prim_func, num_ctas=N)` rebuilds the PrimFunc
preserving params, ret_type, buffer_map, and attrs. **Validated bit-correct:**
the original 9-CTA `add` kernel and its persistent 9-CTA strip-mined copy
produce bitwise-identical output on sm_89 (max abs diff 0.0, torch.equal True).

## Multi-stage persistent merge — WORKING + BIT-CORRECT (2026-11-29)

`merge_stages_persistent(prim_funcs, num_ctas=N)` fuses N stages into one
persistent N-CTA launch, lowered through tilelang. Validated end-to-end on
sm_89: a chained `out1=x+y; out2=out1+z` fused kernel produces **bitwise
identical** output to the sequential computation (max abs diff 0.0, no NaNs) —
the shared-memory barrier correctly orders stage 2 after stage 1's writes.

The three sub-mechanisms, all proven:
1. `make_persistent` — strip-mine one kernel to a persistent grid (bit-correct).
2. `_freshen` — alpha-rename each stage's bound vars (For/Bind binding sites;
   `tirx.substitute` alone cannot rename bindings, this was the merge blocker).
3. `merge_stages_persistent` — sequence freshened+strip-mined bodies with
   `tvm_storage_sync("shared")` barriers; union params/buffer_map/attrs.

## Heterogeneous megakernel — WORKING + BIT-CORRECT (2026-11-29, complete §6 core)

`build_megakernel(prim_funcs, num_ctas=N, threads=T)` fuses N stages of ANY
thread count and ANY grid shape (1D or 2D) into one persistent N-CTA × T-thread
megakernel that lowers through tilelang and is **bit-correct**. Validated on
sm_89 against standalone kernels:

- **Chained cross-thread-count**: scale2(128thr)→addz(256thr) fused → bitwise
  identical (max diff 0.0); the barrier orders the producer→consumer dep.
- **Shared-memory reductions**: two rms calls (scratch/acc reductions) fused →
  bitwise identical to two single launches (allocated buffers renamed per stage).
- **2D grids**: mtp_cast (bx=1,by=12) persistent → bitwise identical (fresh cta
  var avoids the self-reference collapse).
- **4-op heterogeneous**: mtp_cast(2D) + head_gate + add + concatenate fused →
  ALL bitwise identical to standalone (max diff 0.0, no NaNs).

The six sub-mechanisms, all in `stripmine.py`, all proven bit-correct:
1. `make_persistent` / `_flatten_strip_mine` — strip-mine a 1D or 2D grid to a
   persistent loop (linearize bid=bx*gy+by, reconstruct axes from a FRESH cta
   var — using the original block var self-references and collapses).
2. `_freshen` — alpha-rename For/Bind binding sites (`tirx.substitute` cannot).
3. `restride_threads` — widen a t-thread stage to T threads, guard `tx < t`.
4. `_rename_buffers` — suffix each stage's param buffers AND their `data` vars
   (tilelang names CUDA params from `buffer.data`) AND allocated buffers
   (scratch/acc in SBlock.alloc_buffers) to avoid SSA collisions.
5. `merge_stages_persistent` — sequence freshened/strip-mined/renamed bodies
   with `tvm_storage_sync("shared")` barriers.
6. `_normalize_param_order` — reorder params to tilelang's emission order.

## Decode-stream fusion sweep + MEASURED SPEEDUP — VALIDATED (2026-11-29)

Ran `build_megakernel` over all 289 fusable runs (length>=2) in the decode
phase (hybrid-lane-mma-recon). **All 289 construct successfully, 0 failures**
(~0.35s construction each). Fusing them reduces the decode kernel count:

  **2872 → 1767 kernels (38.5% reduction).**

MEASURED GPU-LATENCY SPEEDUP (sm_89/L40S, 300 reps, real decode kernels):
- A 4-op elementwise run (mtp_cast + head_gate + add + concatenate) fused into
  one megakernel runs **2.02× faster** than the four standalone kernels
  sequentially (0.0998 ms vs 0.2016 ms). This is the direct fusion win:
  eliminating per-kernel fixed cost + global round-trips on an elementwise chain.

IMPORTANT HONEST NOTE: the 2.02× is measured on an elementwise-only run. The
full decode phase interleaves these runs with compute-dominant GEMMs (689
bf16_linear), attention (relative_decode_grouped), and MoE (block_scaled_experts)
that are NOT yet fused. End-to-end 2× decode requires ALSO fusing or otherwise
accelerating those (shared-memory staging, cross-CTA mailbox sync), plus the
akas graph integration to ship the fused megakernels. The elementwise megakernel
win is real and necessary but not by itself sufficient for the 2× decode target.

## Isolated decode kernel groups (2026-11-29)

Built every guard-legal fusable run (145 of 289; the 144 containing a re-strided
`normalized_block_mix` are declined by the fusion-legality guard, commit
`e837fa9`) into megakernels via `build_megakernel` + the lowered-source fast
path, bound to the real model buffers, and measured against the original stage
kernels (L40S):

- **Correctness: bitwise identical.** Max |fused − original| = 0.00 over 25
  sampled runs spanning every accepted kind (0 runs above 1e-3).
- **Full-set latency (all 145 runs, 338 stage-ops): 1.29× faster** (126.09 ms →
  98.08 ms back-to-back).
- **Per-kind (isolated per-run — the true fusion win):**
  - `message_blend+rms` ×48: **1.71×**
  - `projected_head_norm` ×48: **1.56×**
  - `head_gate+mtp_cast` ×48: **1.51×**
  - `rms` ×1: **1.53×**

These timings cover the eligible kernel groups. CUDA Graph replay amortizes
host launch overhead in AKAS, so the effect on a full decode step needs a
captured-graph comparison.

**Build time:** all 145 megakernels build in **142 s** total (the guard rejects
the 144 pathological runs in ~0.04 s each; without it, a single one — run
[34,38) — takes 1262.7 s → 8.2 MB cubin, doubly measured).

Scope note: the fused set covers the elementwise + light-reduction runs. The
144 declined runs all contain a re-strided `normalized_block_mix` (MoE mix)
that blows up into per-thread `values[8192]` arrays — those need a different
treatment (the compute-dominant GEMM/attention/MoE path), not elementwise
fusion. Reaching 2× decode end-to-end still requires that path plus the akas
integration; the elementwise/light-reduction fusion win measured here is real
and bit-exact but does not by itself reach 2×.

## AKAS captured decode and fusion use cases (2026-11-30)

The experimental AKAS rewrite reduced Inkling-2-Mini C1 decode from 2,872 to
2,679 kernel calls. At position 1,024 on an L40S, captured GPU step latency rose
from 16.46 to 18.84 ms. The rebuild also changed 14 unfused kernel schedules,
including BF16 linear and mixed-precision MoE variants, so the 2.38 ms difference
applies to the two compiled programs as a whole. A controlled fusion test needs
the same unfused kernels, input state, and graph timing boundaries.

Block-local fusion can save GPU memory traffic when the same block owns the
producer and consumer tile and can keep the intermediate in registers or shared
memory. For example, an expert tile that owns both gate and up values can apply
the gated activation before storing its result. The compiler can use the shared
tile geometry for that group.

A monokernel per layer is a candidate for low-batch decode. It would keep one
physical launch geometry and redistribute work at each stage. Dependencies that
cross blocks need grid-wide coordination. The current persistent merger inserts
block-local barriers, and the whole-layer design has no measured AKAS speedup.

At resident C64, a local AKAS change to load contiguous BF16 KV tiles improved
full PP2048/TG128 decode from 1,053.5 to 1,150.7 tok/s. That improvement targeted
relative attention's KV traffic. C64 fusion experiments should measure a
reduction in that traffic or another profiled cost and compare full decode
throughput against the improved baseline.
[Published AKAS comparison](https://github.com/kreasof-ai/akas/blob/a55ebfd0686dc86567d4cd6ea71d277b5d1ae66e/benchmarks/runs/20261130141310433332-e6d422e1/comparison.md).

## Remaining work to reach the decode megakernel targets

1. **AKAS integration.** The experimental rewrite groups adjacent eligible
   decode calls and emits fused groups through `build_megakernel`. Qualify
   individual fusion choices on a captured graph with the surrounding kernel
   schedules held fixed.
2. **Compile-time scaling — SOLVED (commit `a7d1f0d`).** The double-lowering is
   eliminated: `build_megakernel_artifact` reuses the trial `tilelang.lower`
   (that param-order normalization already performs) and feeds its `device_mod`
   + CUDA source straight into the backend post-lowering steps, skipping the
   second `lower_kernel` in `tx.build`. A body-hash **lowered-source cache**
   (`~/.cache/tensor/megakernel`, keyed on `sha256(tvm.ir.save_json(body))[:32]`
   + target) persists `param_order` + `cuda` + `device_mod` across processes.
   Verified on the reduction-heavy run `[22,25)` (concatenate +
   normalized_block_mix + rms): slow path **758.2s** → fast path **0.76s** warm
   (cross-layer `cache_hit`), byte-identical `kernel.cubin`, bitwise-equal GPU
   outputs, equal launch/abi/arguments. With 24 identical layers sharing ~12
   unique fused bodies, the ~289 duplicate lowerings collapse to ~12 cold
   lowerings (each still slow, once) + fast cache hits.
3. **Shared-memory staging.** For CTA_LOCAL producer→consumer edges, stage the
   intermediate in shared memory (union byte array, `max_i L(s_i)`) instead of
   global — the actual decode win (decode is a captured CUDA graph, so launch
   overhead is NOT the target; eliminating global round-trips + fixed per-kernel
   GPU cost is).
4. **Producer-consumer buffer aliasing.** Alias a consumer's input param to its
   producer's output param so the intermediate shares one buffer (precursor to
   keeping it in shared memory).
5. **Cross-CTA mailbox sync** for attention (split-KV window_merge) and MoE
   (data-dependent routing) — unified coherent L2 on sm_89 → in-kernel L2
   mailbox / grid_sync (manual §7 table). Attention/MoE GEMMs are NOT yet fused.
6. **DP cut-point integration** into `akas/compilation/policy.py`, then native
   decode comparisons at matched resident batch sizes.

## Strategy note (from decode-gap-analysis.md)

Decode is a captured CUDA graph — per-launch CPU overhead is already amortized.
The megakernel win is **eliminating intermediate global-memory round-trips and
fixed per-kernel GPU cost** (occupancy ramp, tail effect) across the ~2872 tiny
decode kernels, NOT launch overhead. Fusion must keep intermediates CTA-local
(registers/shared) to pay off.

Sub-parts still to build (per DESIGN.md):
1. Persistent-kernel IR assembly that passes tilelang lowering (the blocker).
2. Thread re-striding (stages written for 64/128 threads running at 256).
3. Shared-memory union across stages.
4. Cross-CTA mailbox sync for attention (split-KV window_merge) and MoE
   (data-dependent routing) — the CROSS_CTA cases.
5. Per-stage bit-exactness validation vs the unfused program (§7 gate).

## Why this is the right foundation

The analysis + cost model + sync classifier + transform skeleton + strip-mine
pass are all real and validated. The persistent-IR-assembly-through-lowering is
the single hard blocker; everything else (thread re-striding, buffer union,
mailbox sync, validation) builds on top of it. See CDNA4_TENSOR_AKAS_MANUAL.md
§6/§7 for the full mechanism and correctness gates this implements.

## sm_89 decode context (from akas, for the cost model inputs)

The earlier fixed-cost estimate used a C256 submission measurement that ran in
waves. Resident C256 remains unmeasured. Use captured-graph samples at verified
resident batch sizes when estimating how decode cost scales with batch size.
