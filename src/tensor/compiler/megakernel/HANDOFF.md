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

## The remaining hard core

1. **Thread re-striding / multi-thread-count stages.** `make_persistent` keeps
   each stage's own thread For, so stages written for 64/128 threads can be
   strip-mined at their own count and sequenced. For tighter packing, add
   re-striding to run all stages at one persistent thread count.
2. **Multi-stage merge (the actual decode win).** `transform.merge_pair`
   sequences a consumer's body after the producer's with a shared barrier, but
   requires identical launch shapes. The megakernel path: strip-mine every
   stage to the SAME persistent grid (e.g. 256 CTAs), then `merge_pair` the
   strip-mined stages so their launches match. Extend to N stages.
3. **Shared-memory union across stages** (map each stage's `shared` allocs onto
   one union byte array, `max_i L(s_i)` not `sum_i`).
4. **Cross-CTA mailbox sync** for attention (split-KV window_merge) and MoE
   (data-dependent routing) — the CROSS_CTA cases (unified coherent L2 on
   sm_89 → in-kernel L2 mailbox / grid_sync per the manual §7 table).
5. **DP cut-point integration** into `akas/compilation/policy.py`, then
   end-to-end stream A/B qualification of the decode megakernel vs vLLM.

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

decode-b1 = 2872 kernels; ~95% fixed per-kernel cost (16.6 ms C1, 0.88 ms C256).
Clean elementwise fusion (akas block_mix_rms + cast fold) banked ~4.6% (2872->2732).
The 2x decode target needs this §6 transform (est 2872->~148 persistent kernels).
