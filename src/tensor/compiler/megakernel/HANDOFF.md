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

## The remaining hard core (NOT done — this is the multi-week part)

Getting a hand-reconstructed persistent PrimFunc through **tilelang lowering**.
The strip-mine pass produces correct virtual-block loops, but assembling them
into a full persistent kernel (block For + thread bindings + buffer_map +
SBlock metadata) and lowering fails with IR-invariant errors (KeyError in Map).
Tilelang's lowering has strict internal invariants that hand-built TIRx must
satisfy exactly; this is deep tilelang IR-internals work.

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
