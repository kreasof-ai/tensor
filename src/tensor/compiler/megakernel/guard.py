"""Fusion-legality guard for the persistent megakernel.

A fused megakernel is only worth building when its merged lowering stays a
normal GPU kernel. Re-striding heterogeneous stages to one thread count can
concentrate a stage's work per thread and make tilelang materialize that work
as large *thread-local* arrays (per-thread registers or local memory) fed by
fully-unrolled serial loops. NVRTC must fully unroll and register-allocate
tens of thousands of scalar ops for such kernels, which makes compilation
pathological (minutes to hours, multi-MB cubins), and the resulting
per-thread serial loop is slower than the original parallel stage kernel.

This module inspects the merged kernel's trial-lowered CUDA source (already
computed for parameter normalization, so the check is cheap) and rejects any
fusion that declares an oversized thread-local array. It is deliberately kept
free of TVM/TileLang imports so the cost model is testable in the
compiler-free development environment.
"""

from __future__ import annotations

import re

# Maximum number of elements allowed in any single thread-local array (a
# function-scope ``<scalar> name[N];`` local, i.e. per-thread registers or
# local memory — never ``extern __shared__`` or a parameter buffer) in the
# merged CUDA source. Re-striding can make tilelang materialize a stage's
# per-thread work as such arrays fed by fully-unrolled serial loops (e.g. a
# 128-thread stage whose 2048-wide tile is 64 elements/thread standalone
# re-strided to 256 threads materializes ``float values[8192]`` per thread).
# Above this threshold NVRTC register-allocation is pathological and the
# result runs slower than the unfused stages, so fusion is declined and the
# caller falls back to launching the original stage kernels. The threshold is
# conservative: known-good fusions (pure elementwise chains and light
# reductions) stay at or below a few hundred elements per local array, while
# pathological blow-ups are in the thousands.
MAX_THREAD_LOCAL_ARRAY_ELEMENTS = 1024

# A function-scope local array declaration: ``<scalar> name[N];`` with a
# numeric extent. ``extern __shared__``/``__shared__`` declarations and
# parameter buffers never match (they carry qualifiers or ``*`` between the
# type and the name), so only per-thread register/local-memory arrays count.
_LOCAL_ARRAY_DECL = re.compile(
    r"^\s*"
    r"(?:const\s+)?"
    r"(?:float|double|half|bfloat16_t|half_t|nv_bfloat16|"
    r"int|unsigned\s+int|short|unsigned\s+short|"
    r"long|unsigned\s+long|long\s+long|unsigned\s+long\s+long|"
    r"char|unsigned\s+char|signed\s+char|int8_t|uint8_t|int16_t|uint16_t|"
    r"int32_t|uint32_t|int64_t|uint64_t|bool)"
    r"\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;",
    re.M,
)


def max_thread_local_array(cuda_source):
    """Largest thread-local array extent declared in ``cuda_source``.

    Matches function-scope ``<scalar> name[N];`` declarations (per-thread
    register/local-memory arrays). ``extern __shared__`` declarations and
    parameter buffers never match (they carry qualifiers or ``*``). Returns 0
    when no local array is declared.
    """
    largest = 0
    for match in _LOCAL_ARRAY_DECL.finditer(cuda_source):
        largest = max(largest, int(match.group(2)))
    return largest


def fusion_legal(cuda_source):
    """Whether a merged kernel's CUDA source is legal to fuse.

    Illegal sources declare at least one thread-local array larger than
    ``MAX_THREAD_LOCAL_ARRAY_ELEMENTS``; see the constant's comment for the
    NVRTC local-memory/register-allocation rationale.
    """
    return max_thread_local_array(cuda_source) <= MAX_THREAD_LOCAL_ARRAY_ELEMENTS
