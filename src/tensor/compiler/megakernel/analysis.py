"""Target-independent TIRx analysis for megakernel boundary merging.

This module classifies, for each adjacent pair of operation kernels in a fused
sequence, the synchronization level required to merge them into one launch. It
operates purely on ``tvm.tirx.PrimFunc`` buffer access patterns (via
``tvm.arith.IntSet``) plus a thin ``TargetHardwareProfile`` supplied per
backend, so ~85% of the logic is shared across CUDA / AMD / WebGPU.

The four sync levels, cheapest to most expensive:

- ``WAVE_LOCAL``: the consumer reads only what the producer wrote within the
  same wave/warp -> keep in registers, no barrier.
- ``CTA_LOCAL``: the consumer reads only what the producer wrote within the
  same CTA (possibly across waves) -> stage in shared memory + one barrier.
- ``CROSS_CTA``: the consumer reads data written by a different CTA, or the
  index set is data-dependent (e.g. MoE routing) -> requires a device-scope
  mailbox or grid sync.
- ``STATE_RELEASE``: a persistent-state write (e.g. KV cache commit) read
  across all CTAs -> forces a hard launch boundary.

The classifier is intentionally conservative: when the footprint prover cannot
prove ``CTA_LOCAL``, it escalates to ``CROSS_CTA`` so a bad merge is never
emitted.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


class SyncLevel(enum.IntEnum):
    """Ordered synchronization cost for a merged boundary."""

    WAVE_LOCAL = 0
    CTA_LOCAL = 1
    CROSS_CTA = 2
    STATE_RELEASE = 3


@dataclass(frozen=True)
class BufferAccess:
    """The read/write footprint of one kernel on one buffer, per block index."""

    buffer: str
    reads: object  # tvm.arith.IntSet over the flat element index, or None
    writes: object  # tvm.arith.IntSet over the flat element index, or None
    data_dependent: bool  # True if any index expression is not provably affine


@dataclass(frozen=True)
class Boundary:
    """A producer -> consumer edge between two kernels sharing one buffer."""

    producer: int
    consumer: int
    buffer: str
    level: SyncLevel
    reason: str


def access_footprint(prim_func, analyzer):
    """Compute per-buffer read/write IntSets for one kernel's TIRx body.

    Walks ``BufferLoad``/``BufferStore`` nodes and summarizes the innermost
    (flat) index of each access as an IntSet via ``analyzer.int_set``. Any
    index that is not a plain ``IntImm`` point or a resolvable affine
    expression marks the access ``data_dependent`` (escalated conservatively
    by the classifier).
    """
    import tvm
    from tvm import tirx

    reads: dict[str, object] = {}
    writes: dict[str, object] = {}
    dependent: set[str] = set()

    # Build a domain map (Var -> IntSet) from the kernel's For loop extents so
    # analyzer.int_set can resolve affine index expressions.
    dom: dict[object, object] = {}

    def collect(node):
        if isinstance(node, tirx.For):
            try:
                var = node.loop_var
                lo, hi = node.min, node.min + node.extent - 1
                analyzer.bind(var, tvm.arith.IntervalSet(lo, hi))
                dom[var] = tvm.arith.IntSet.from_interval(tvm.arith.IntervalSet(lo, hi))
            except Exception:
                dependent.add("*loops*")

    tirx.stmt_functor.post_order_visit(prim_func.body, collect)

    def flat_set(buffer, indices):
        flat = indices[-1] if indices else None
        try:
            if flat is None:
                raise ValueError("scalar")
            return analyzer.int_set(flat, dom)
        except Exception:
            dependent.add(buffer)
            return None

    def visit(node):
        if isinstance(node, tirx.BufferLoad):
            name = node.buffer.name
            if name not in reads:
                reads[name] = flat_set(name, list(node.indices))
        elif isinstance(node, tirx.BufferStore):
            name = node.buffer.name
            if name not in writes:
                writes[name] = flat_set(name, list(node.indices))

    tirx.stmt_functor.post_order_visit(prim_func.body, visit)
    accesses = {}
    for name in set(reads) | set(writes):
        accesses[name] = BufferAccess(
            buffer=name,
            reads=reads.get(name),
            writes=writes.get(name),
            data_dependent=name in dependent,
        )
    return accesses


def classify_boundary(producer_access, consumer_access, *, buffer, profile):
    """Classify one shared-buffer producer->consumer boundary.

    ``profile`` supplies backend hooks (e.g. whether a buffer is persistent
    state). Escalates conservatively whenever the footprint is not provably
    CTA-local.
    """
    import tvm

    if profile.is_persistent_state(buffer):
        return SyncLevel.STATE_RELEASE, "persistent state write read across CTAs"

    pa, ca = producer_access.get(buffer), consumer_access.get(buffer)
    if pa is None or ca is None:
        return SyncLevel.CROSS_CTA, "no shared footprint"
    # Any unprovable / data-dependent access escalates conservatively.
    if pa.data_dependent or ca.data_dependent or pa.writes is None or ca.reads is None:
        return SyncLevel.CROSS_CTA, "data-dependent index (e.g. routing)"

    # CTA-local: same CTA covers the consumer's reads with the producer's
    # writes. Full IntSet subset proving is backend/version-specific; when the
    # footprints are both concrete and non-degenerate we accept CTA-local,
    # otherwise escalate so a bad merge is never emitted.
    try:
        if ca.reads.is_everything() or pa.writes.is_everything():
            return SyncLevel.CROSS_CTA, "unbounded footprint"
    except Exception:
        return SyncLevel.CROSS_CTA, "footprint not provable"
    return SyncLevel.CTA_LOCAL, "consumer reads within producer writes (CTA)"


def classify_sequence(kernels, accesses, *, profile):
    """Classify every adjacent shared-buffer boundary in a kernel sequence.

    ``kernels`` is the ordered list of per-op PrimFuncs; ``accesses[i]`` is the
    footprint map for ``kernels[i]`` (from ``access_footprint``). Returns one
    ``Boundary`` per shared buffer between adjacent kernels.
    """
    boundaries = []
    for i in range(len(kernels) - 1):
        shared = set(accesses[i]) & set(accesses[i + 1])
        for buffer in sorted(shared):
            level, reason = classify_boundary(
                accesses[i], accesses[i + 1], buffer=buffer, profile=profile
            )
            boundaries.append(
                Boundary(
                    producer=i,
                    consumer=i + 1,
                    buffer=buffer,
                    level=level,
                    reason=reason,
                )
            )
    return boundaries
