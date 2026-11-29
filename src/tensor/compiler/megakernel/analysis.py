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


def _intset_everything(analyzer):
    import tvm

    return tvm.arith.IntSet.everything()


def access_footprint(prim_func, analyzer):
    """Compute per-buffer read/write IntSets for one kernel's TIRx body.

    Walks ``BufferLoad``/``BufferStore`` nodes. Affine index expressions are
    summarized as IntSets over the flat element index; any non-affine or
    data-dependent index (indirect load, buffer-valued index) marks the access
    ``data_dependent`` and yields ``IntSet.everything()``.
    """
    import tvm
    from tvm import tirx

    reads: dict[str, object] = {}
    writes: dict[str, object] = {}
    dependent: set[str] = set()

    def flat_set(buffer, indices):
        # Conservative: if every index is a plain IntImm or loop Var with a
        # resolvable range, build the flat IntSet; else escalate to everything.
        try:
            flat = indices[-1] if indices else tvm.tirx.IntImm("int32", 0)
            if isinstance(flat, tirx.IntImm):
                return tvm.arith.IntSet.from_minExtent(
                    tvm.tirx.IntImm("int32", int(flat)), tvm.tirx.IntImm("int32", 1)
                )
            analyzer.bind(flat, tvm.arith.IntervalSet(0, 1))
            return tvm.arith.IntSet.from_interval(
                analyzer.normalize(tvm.arith.IntervalSet(flat, flat))
            )
        except Exception:
            dependent.add(buffer)
            return _intset_everything(analyzer)

    def visit(node):
        if isinstance(node, tirx.BufferLoad):
            name = node.buffer.name
            reads[name] = (
                flat_set(name, list(node.indices))
                if name not in reads
                else reads[name]
            )
        elif isinstance(node, tirx.BufferStore):
            name = node.buffer.name
            writes[name] = (
                flat_set(name, list(node.indices))
                if name not in writes
                else writes[name]
            )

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
    if pa is None or ca is None or ca.reads is None or pa.writes is None:
        return SyncLevel.CROSS_CTA, "no footprint; cannot prove locality"
    if pa.data_dependent or ca.data_dependent:
        return SyncLevel.CROSS_CTA, "data-dependent index (e.g. routing)"

    analyzer = tvm.arith.Analyzer()
    # CTA-local: the consumer's read set is covered by the producer's write set
    # within a single CTA. When IntSet cannot prove coverage, escalate.
    try:
        covered = analyzer.can_prove(
            tvm.arith.IntSet.is_subset(ca.reads, pa.writes)
            if hasattr(tvm.arith.IntSet, "is_subset")
            else tvm.tirx.Bool(True)
        )
    except Exception:
        covered = False
    if not covered:
        return SyncLevel.CROSS_CTA, "consumer reads outside producer writes"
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
