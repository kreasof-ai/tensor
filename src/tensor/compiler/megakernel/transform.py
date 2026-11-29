"""TIRx transform: merge a producer->consumer kernel pair into one launch.

Narrow, correctness-first core of the megakernel linker. Handles the CTA_LOCAL
case: two kernels with the same grid/thread binding where the consumer reads
the producer's output within one CTA. The two inner bodies are sequenced with a
block-level barrier, preserving the producer's SBlock/launch structure exactly
(via ``tirx.stmt_functor.IRTransformer``-style body substitution rather than
rebuilding blocks field-by-field, which is fragile across tilelang versions).

General N-way merging, virtual-grid strip-mining, and cross-CTA mailbox
lowering are out of scope for this first transform.
"""

from __future__ import annotations

import tvm
from tvm import tirx


def _launch_fors(prim_func):
    """Return the ordered For nest ``SBlock.body -> ... -> innermost`` or None."""
    realize = prim_func.body
    if not isinstance(realize, tirx.SBlockRealize):
        return None
    node, fors = realize.block.body, []
    while isinstance(node, tirx.For):
        fors.append(node)
        node = node.body
    return (fors, node) if fors else None


def _same_launch(fors_a, fors_b):
    if len(fors_a) != len(fors_b):
        return False
    for fa, fb in zip(fors_a, fors_b):
        ea = int(fa.extent) if isinstance(fa.extent, tirx.IntImm) else None
        eb = int(fb.extent) if isinstance(fb.extent, tirx.IntImm) else None
        if ea != eb:
            return False
    return True


def _storage_sync():
    return tirx.Evaluate(
        tirx.Call("int32", tvm.ir.Op.get("tirx.tvm_storage_sync"), [tirx.StringImm("shared")])
    )


def merge_pair(producer, consumer, *, shared_buffer, profile):
    """Merge two PrimFuncs into one, or ``None`` if not safely fusible.

    Sequences the consumer's inner body after the producer's, with a shared
    barrier between, reusing the producer's For/SBlock launch structure. The
    consumer's body is substituted for the producer's innermost statement via a
    copy of the producer's PrimFunc so all block metadata stays intact.
    """
    a = _launch_fors(producer)
    b = _launch_fors(consumer)
    if a is None or b is None:
        return None
    fors_a, body_a = a
    fors_b, body_b = b
    if not _same_launch(fors_a, fors_b):
        return None

    fused = tirx.SeqStmt([body_a, _storage_sync(), body_b])

    # Substitute the producer's innermost statement with the fused sequence,
    # keeping the producer's For nest / SBlock metadata untouched.
    class _Splice(tirx.stmt_functor.StmtMutator):
        def visit_stmt(self, stmt):
            if stmt is body_a or stmt.same_as(body_a):
                return fused
            return super().visit_stmt(stmt)

    new_body = _Splice().visit(producer.body)
    return tirx.PrimFunc(
        producer.params,
        new_body,
        producer.ret_type,
        producer.buffer_map,
        attrs=producer.attrs,
    )
