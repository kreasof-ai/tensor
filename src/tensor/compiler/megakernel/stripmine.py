"""Virtual-grid strip-mining for the §6 persistent megakernel.

Rewrites a kernel's block-index For into a persistent virtual-block loop so a
fixed physical grid of ``num_ctas`` CTAs covers the stage's original grid:

    For(bx, 0, grid)                    ->    For(vb, physical_bid, grid, num_ctas)

with every use of ``bx`` in the body rebound to ``vb``. Only the outermost
PARALLEL block-index For is strip-mined; serial reduction loops are untouched
(manual §7 bitwise-reduction gate). This first pass requires all stages to
share the persistent thread count (thread re-striding is a separate pass).
"""

from __future__ import annotations

import tvm
from tvm import tirx


def _outer_block_for(prim_func):
    """The outermost For bound to ``blockIdx.*``, else None."""
    realize = prim_func.body
    if not isinstance(realize, tirx.SBlockRealize):
        return None
    node = realize.block.body
    if not isinstance(node, tirx.For):
        return None
    return node if "blockIdx" in str(node.thread_binding) else None


def strip_mine_grid(prim_func, *, num_ctas, cta_var):
    """Rewrite the outer block For into a persistent virtual-block loop.

    ``num_ctas`` is the fixed physical grid size; ``cta_var`` is a Var bound to
    the physical block index (``blockIdx.x``) by the enclosing persistent
    launch. Returns a new PrimFunc whose block loop runs the virtual blocks
    ``cta_var, cta_var + num_ctas, ...`` up to the original extent, with the
    original loop var replaced by the virtual index throughout the body.
    Returns ``None`` when the kernel is not a simple single-block-axis launch.
    """
    outer = _outer_block_for(prim_func)
    if outer is None or not isinstance(outer.extent, tirx.IntImm):
        return None

    loop_var = outer.loop_var
    extent = int(outer.extent)
    i = tirx.Var(loop_var.name + "_i", loop_var.dtype)

    # Every use of the original block var becomes cta_var + i * num_ctas.
    virtual_index = cta_var + i * tirx.IntImm(loop_var.dtype, num_ctas)
    new_body = tirx.stmt_functor.substitute(outer.body, {loop_var: virtual_index})

    # Guard virtual blocks that overshoot the original grid (extent % num_ctas).
    guarded = tirx.IfThenElse(virtual_index < extent, new_body, None)

    # Persistent loop: for i in [0, ceildiv(extent, num_ctas)) serially. Each
    # CTA runs virtual blocks cta_var, cta_var + num_ctas, ... covering the grid.
    trips = (extent + num_ctas - 1) // num_ctas
    virtual_loop = tirx.For(i, 0, trips, tirx.ForKind.SERIAL, guarded)
    return virtual_loop


def make_persistent(prim_func, *, num_ctas):
    """Return a persistent-grid copy of ``prim_func`` over ``num_ctas`` CTAs.

    Replaces the outer ``blockIdx`` For (extent ``grid``) with a fixed
    ``num_ctas``-CTA launch whose body strip-mines the original grid. Every
    other PrimFunc field — params, ret_type, buffer_map, and attrs (notably
    ``global_symbol``, which the CUDA backend requires) — is preserved, so the
    result lowers through the normal tilelang/CUDA pipeline. Returns ``None``
    when the kernel is not a simple single-block-axis launch.
    """
    outer = _outer_block_for(prim_func)
    if outer is None or not isinstance(outer.extent, tirx.IntImm):
        return None

    cta_var = outer.loop_var
    vb_loop = strip_mine_grid(prim_func, num_ctas=num_ctas, cta_var=cta_var)
    if vb_loop is None:
        return None

    block_for = tirx.For(
        cta_var,
        0,
        num_ctas,
        outer.kind,
        vb_loop,
        thread_binding=outer.thread_binding,
        annotations=outer.annotations,
    )
    old_block = prim_func.body.block
    new_block = tirx.SBlock(
        old_block.iter_vars,
        old_block.reads,
        old_block.writes,
        old_block.name_hint,
        block_for,
        init=old_block.init,
        alloc_buffers=old_block.alloc_buffers,
        match_buffers=old_block.match_buffers,
        annotations=old_block.annotations,
    )
    new_realize = tirx.SBlockRealize(
        prim_func.body.iter_values, prim_func.body.predicate, new_block
    )
    return tirx.PrimFunc(
        prim_func.params,
        new_realize,
        prim_func.ret_type,
        prim_func.buffer_map,
        attrs=prim_func.attrs,
    )
