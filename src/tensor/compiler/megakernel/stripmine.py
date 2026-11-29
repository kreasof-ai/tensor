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

import hashlib
import os

import tvm
from tvm import tirx

from tensor.compiler.megakernel.guard import fusion_legal

# Cross-process cache of the tilelang device-emission parameter order for a
# merged megakernel body. Deriving the order costs one ``tilelang.lower``; the
# merged body is a pure function of the stage set, so the order is stable and
# safe to reuse across processes/runs keyed by a structural hash of the body.
# This eliminates the redundant double-lowering that otherwise dominates
# megakernel build time (one trial lower here plus a second lower in tx.build).
_PARAM_ORDER_CACHE = os.environ.get(
    "TENSOR_MEGAKERNEL_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "tensor", "megakernel")
)


def _lowered_cache_get(key):
    """Read the cached trial-lower record for a merged body hash.

    The record schema is versioned: ``{"schema": 2, "param_order": [...],
    "cuda": ..., "device_mod": ...}``. A legacy order-only record (a bare list
    of names) is returned as ``{"param_order": [...]}`` without lowered source,
    which simply triggers a fresh trial lower on the artifact fast path.
    """
    if not _PARAM_ORDER_CACHE:
        return None
    try:
        path = os.path.join(_PARAM_ORDER_CACHE, key + ".json")
        if not os.path.exists(path):
            return None
        import json

        with open(path) as handle:
            record = json.load(handle)
        if isinstance(record, list):
            return {"param_order": record}
        if isinstance(record, dict) and isinstance(record.get("param_order"), list):
            return record
        return None
    except Exception:
        return None


def _lowered_cache_put(key, record):
    if not _PARAM_ORDER_CACHE or not isinstance(record, dict):
        return
    try:
        import json

        os.makedirs(_PARAM_ORDER_CACHE, exist_ok=True)
        path = os.path.join(_PARAM_ORDER_CACHE, key + ".json")
        tmp = path + ".tmp"
        with open(tmp, "w") as handle:
            json.dump(record, handle)
        os.replace(tmp, path)
    except Exception:
        pass


def _trial_lower(prim_func, target):
    """Lower ``prim_func`` once for param order, CUDA source and device module.

    The merged body is a pure function of the stage set, so the trial-lower
    result is stable and safe to reuse across processes keyed by a structural
    hash of the body. This eliminates the redundant double-lowering that
    otherwise dominates megakernel build time (one trial lower here plus a
    second lower in ``tx.build``). Returns ``None`` when lowering fails.
    """
    cache_key = hashlib.sha256(tvm.ir.save_json(prim_func).encode()).hexdigest()[:32]
    record = _lowered_cache_get(cache_key)
    if record is None or "cuda" not in record or "device_mod" not in record:
        try:
            import tilelang
            from tvm.target import Target

            resolved = Target({"kind": "cuda", "arch": target})
            with tilelang.transform.PassContext(opt_level=3), resolved:
                lowered = tilelang.lower(
                    prim_func, target=resolved, enable_device_compile=False
                )
            record = {
                "schema": 2,
                "target": target,
                "param_order": [
                    str(p.name)
                    for p in list(lowered.device_mod.functions.values())[0].params
                ],
                "cuda": str(lowered.kernel_source),
                "device_mod": tvm.ir.save_json(lowered.device_mod),
            }
        except Exception:
            return cache_key, None
        _lowered_cache_put(cache_key, record)
    if record.get("target") != target:
        # A record lowered for a different SM arch is not reusable.
        return cache_key, None
    try:
        device_mod = tvm.ir.load_json(record["device_mod"])
    except Exception:
        return cache_key, None
    return cache_key, (record["param_order"], record["cuda"], device_mod)


def _outer_block_for(prim_func):
    """The outermost For bound to ``blockIdx.*``, else None."""
    realize = prim_func.body
    if not isinstance(realize, tirx.SBlockRealize):
        return None
    node = realize.block.body
    if not isinstance(node, tirx.For):
        return None
    return node if "blockIdx" in str(node.thread_binding) else None


def _block_axes(prim_func):
    """The ordered outer nest of blockIdx For loops ``[(var, extent), ...]``.

    Decode kernels use 1D grids (``bx``) or 2D grids (``bx`` then ``by``). Only
    leading blockIdx Fors are returned; the first non-block For (threadIdx or
    compute) stops the walk. Returns ``None`` when the kernel has no block For.
    """
    realize = prim_func.body
    if not isinstance(realize, tirx.SBlockRealize):
        return None
    axes = []
    node = realize.block.body
    while isinstance(node, tirx.For) and "blockIdx" in str(node.thread_binding):
        if not isinstance(node.extent, tirx.IntImm):
            return None
        axes.append(node)
        node = node.body
    return axes or None


def _freshen(stmt, suffix):
    """Uniquely rename every bound For/Bind var in ``stmt`` with ``suffix``.

    Sequencing two stage bodies that share bound-var objects (e.g. an inner
    ``Bind(i, ...)``) makes the arith analyzer bind one var to two values. This
    recursively alpha-renames every bound var (For loop vars, Bind vars) to a
    fresh ``name + suffix`` var, threading the renaming through both the binding
    sites and their uses, so stages become independent. TVM's ``substitute``
    alone cannot do this (it does not rename binding occurrences).
    """

    def rec(node, env):
        # For: rename loop_var, recurse into min/extent (outer env) and body
        # (env + the fresh loop var).
        if isinstance(node, tirx.For):
            new_var = tirx.Var(node.loop_var.name + suffix, node.loop_var.dtype)
            inner = dict(env)
            inner[node.loop_var] = new_var
            return tirx.For(
                new_var,
                _sub(node.min, env),
                _sub(node.extent, env),
                node.kind,
                rec(node.body, inner),
                thread_binding=node.thread_binding,
                annotations=node.annotations,
            )
        if isinstance(node, tirx.SBlockRealize):
            new_block = rec_block(node.block, env)
            return tirx.SBlockRealize(node.iter_values, node.predicate, new_block)
        if isinstance(node, tirx.SeqStmt):
            # A Bind(var, value) has no body; its scope is the REST of the
            # sequence. Rename its var and thread the binding into the
            # following statements.
            out = []
            env = env
            for s in node:
                if type(s).__name__ == "Bind":
                    new_var = tirx.Var(s.var.name + suffix, s.var.dtype)
                    env = dict(env)
                    env[s.var] = new_var
                    out.append(type(s)(new_var, _sub(s.value, env)))
                else:
                    out.append(rec(s, env))
            return tirx.SeqStmt(out)
        if isinstance(node, tirx.IfThenElse):
            return tirx.IfThenElse(
                _sub(node.condition, env),
                rec(node.then_case, env),
                rec(node.else_case, env) if node.else_case is not None else None,
            )
        if isinstance(node, tirx.BufferStore):
            return tirx.BufferStore(
                node.buffer, _sub(node.value, env), [_sub(i, env) for i in node.indices]
            )
        if isinstance(node, tirx.Evaluate):
            return tirx.Evaluate(_sub(node.value, env))
        # Fallback: substitute exprs, leave structure (covers AttrStmt, etc.).
        return node

    def rec_block(block, env):
        return tirx.SBlock(
            block.iter_vars,
            block.reads,
            block.writes,
            block.name_hint,
            rec(block.body, env),
            init=block.init,
            alloc_buffers=block.alloc_buffers,
            match_buffers=block.match_buffers,
            annotations=block.annotations,
        )

    def _sub(expr, env):
        return tirx.stmt_functor.substitute(expr, env) if env else expr

    return rec(stmt, {})


def _freshen_pf(prim_func, suffix):
    """Alpha-rename every bound var in a PrimFunc's body (see ``_freshen``),
    preserving the PrimFunc signature."""
    return tirx.PrimFunc(
        prim_func.params,
        _freshen(prim_func.body, suffix),
        prim_func.ret_type,
        prim_func.buffer_map,
        attrs=prim_func.attrs,
    )


def strip_mine_grid(prim_func, *, num_ctas, cta_var, suffix=""):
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

    return _strip_mine_body(outer, outer.body, num_ctas=num_ctas, cta_var=cta_var, suffix=suffix)


def _strip_mine_body(outer, body, *, num_ctas, cta_var, suffix=""):
    """Strip-mine ``body`` (the inner body of the block For ``outer``)."""
    if not isinstance(outer.extent, tirx.IntImm):
        return None
    loop_var = outer.loop_var
    extent = int(outer.extent)
    i = tirx.Var(loop_var.name + "_i" + suffix, loop_var.dtype)

    # Every use of the original block var becomes cta_var + i * num_ctas.
    virtual_index = cta_var + i * tirx.IntImm(loop_var.dtype, num_ctas)
    new_body = tirx.stmt_functor.substitute(body, {loop_var: virtual_index})

    # Guard virtual blocks that overshoot the original grid (extent % num_ctas).
    guarded = tirx.IfThenElse(virtual_index < extent, new_body, None)

    # Persistent loop: for i in [0, ceildiv(extent, num_ctas)) serially. Each
    # CTA runs virtual blocks cta_var, cta_var + num_ctas, ... covering the grid.
    trips = (extent + num_ctas - 1) // num_ctas
    virtual_loop = tirx.For(i, 0, trips, tirx.ForKind.SERIAL, guarded)
    return virtual_loop


def _flatten_strip_mine(prim_func, *, num_ctas, suffix=""):
    """Strip-mine a 1D or 2D blockIdx grid into one persistent virtual loop.

    Linearizes the block space (``bid = bx*gy + by`` for a 2D grid), strip-mines
    it over ``num_ctas`` CTAs, and reconstructs the per-axis block vars inside.
    Returns ``(block_for_template, virtual_loop_body)`` or ``None``.
    """
    axes = _block_axes(prim_func)
    if axes is None:
        return None
    outer = axes[0]
    # Row-major linear grid: bx outer, by inner. bid = bx*gy + by.
    extents = [int(a.extent) for a in axes]
    total = 1
    for e in extents:
        total *= e

    # A FRESH cta var, distinct from the original block vars (using outer's own
    # var would make the reconstruction self-referential and collapse it).
    cta_var = tirx.Var("cta" + suffix, outer.loop_var.dtype)
    i = tirx.Var("flat_i" + suffix, outer.loop_var.dtype)
    virtual_index = cta_var + i * tirx.IntImm(outer.loop_var.dtype, num_ctas)

    # Reconstruct each axis var from the flat virtual index.
    body = axes[-1].body  # innermost block For's body
    recon = body
    # by = bid % gy ; bx = bid // gy   (for 2D; for 1D just bx = bid)
    for level in range(len(axes) - 1, -1, -1):
        axis_var = axes[level].loop_var
        inner_extents = 1
        for e in extents[level + 1:]:
            inner_extents *= e
        axis_index = (virtual_index // inner_extents) % extents[level]
        recon = tirx.stmt_functor.substitute(recon, {axis_var: axis_index})

    guarded = tirx.IfThenElse(virtual_index < total, recon, None)
    trips = (total + num_ctas - 1) // num_ctas
    virtual_loop = tirx.For(i, 0, trips, tirx.ForKind.SERIAL, guarded)
    return outer, cta_var, virtual_loop


def make_persistent(prim_func, *, num_ctas):
    """Return a persistent-grid copy of ``prim_func`` over ``num_ctas`` CTAs.

    Replaces the outer ``blockIdx`` For nest (1D or 2D grid) with a fixed
    ``num_ctas``-CTA launch whose body strip-mines the linearized grid. Every
    other PrimFunc field — params, ret_type, buffer_map, and attrs (notably
    ``global_symbol``, which the CUDA backend requires) — is preserved, so the
    result lowers through the normal tilelang/CUDA pipeline. Returns ``None``
    when the kernel has no block For.
    """
    result = _flatten_strip_mine(prim_func, num_ctas=num_ctas)
    if result is None:
        return None
    outer, cta_var, vb_loop = result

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


def restride_threads(prim_func, *, target_threads):
    """Re-stride a kernel's ``threadIdx.x`` For to ``target_threads``.

    If the kernel's ``tx`` extent ``t`` is already ``target_threads`` the
    PrimFunc is returned unchanged. If ``t < target_threads`` the ``tx`` For is
    widened to ``target_threads`` and its body guarded with ``tx < t`` so the
    extra threads idle — bit-correct, and lets heterogeneous-thread stages fuse
    into one persistent launch. Returns ``None`` when ``t > target_threads``
    (widening would drop work) or there is no ``threadIdx.x`` For.
    """
    def _find_tx(node):
        if isinstance(node, tirx.For) and "threadIdx.x" in str(node.thread_binding):
            return node
        for attr in ("body", "block"):
            child = getattr(node, attr, None)
            if isinstance(child, tirx.SBlock):
                child = child.body
            if child is not None:
                found = _find_tx(child)
                if found is not None:
                    return found
        return None

    tx_for = _find_tx(prim_func.body)
    if tx_for is None or not isinstance(tx_for.extent, tirx.IntImm):
        return None
    t = int(tx_for.extent)
    if t == target_threads:
        return prim_func
    if t > target_threads:
        return None

    tx_var = tx_for.loop_var
    guard = tx_var < t

    def rec(node):
        if isinstance(node, tirx.For) and "threadIdx.x" in str(node.thread_binding):
            return tirx.For(
                node.loop_var,
                node.min,
                target_threads,
                node.kind,
                tirx.IfThenElse(guard, rec(node.body), None),
                thread_binding=node.thread_binding,
                annotations=node.annotations,
            )
        if isinstance(node, tirx.For):
            return tirx.For(
                node.loop_var, node.min, node.extent, node.kind, rec(node.body),
                thread_binding=node.thread_binding, annotations=node.annotations,
            )
        if isinstance(node, tirx.SBlockRealize):
            blk = node.block
            new_block = tirx.SBlock(
                blk.iter_vars, blk.reads, blk.writes, blk.name_hint, rec(blk.body),
                init=blk.init, alloc_buffers=blk.alloc_buffers,
                match_buffers=blk.match_buffers, annotations=blk.annotations,
            )
            return tirx.SBlockRealize(node.iter_values, node.predicate, new_block)
        if isinstance(node, tirx.SeqStmt):
            return tirx.SeqStmt([rec(s) for s in node])
        if isinstance(node, tirx.IfThenElse):
            return tirx.IfThenElse(
                node.condition, rec(node.then_case),
                rec(node.else_case) if node.else_case is not None else None,
            )
        return node

    new_body = rec(prim_func.body)
    return tirx.PrimFunc(
        prim_func.params,
        new_body,
        prim_func.ret_type,
        prim_func.buffer_map,
        attrs=prim_func.attrs,
    )


def _storage_sync():
    return tirx.Evaluate(
        tirx.Call(
            "int32",
            tvm.ir.Op.get("tirx.tvm_storage_sync"),
            [tirx.StringImm("shared")],
        )
    )


def merge_stages_persistent(prim_funcs, *, num_ctas):
    """Sequence ``prim_funcs`` into one persistent ``num_ctas``-CTA launch.

    Each stage is strip-mined to the shared persistent grid (its block space
    covered by virtual-block loops), and the strip-mined stage bodies are
    sequenced inside a single ``blockIdx`` For with a shared-memory barrier
    between stages. Params, buffer_map, and attrs are unioned across stages.
    All stages must share the same per-CTA thread For nest (thread re-striding
    across different thread counts is a separate pass). Returns ``None`` when
    any stage is not a simple single-block-axis launch.
    """
    if not prim_funcs:
        return None

    # Strip-mine every stage to the same persistent grid, giving each stage a
    # FRESH cta var so the arith analyzer never re-binds one var across two
    # stage guard expressions. The fresh var is bound to the shared outer
    # blockIdx var by substitution when sequencing below.
    stage_loops = []
    cta_template = None
    for idx, pf in enumerate(prim_funcs):
        axes = _block_axes(pf)
        if axes is None:
            return None
        outer = axes[0]
        # Freshen this stage's inner body (below the block For nest) so its
        # bound vars are unique across stages; the block vars become the shared
        # persistent cta var via flattening.
        freshened = _freshen_pf(pf, f"_s{idx}")
        result = _flatten_strip_mine(freshened, num_ctas=num_ctas, suffix=f"_s{idx}")
        if result is None:
            return None
        outer_t, fresh_cta, vb_loop = result
        if cta_template is None:
            cta_template = outer_t
        stage_loops.append((fresh_cta, vb_loop, outer_t))

    # The single persistent blockIdx var for the merged launch.
    outer = cta_template
    cta_var = tirx.Var("cta", outer.loop_var.dtype)

    # Sequence the virtual loops with a shared barrier between stages,
    # substituting each stage's fresh cta var with the shared blockIdx var.
    sequenced = []
    for idx, (fresh_cta, vb_loop, _) in enumerate(stage_loops):
        if idx:
            sequenced.append(_storage_sync())
        sequenced.append(tirx.stmt_functor.substitute(vb_loop, {fresh_cta: cta_var}))
    body = sequenced[0] if len(sequenced) == 1 else tirx.SeqStmt(sequenced)

    block_for = tirx.For(
        cta_var,
        0,
        num_ctas,
        outer.kind,
        body,
        thread_binding=outer.thread_binding,
        annotations=outer.annotations,
    )

    # Union the SBlock contents and PrimFunc signature across stages.
    first = prim_funcs[0].body.block
    reads, writes = [], []
    for pf in prim_funcs:
        reads.extend(pf.body.block.reads)
        writes.extend(pf.body.block.writes)
    new_block = tirx.SBlock(
        first.iter_vars,
        reads,
        writes,
        first.name_hint,
        block_for,
        alloc_buffers=first.alloc_buffers,
        annotations=first.annotations,
    )
    new_realize = tirx.SBlockRealize(
        prim_funcs[0].body.iter_values, prim_funcs[0].body.predicate, new_block
    )

    params, buffer_map = [], {}
    for pf in prim_funcs:
        for p in pf.params:
            if p not in buffer_map:
                params.append(p)
                buffer_map[p] = pf.buffer_map[p]
    return tirx.PrimFunc(
        params,
        new_realize,
        prim_funcs[0].ret_type,
        buffer_map,
        attrs=prim_funcs[0].attrs,
    )


def _rename_buffers(prim_func, suffix):
    """Rename every buffer (and its param) in ``prim_func`` with ``suffix``.

    Decode kernel templates reuse generic buffer names (``x``, ``out``, ``w``),
    so merging two stages collides on those names. Suffixing each stage's
    buffers makes the merged kernel expose every stage's buffers distinctly;
    the caller wires chained buffers by passing one tensor for aliased params.
    """
    # Build new buffers (name + suffix, fresh data var) and a var->new_param
    # mapping. TileLang lowering names each CUDA parameter from buffer.data, so
    # the data var must carry the suffixed name too.
    new_params, new_buffer_map, param_map, buffer_map_repl = [], {}, {}, {}
    for p in prim_func.params:
        buf = prim_func.buffer_map.get(p)
        if buf is None:
            new_params.append(p)
            continue
        new_data = tirx.Var(buf.name + suffix, buf.data.type_annotation)
        new_buf = tirx.Buffer(
            new_data,
            buf.dtype,
            buf.shape,
            buf.strides,
            buf.axis_separators,
            buf.elem_offset,
            buf.name + suffix,
            buf.data_alignment,
            buf.offset_factor,
            buf.buffer_type,
            buf.span,
        )
        new_param = tirx.Var(p.name + suffix, p.dtype)
        param_map[p] = new_param
        buffer_map_repl[buf] = new_buf
        new_params.append(new_param)
        new_buffer_map[new_param] = new_buf

    # Also rename internally-allocated buffers (scratch/acc in SBlock.alloc_buffers)
    # so two stages do not collide on a shared-memory buffer name (SSA violation).
    def rename_alloc(buf):
        new_data = tirx.Var(buf.name + suffix, buf.data.type_annotation)
        new_buf = tirx.Buffer(
            new_data, buf.dtype, buf.shape, buf.strides, buf.axis_separators,
            buf.elem_offset, buf.name + suffix, buf.data_alignment,
            buf.offset_factor, buf.buffer_type, buf.span,
        )
        buffer_map_repl[buf] = new_buf
        return new_buf

    def sub_bufs(node):
        if isinstance(node, (tirx.BufferLoad, tirx.BufferStore)):
            buf = buffer_map_repl.get(node.buffer, node.buffer)
            if isinstance(node, tirx.BufferLoad):
                return tirx.BufferLoad(buf, node.indices, node.predicate)
            return tirx.BufferStore(buf, node.value, node.indices, node.predicate)
        return None

    def rec_block_allocs(node):
        if isinstance(node, tirx.SBlockRealize):
            blk = node.block
            new_allocs = tuple(rename_alloc(b) for b in blk.alloc_buffers)
            new_block = tirx.SBlock(
                blk.iter_vars, blk.reads, blk.writes, blk.name_hint, blk.body,
                init=blk.init, alloc_buffers=new_allocs,
                match_buffers=blk.match_buffers, annotations=blk.annotations,
            )
            return tirx.SBlockRealize(node.iter_values, node.predicate, new_block)
        return None

    # First rename alloc_buffers declarations, then rewrite buffer uses, then
    # substitute the param vars.
    body = tirx.stmt_functor.ir_transform(prim_func.body, None, rec_block_allocs)
    body = tirx.stmt_functor.ir_transform(body, None, sub_bufs)
    body = tirx.stmt_functor.substitute(body, param_map)
    return tirx.PrimFunc(
        new_params, body, prim_func.ret_type, new_buffer_map, attrs=prim_func.attrs
    )


def build_megakernel(prim_funcs, *, num_ctas, threads, target="sm_89"):
    """Fuse ``prim_funcs`` (any per-stage thread count) into one persistent
    megakernel over ``num_ctas`` CTAs × ``threads`` threads.

    Each stage's buffers are renamed with a stage suffix (so generic template
    names do not collide), then re-strided to the common ``threads`` count
    (guarding narrower stages), then merged into the persistent launch. Returns
    ``None`` when any stage cannot be re-strided or strip-mined, or when the
    merged lowering is illegal to fuse: a merged kernel whose CUDA source
    declares any thread-local array larger than
    ``megakernel.guard.MAX_THREAD_LOCAL_ARRAY_ELEMENTS`` would make NVRTC
    register-allocation pathological and run slower than the unfused stages
    (see the guard module), so fusion is declined and the caller falls back
    to launching the original stage kernels.
    """
    prepared = []
    for idx, pf in enumerate(prim_funcs):
        renamed = _rename_buffers(pf, f"_s{idx}")
        rs = restride_threads(renamed, target_threads=threads)
        if rs is None:
            return None
        prepared.append(rs)
    merged = merge_stages_persistent(prepared, num_ctas=num_ctas)
    if merged is None:
        return None
    normalized = _normalize_param_order(merged, target=target)
    # Fusion-legality guard: reject merged kernels whose trial-lowered CUDA
    # source declares oversized thread-local arrays. The trial lower runs on
    # the merged (pre-normalization) body: tilelang preserves the PrimFunc
    # param order in its emission order, so both bodies share a structural
    # hash and this reuses the lower already cached by
    # ``_normalize_param_order`` — the check is cheap and never reaches the
    # slow NVRTC step. (Lowering again on a cache miss keeps the guard
    # correct even if that invariant ever changes.)
    _, trial = _trial_lower(merged, target)
    if trial is not None and not fusion_legal(trial[1]):
        return None
    return normalized


def build_megakernel_artifact(
    prim_funcs,
    *,
    num_ctas,
    threads,
    target,
    cache_dir,
    out_path,
    outputs=None,
    compiler=None,
    nvcc=None,
    nvrtc_home=None,
):
    """Build a fused megakernel ``.tbin`` directly from stage PrimFuncs.

    Merges ``prim_funcs`` via :func:`build_megakernel` — reusing the trial
    ``tilelang.lower`` that normalization already performs — then produces the
    artifact through the same post-lowering steps as the CUDA backend
    (``device_signature``, NVRTC/nvcc cubin compile behind the same content
    cache key, manifest assembly, zip writing) WITHOUT lowering the merged
    body a second time. The trial lower's device module and CUDA source feed
    the backend, so a warm body-hash cache builds reduction-heavy megakernels
    in seconds instead of re-lowering for minutes.

    Returns the same result dict as ``tensor.build`` (including ``outputs``
    and ``gpu_execution``); the caller wires the launch arguments.
    """
    import tilelang  # noqa: F401 — ensure the bundled TVM is importable first

    merged = build_megakernel(prim_funcs, num_ctas=num_ctas, threads=threads,
                              target=target)
    if merged is None:
        from tensor.compiler.errors import BuildError

        raise BuildError("megakernel merge failed: a stage cannot be strip-mined")
    # The trial lower runs on the param-normalized PrimFunc so the reused
    # device module and CUDA source match the artifact's emission order.
    _, trial = _trial_lower(merged, target)
    if trial is None:
        from tensor.compiler.errors import BuildError

        raise BuildError(f"megakernel trial lowering failed for target {target}")
    _, cuda_source, device_mod = trial
    from tensor.compiler.cuda.build import build_megakernel_from_lowered

    return build_megakernel_from_lowered(
        merged,
        device_mod,
        cuda_source,
        out_path,
        target=target,
        cache_dir=cache_dir,
        outputs=outputs,
        compiler=compiler,
        nvcc=nvcc,
        nvrtc_home=nvrtc_home,
    )


def _normalize_param_order(prim_func, *, target="sm_89"):
    """Reorder ``prim_func.params``/``buffer_map`` to tilelang's emission order.

    TileLang lowering derives the CUDA device-function parameter order from the
    buffer ``data`` vars in its own canonical order, which does not match the
    union order produced by merging. Rebuilding the PrimFunc with params sorted
    to match the lowered order keeps ``device_signature`` consistent. Falls back
    to the input order when lowering is unavailable.
    """
    # The merged body determines the device-emission order; reuse it when we
    # have already lowered this exact body in any prior process/run.
    _, trial = _trial_lower(prim_func, target)
    if trial is None:
        return prim_func
    lowered_names = trial[0]

    # Map buffer.data.name -> (param, buffer); order params by the lowered order.
    by_data = {}
    for p in prim_func.params:
        buf = prim_func.buffer_map.get(p)
        if buf is not None:
            by_data[str(buf.data.name)] = (p, buf)
    params, buffer_map = [], {}
    seen = set()
    for name in lowered_names:
        if name in by_data and name not in seen:
            seen.add(name)
            p, buf = by_data[name]
            params.append(p)
            buffer_map[p] = buf
    # Append any params tilelang dropped (shouldn't happen, but stay total).
    for p in prim_func.params:
        if p not in buffer_map:
            params.append(p)
            if p in prim_func.buffer_map:
                buffer_map[p] = prim_func.buffer_map[p]
    return tirx.PrimFunc(
        params, prim_func.body, prim_func.ret_type, buffer_map, attrs=prim_func.attrs
    )
