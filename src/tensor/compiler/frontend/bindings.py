"""Explicit materialization of scalar bindings before TileLang layout inference."""


def materialize_indices(kernel, names):
    """Keep selected integer expressions local instead of repeatedly inlining them.

    Use for dynamic loop bounds reused in many addresses and predicates. Each
    value is evaluated at its original binding, once per thread, in its original
    dtype. The resulting storage is part of the exported frontend IR.
    """
    from tvm import tirx as ir

    names = frozenset(names)

    def rewrite(node):
        if not isinstance(node, ir.Bind) or node.var.name not in names:
            return None
        if str(node.var.dtype) not in ("int32", "int64"):
            raise ValueError("index bindings must be scalar int32 or int64")
        local = ir.decl_buffer(
            (1,), node.var.dtype, name=node.var.name + "_local", scope="local.var"
        )
        return ir.SeqStmt([
            ir.AllocBuffer(local),
            ir.BufferStore(local, node.value, [0]),
            ir.Bind(node.var, local[0]),
        ])

    return kernel.with_body(ir.stmt_functor.ir_transform(kernel.body, None, rewrite))
