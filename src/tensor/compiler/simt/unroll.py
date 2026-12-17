"""Bounded explicit-unroll lowering shared by SIMT backends."""

from __future__ import annotations


def lower_explicit_unroll(kernel, *, namespace="tensor.webgpu", label="WebGPU"):
    """Expand explicitly marked bounded T.unroll loops before code generation."""
    import tvm

    mode = str(kernel.attrs.get(namespace + ".loop_unroll", "none"))
    if mode not in ("none", "explicit"):
        raise ValueError(f"invalid {label} loop unroll mode")
    if mode == "none":
        return kernel
    ir = tvm.tirx

    def check(node):
        if (
            isinstance(node, ir.For)
            and node.kind == ir.ForKind.UNROLLED
            and (
                not isinstance(node.extent, ir.IntImm)
                or not 0 <= int(node.extent) <= 16
            )
        ):
            raise ValueError(
                f"explicit {label} unroll requires a static extent at most 16"
            )

    ir.stmt_functor.post_order_visit(kernel.body, check)
    name = str(kernel.attrs["global_symbol"])
    return ir.transform.UnrollLoop()(tvm.IRModule({name: kernel}))[name]
