"""Matmul lowering for WebGPU kernels.

The tile-to-SIMT transformation is shared with other SIMT backends; this wrapper
binds WebGPU's attribute namespace, generated names, and flattened z grid.
"""
from __future__ import annotations

from tensor.compiler.simt.lowering import lower_simt_gemm as _lower


def lower_simt_gemm(kernel):
    return _lower(
        kernel,
        namespace="tensor.webgpu",
        prefix="wgpu",
        label="WebGPU",
        flatten_grid_z=True,
    )
