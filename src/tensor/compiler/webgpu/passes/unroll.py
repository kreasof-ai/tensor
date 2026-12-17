"""Explicit-unroll lowering for WebGPU kernels."""
from __future__ import annotations

from tensor.compiler.simt.unroll import lower_explicit_unroll as _lower


def lower_explicit_unroll(kernel):
    return _lower(kernel, namespace="tensor.webgpu", label="WebGPU")
