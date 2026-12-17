"""Barrier checks for WebGPU kernels."""
from __future__ import annotations

from tensor.compiler.simt.barriers import verify_uniform_barriers as _verify


def verify_uniform_barriers(function):
    return _verify(function, label="WebGPU")
