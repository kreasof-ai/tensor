"""Tensor-owned HIP/SIMT lowering.

This deliberately does not use TileLang's HIP backend or HIP template library.
Tile operations are first lowered by Tensor's shared SIMT passes, then emitted as
plain HIP C++ for an explicitly supported subset.
"""

from __future__ import annotations

import re

from tensor.compiler.errors import BuildError
from tensor.compiler.simt.barriers import verify_uniform_barriers
from tensor.compiler.simt.lowering import lower_simt_gemm
from tensor.compiler.simt.unroll import lower_explicit_unroll

HIP_TARGET = re.compile(r"gfx[0-9a-z]+\Z")

_UNSUPPORTED_SOURCE = re.compile(
    r"\btl::|tl_templates|__nv_|\bnv_|\bcuda[A-Za-z_]|cuda::|__cuda|CUDA_|"
    r"CUtensorMap|__grid_constant__|cooperative_groups|\bwmma::|\bnvcuda::|"
    r"\bhipblas|\brocblas|\b__asm(?:__)?\b|"
    r"\basm\s*(?:\(|(?:__)?volatile(?:__)?\b)|"
    r"cp\.async|mbarrier|ldmatrix|stmatrix|"
    r"(?i:\bwgmma\b|\bmfma\b)|\bmm[aA]\.|\btcgen05\b|"
    r"tensormap|(?i:tensor_?map|\btma\b)"
)

_HEADER = """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#ifndef TENSOR_HIP_TYPES
#define TENSOR_HIP_TYPES
typedef _Float16 half_t;
typedef __hip_bfloat16 bfloat16_t;
#endif

__device__ __forceinline__ unsigned int tensor_pack_half2(
    __half lo, __half hi) {
    return ((unsigned int)__half_as_ushort(lo))
        | ((unsigned int)__half_as_ushort(hi) << 16);
}

__device__ __forceinline__ float tensor_unpack_f16(unsigned int bits) {
    __half_raw raw;
    raw.x = (unsigned short)(bits & 0xffffu);
    return __half2float(__half(raw));
}

__device__ __forceinline__ unsigned int tensor_byte_align_u32(
    unsigned int lo, unsigned int hi, unsigned int byte) {
    unsigned int shift = (byte & 3u) * 8u;
    return shift == 0u ? lo : ((lo >> shift) | (hi << (32u - shift)));
}

// Generic scalar/vector helpers used by portable TileLang extern calls.
typedef float f32;
template <typename T>
struct vec4 {
    T x, y, z, w;
    __device__ __forceinline__ vec4(T x_, T y_, T z_, T w_)
        : x(x_), y(y_), z(z_), w(w_) {}
    __device__ __forceinline__ vec4(T value)
        : x(value), y(value), z(value), w(value) {}
};
typedef vec4<float> float32x4;

template <typename T>
struct vec2 {
    T x, y;
    __device__ __forceinline__ vec2(T x_, T y_) : x(x_), y(y_) {}
    __device__ __forceinline__ vec2(T value) : x(value), y(value) {}
};
typedef vec2<float> float32x2;
typedef __half f16;
typedef vec2<f16> float16x2;

__device__ __forceinline__ float dot(float32x4 a, float32x4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float dot(float32x2 a, float32x2 b) {
    return a.x * b.x + a.y * b.y;
}

__device__ __forceinline__ float dot(float16x2 a, float16x2 b) {
    return __half2float(a.x) * __half2float(b.x)
        + __half2float(a.y) * __half2float(b.y);
}

__device__ __forceinline__ f16 fma(f16 a, f16 b, f16 c) {
    return __float2half_rn(
        __fmaf_rn(__half2float(a), __half2float(b), __half2float(c)));
}

__device__ __forceinline__ float16x2 fma(
    float16x2 a, float16x2 b, float16x2 c) {
    return float16x2(
        __float2half_rn(__fmaf_rn(
            __half2float(a.x), __half2float(b.x), __half2float(c.x))),
        __float2half_rn(__fmaf_rn(
            __half2float(a.y), __half2float(b.y), __half2float(c.y))));
}

__device__ __forceinline__ unsigned int tensor_subgroup_size() {
    return (unsigned int)warpSize;
}

__device__ __forceinline__ float subgroupShuffleXor(
    float value, unsigned int lane_mask) {
    return __shfl_xor(value, (int)lane_mask);
}

__device__ __forceinline__ int subgroupShuffleXor(
    int value, unsigned int lane_mask) {
    return __shfl_xor(value, (int)lane_mask);
}

__device__ __forceinline__ unsigned int subgroupShuffleXor(
    unsigned int value, unsigned int lane_mask) {
    return __shfl_xor(value, (int)lane_mask);
}
__device__ __forceinline__ float subgroupShuffle(
    float value, unsigned int lane) {
    return __shfl(value, (int)lane);
}

__device__ __forceinline__ int subgroupShuffle(
    int value, unsigned int lane) {
    return __shfl(value, (int)lane);
}

__device__ __forceinline__ unsigned int subgroupShuffle(
    unsigned int value, unsigned int lane) {
    return __shfl(value, (int)lane);
}
__device__ __forceinline__ float subgroupAdd(float value) {
    for (unsigned int stride = warpSize / 2; stride; stride >>= 1) {
        value += __shfl_xor(value, (int)stride);
    }
    return value;
}

__device__ __forceinline__ int subgroupAdd(int value) {
    for (unsigned int stride = warpSize / 2; stride; stride >>= 1) {
        value += __shfl_xor(value, (int)stride);
    }
    return value;
}

__device__ __forceinline__ float subgroupMax(float value) {
    for (unsigned int stride = warpSize / 2; stride; stride >>= 1) {
        value = fmaxf(value, __shfl_xor(value, (int)stride));
    }
    return value;
}

__device__ __forceinline__ unsigned int pack2x16float(float32x2 value) {
    return (unsigned int)__half_as_ushort(__float2half_rn(value.x))
        | ((unsigned int)__half_as_ushort(__float2half_rn(value.y)) << 16);
}

__device__ __forceinline__ unsigned int pack2x16float(float2 value) {
    return (unsigned int)__half_as_ushort(__float2half_rn(value.x))
        | ((unsigned int)__half_as_ushort(__float2half_rn(value.y)) << 16);
}

__device__ __forceinline__ float tensor_dot2_f16_add(
    unsigned int left, unsigned int right, float accumulator) {
    return accumulator
        + tensor_unpack_f16(left) * tensor_unpack_f16(right)
        + tensor_unpack_f16(left >> 16) * tensor_unpack_f16(right >> 16);
}

__device__ __forceinline__ float16x2 tensor_fma2_f16_vec(
    unsigned int left, unsigned int right, float16x2 accumulator) {
    return float16x2(
        __float2half_rn(fmaf(
            tensor_unpack_f16(left), tensor_unpack_f16(right),
            __half2float(accumulator.x))),
        __float2half_rn(fmaf(
            tensor_unpack_f16(left >> 16), tensor_unpack_f16(right >> 16),
            __half2float(accumulator.y))));
}

__device__ __forceinline__ float tensor_sum2_f16_vec(float16x2 value) {
    return __half2float(value.x) + __half2float(value.y);
}

__device__ __forceinline__ float tensor_sum2_f16_vec(uint1 value) {
    return tensor_unpack_f16(value.x) + tensor_unpack_f16(value.x >> 16);
}

__device__ __forceinline__ float tensor_dot2_f16_add(
    uint1 left, uint1 right, float accumulator) {
    return accumulator
        + tensor_unpack_f16(left.x) * tensor_unpack_f16(right.x)
        + tensor_unpack_f16(left.x >> 16) * tensor_unpack_f16(right.x >> 16);
}

__device__ __forceinline__ int tensor_dot4_i8(
    unsigned int left, unsigned int right) {
#if defined(__gfx1031__)
    int total = 0;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %0"
        : "+v"(total)
        : "v"(left), "v"(right));
    return total;
#else
    int total = 0;
    for (unsigned int i = 0; i < 4; ++i) {
        const signed char a = (signed char)((left >> (i * 8)) & 0xffu);
        const signed char b = (signed char)((right >> (i * 8)) & 0xffu);
        total += (int)a * (int)b;
    }
    return total;
#endif
}

__device__ __forceinline__ int dot4I8Packed(
    unsigned int left, unsigned int right) {
    return tensor_dot4_i8(left, right);
}

template <typename To, typename From>
__device__ __forceinline__ To bitcast(From value) {
    static_assert(sizeof(To) == sizeof(From), "bitcast requires equal sizes");
    return __builtin_bit_cast(To, value);
}

__device__ __forceinline__ float tensor_round_f32(float value) {
    asm volatile("" : "+v"(value));
    return value;
}
"""

def lower_hip_kernel(kernel):
    """Lower portable tile ops into the explicit SIMT subset used by HIP."""
    cuda_attrs = [
        str(name)
        for name in kernel.attrs.keys()  # noqa: SIM118 - DictAttrs iterates by key only
        if str(name).startswith("tensor.cuda.")
    ]
    if cuda_attrs:
        raise BuildError(
            "HIP lowering rejects CUDA-specific schedule attributes: "
            + ", ".join(sorted(cuda_attrs))
        )
    kernel = lower_simt_gemm(
        kernel,
        namespace="tensor.hip",
        prefix="hip",
        label="HIP",
        flatten_grid_z=False,
    )
    return lower_explicit_unroll(kernel, namespace="tensor.hip", label="HIP")


def check_hip_source(source):
    """Reject residual CUDA/TileLang/PTX constructs outside the SIMT subset."""
    if _UNSUPPORTED_SOURCE.search(source):
        raise BuildError(
            "HIP lowering found an unsupported CUDA/TileLang construct; "
            "only the explicit Tensor SIMT profile is supported"
        )
    return source


def _repair_vector_extern_components(source):
    """Work around TVM's CUDA printer splitting vector extern assignments.

    For a vector-returning extern call TVM emits one assignment per component
    but repeats the full vector expression. HIP's C++ types make that invalid;
    append the component selector to each right-hand side.
    """
    pattern = re.compile(
        r"^(\s*)([A-Za-z_]\w*)\.([xyzw]) = (vec[24]<(?:f32|f16)>\(.*\));\s*$",
        re.MULTILINE,
    )
    source = pattern.sub(
        lambda match: (
            f"{match.group(1)}{match.group(2)}.{match.group(3)} = "
            f"{match.group(4)}.{match.group(3)};"
        ),
        source,
    )
    reinterpret = re.compile(
        r"^(\s*)(\(\((?:half2|float2)\*\)\(&\(\w+\.[xy]\)\)\)->)([xy]) = "
        r"(vec2<(?:f32|f16)>\(.*\));\s*$",
        re.MULTILINE,
    )
    return reinterpret.sub(
        lambda match: (
            f"{match.group(1)}{match.group(2)}{match.group(3)} = "
            f"{match.group(4)}.{match.group(3)};"
        ),
        source,
    )


def _drop_misplaced_unroll_pragmas(source):
    """Remove pragmas that HIP's front end rejects before declarations.

    CUDA accepts a stray unroll pragma before a declaration in branches emitted
    by the generic SIMT printer; HIP requires the pragma to immediately precede
    the loop. Valid loop pragmas remain intact.
    """
    lines = source.splitlines(keepends=True)
    result = []
    for index, line in enumerate(lines):
        if line.strip() != "#pragma unroll":
            result.append(line)
            continue
        following = index + 1
        while following < len(lines) and not lines[following].strip():
            following += 1
        if following < len(lines) and lines[following].lstrip().startswith("for"):
            result.append(line)
    return "".join(result)


def hip_source(kernel):
    """Emit HIP C++ for an already-SIMT-lowered kernel.

    Tensor uses TVM's scalar CUDA source printer only as a generic SIMT printer;
    TileLang's HIP backend and CUDA/TileLang template headers are not used.
    The resulting source is checked for leftover template or CUDA constructs.
    """
    from tensor.compiler.cuda.lowering import emit_cuda

    lowered, source = emit_cuda(kernel, "sm_86")
    source = re.sub(
        r"^\s*#include <tl_templates/[^>]+>\s*$",
        "",
        source,
        flags=re.MULTILINE,
    )
    source = re.sub(
        r"^\s*#include <cuda_fp16\.h>\s*$",
        "#include <hip/hip_fp16.h>",
        source,
        flags=re.MULTILINE,
    )
    source = re.sub(
        r"^\s*#include <cuda_bf16\.h>\s*$",
        "#include <hip/hip_bf16.h>",
        source,
        flags=re.MULTILINE,
    )
    source = re.sub(
        r"^\s*#include <cuda_fp8\.h>\s*$",
        "#include <hip/hip_fp8.h>",
        source,
        flags=re.MULTILINE,
    )
    source = re.sub(r"^\s*#include <cuda\.h>\s*$", "", source, flags=re.MULTILINE)
    source = source.replace("__pack_half2(", "tensor_pack_half2(")
    source = source.replace("__nv_fp8_e4m3", "__hip_fp8_e4m3")
    source = source.replace("__nv_fp8_storage_t", "__hip_fp8_storage_t")
    source = source.replace("__nv_cvt_float2_to_fp8x2", "__hip_cvt_float2_to_fp8x2")
    source = source.replace("__NV_SATFINITE", "__HIP_SATFINITE")
    source = source.replace("__NV_E4M3", "__HIP_E4M3")
    source = _repair_vector_extern_components(source)
    source = _drop_misplaced_unroll_pragmas(source)
    check_hip_source(source)
    for function in lowered.device_mod.functions.values():
        verify_uniform_barriers(function, label="HIP")
    return lowered, _HEADER + source
