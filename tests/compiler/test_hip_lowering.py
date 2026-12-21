"""Custom HIP/SIMT lowering checks (compiler-only unless TENSOR_HIPCC is set)."""

import os
from pathlib import Path

import pytest

from tensor.compiler.errors import BuildError
from tensor.compiler.frontend.portable import export_spec
from tensor.compiler.hip.lowering import (
    check_hip_source,
    hip_source,
    lower_hip_kernel,
)

ROOT = Path(__file__).resolve().parents[2]
HIPCC = pytest.mark.skipif(
    not os.environ.get("TENSOR_HIPCC"),
    reason="set TENSOR_HIPCC to build and execute HIP code objects",
)


def test_hip_drops_only_misplaced_unroll_pragmas():
    from tensor.compiler.hip.lowering import _drop_misplaced_unroll_pragmas

    source = """#pragma unroll
int declaration;
#pragma unroll
for (int i = 0; i < 4; ++i) {}
"""
    repaired = _drop_misplaced_unroll_pragmas(source)
    assert (
        repaired == "int declaration;\n#pragma unroll\nfor (int i = 0; i < 4; ++i) {}\n"
    )


@pytest.mark.parametrize(
    "example",
    [
        "elementwise.py",
        "dynamic_affine.py",
        "webgpu_gemm.py",
        "dynamic_gemm.py",
        "flash_attention.py",
    ],
)
def test_hip_lowering_emits_plain_simt_without_tilelang_hip(example):
    kernel = export_spec(ROOT / "examples" / example, None)["kernel"]
    lowered = lower_hip_kernel(kernel)
    _, source = hip_source(lowered)
    assert "tl::" not in source
    assert "tl_templates" not in source
    assert "__nv_" not in source
    assert 'extern "C" __global__' in source
    assert "hip/hip_runtime.h" in source


def test_hip_lowering_preserves_batch_z_and_uses_hip_names(tmp_path):
    from tensor.compiler.frontend.signature import device_signature, frontend_arguments

    source = (ROOT / "examples" / "flash_attention.py").read_text()
    source = source.replace("BATCH = 1", "BATCH = 2")
    path = tmp_path / "attention.py"
    path.write_text(source)
    kernel = export_spec(path, None)["kernel"]
    lowered = lower_hip_kernel(kernel)
    lowered_ir, text = hip_source(lowered)
    symbols = {}
    frontend_arguments(lowered, symbols)
    _, _abi, launch = device_signature(lowered, lowered_ir, text, symbols)
    assert launch["grid"][2] == 2
    assert "hip_" in text


def test_hip_lowering_rejects_cuda_schedule_attributes():
    kernel = export_spec(ROOT / "examples" / "elementwise.py", None)["kernel"]
    kernel = kernel.with_attr("tensor.cuda.gemm_mode", "mma")
    with pytest.raises(BuildError, match="CUDA-specific"):
        lower_hip_kernel(kernel)


def test_hip_vector_extern_component_repair():
    from tensor.compiler.hip.lowering import _repair_vector_extern_components

    source = """float4 __1;
__1.x = vec4<f32>(a, b, c, d);
__1.y = vec4<f32>(a, b, c, d);
__1.z = vec4<f32>(a, b, c, d);
__1.w = vec4<f32>(a, b, c, d);
"""
    repaired = _repair_vector_extern_components(source)
    assert "vec4<f32>(a, b, c, d).x;" in repaired
    assert "vec4<f32>(a, b, c, d).y;" in repaired
    assert "vec4<f32>(a, b, c, d).z;" in repaired
    assert "vec4<f32>(a, b, c, d).w;" in repaired

    half = "    ((half2*)(&(__1.x)))->x = vec2<f16>(value);\n"
    assert _repair_vector_extern_components(half).endswith("vec2<f16>(value).x;")


def test_hip_header_has_portable_extern_helpers():
    kernel = export_spec(ROOT / "examples" / "elementwise.py", None)["kernel"]
    _, source = hip_source(lower_hip_kernel(kernel))
    for helper in (
        "tensor_unpack_f16",
        "tensor_byte_align_u32",
        "tensor_subgroup_size",
        "subgroupShuffleXor",
        "subgroupShuffle",
        "subgroupAdd",
        "subgroupMax",
        "float32x4",
        "float32x2",
        "float16x2",
        "dot4I8Packed",
        "tensor_sum2_f16_vec",
        "bitcast",
    ):
        assert helper in source


@pytest.mark.parametrize(
    "source",
    [
        'extern "C" __global__ void k() { asm volatile("s_nop 0"); }',
        'extern "C" __global__ void k() { __asm__("s_nop 0"); }',
        "void f() { cudaMemcpyAsync(nullptr, nullptr, 0, nullptr); }",
        "void f() { cooperative_groups::this_grid().sync(); }",
        "void f() { wmma::fragment<int, 16, 16, 16, half, wmma::row_major> f; }",
        "void f() { __nv_fp8_e4m3 value; }",
        "void f() { tl::gemm_ss(nullptr, nullptr); }",
    ],
)
def test_hip_rejects_cuda_templates_and_inline_ptx(source):
    with pytest.raises(BuildError, match="unsupported CUDA/TileLang"):
        check_hip_source(source)


@HIPCC
def test_custom_hip_build_produces_valid_hsaco_artifact(tmp_path):
    import tensor as tx
    from tensor.artifacts.format import read_artifact

    output = tmp_path / "gemm.tbin"
    result = tx.build(
        ROOT / "examples" / "webgpu_gemm.py",
        output,
        provider="hip",
        target="gfx1031",
        cache_dir=tmp_path / "cache",
    )
    assert result["provider"] == "hip"
    assert result["cache_hit"] is False
    manifest, files = read_artifact(output)
    assert manifest["kind"] == "hsaco"
    assert manifest["compiler"]["lowering"] == "tensor-hip-simt-v1"
    assert manifest["compiler"]["options"] == [
        "--genco",
        "--offload-arch=gfx1031",
    ]
    assert files["kernel.hsaco"].startswith(b"\x7fELF")
    assert files["kernel.hsaco"] != b""

    repeated = tmp_path / "gemm-cached.tbin"
    cached = tx.build(
        ROOT / "examples" / "webgpu_gemm.py",
        repeated,
        provider="hip",
        target="gfx1031",
        cache_dir=tmp_path / "cache",
    )
    assert cached["cache_hit"] is True
    _, cached_files = read_artifact(repeated)
    assert cached_files["kernel.hsaco"] == files["kernel.hsaco"]

    rebuilt = tmp_path / "rebuilt.tbin"
    tx.build(
        output,
        rebuilt,
        provider="hip",
        target="gfx1031",
        cache_dir=tmp_path / "cache",
    )
    _, rebuilt_files = read_artifact(rebuilt)
    assert rebuilt_files["kernel.hsaco"] == files["kernel.hsaco"]


@HIPCC
def test_hip_build_rejects_unknown_target(tmp_path):
    import tensor as tx

    with pytest.raises(BuildError, match="target"):
        tx.build(
            ROOT / "examples" / "elementwise.py",
            tmp_path / "bad.tbin",
            provider="hip",
            target="gfx9999",
            cache_dir=tmp_path / "cache",
        )
    assert not (tmp_path / "bad.tbin").exists()
