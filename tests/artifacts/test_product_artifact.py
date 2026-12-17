"""Executable bundles fail before CUDA sees corrupt or ambiguous payloads."""

import hashlib
import json
import zipfile

import pytest

from tensor.artifacts.format import ArtifactError, read_artifact


def _bundle(path, *, corrupt=False, duplicate=False):
    files = {"kernel.cubin": b"\x7fELFtest", "kernel.tirx.json": b'{"nodes": []}'}
    manifest = {
        "format": "tensor.cuda",
        "format_version": 1,
        "kind": "cubin",
        "target": "sm_86",
        "entrypoint": "test_kernel",
        "launch": {"grid": [1, 1, 1], "block": [32, 1, 1], "shared_memory_bytes": 0},
        "arguments": [{"name": "out", "dtype": "float32", "shape": [32]}],
        "outputs": ["out"],
        "source_sha256": "0" * 64,
        "tilelang_version": "0.1.14",
        "tvm_ffi_version": "0.1.12",
        "op_set": [],
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        },
    }
    if corrupt:
        files["kernel.cubin"] = b"\x7fELFaltered"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in files.items():
            archive.writestr(name, data)
        if duplicate:
            archive.writestr("kernel.cubin", files["kernel.cubin"])


def test_product_artifact_reads_valid_payload(tmp_path):
    path = tmp_path / "valid.tbin"
    _bundle(path)
    manifest, files = read_artifact(path)
    assert manifest["target"] == "sm_86"
    assert files["kernel.cubin"].startswith(b"\x7fELF")


def test_product_artifact_rejects_corrupted_payload(tmp_path):
    path = tmp_path / "corrupt.tbin"
    _bundle(path, corrupt=True)
    with pytest.raises(ArtifactError, match="hash mismatch"):
        read_artifact(path)


def test_product_artifact_rejects_duplicate_members(tmp_path):
    path = tmp_path / "duplicate.tbin"
    with pytest.warns(UserWarning, match="Duplicate name"):
        _bundle(path, duplicate=True)
    with pytest.raises(ArtifactError, match="duplicate"):
        read_artifact(path)


def _hip_bundle(path, *, target="gfx1031", flags=0x37, compiler=None):
    image = bytearray(64)
    image[:7] = b"\x7fELF\x02\x01\x01"
    image[7] = 64  # ELFOSABI_AMDGPU_HSA
    image[16:18] = (3).to_bytes(2, "little")
    image[18:20] = (224).to_bytes(2, "little")  # EM_AMDGPU
    image[48:52] = flags.to_bytes(4, "little")
    files = {
        "kernel.hsaco": bytes(image),
        "kernel.tirx.json": b'{"nodes": []}',
    }
    compiler = compiler or {
        "name": "hipcc",
        "version": "TheRock 7.14.1",
        "sha256": "0" * 64,
        "lowering": "tensor-hip-simt-v1",
        "lowering_sha256": "1" * 64,
        "options": ["--genco", f"--offload-arch={target}"],
        "pass_config": {},
    }
    manifest = {
        "format": "tensor.module",
        "format_version": 3,
        "provider": "hip",
        "kind": "hsaco",
        "target": target,
        "entrypoint": "k",
        "compiler": compiler,
        "runtime_abi": {
            "major": 1,
            "minor": 1,
            "required_capabilities": [
                "contiguous",
                "executable_descriptors",
                "no_external_workspace",
            ],
        },
        "workspace": {"bytes": 0, "alignment": 1},
        "arguments": [
            {
                "kind": "buffer",
                "name": "out",
                "dtype": "float32",
                "shape": [1],
                "alignment": 64,
            }
        ],
        "abi": [{"kind": "buffer", "name": "out", "dtype": "float32"}],
        "symbols": {},
        "outputs": ["out"],
        "launch": {
            "grid": [1, 1, 1],
            "block": [1, 1, 1],
            "shared_memory_bytes": 0,
        },
        "source_sha256": "2" * 64,
        "tilelang_version": "0.1.14",
        "tvm_ffi_version": "0.1.12",
        "op_set": [],
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        },
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in files.items():
            archive.writestr(name, data)
    return manifest, files


def test_hip_artifact_checks_compiler_identity_and_elf_target(tmp_path):
    path = tmp_path / "hip.tbin"
    _hip_bundle(path)
    manifest, _ = read_artifact(path)
    assert manifest["provider"] == "hip"

    wrong_machine = tmp_path / "wrong-machine.tbin"
    _hip_bundle(wrong_machine, flags=0x36)
    with pytest.raises(ArtifactError, match="machine does not match"):
        read_artifact(wrong_machine)

    wrong_target = tmp_path / "wrong-target.tbin"
    _hip_bundle(wrong_target, target="gfx1030")
    with pytest.raises(ArtifactError, match="machine does not match"):
        read_artifact(wrong_target)

    wrong_compiler = tmp_path / "wrong-compiler.tbin"
    compiler = {
        "name": "hipcc",
        "version": "TheRock 7.14.1",
        "sha256": "0" * 64,
        "lowering": "tilelang-hip",
        "lowering_sha256": "1" * 64,
        "options": ["--genco", "--offload-arch=gfx1031"],
        "pass_config": {},
    }
    _hip_bundle(wrong_compiler, compiler=compiler)
    with pytest.raises(ArtifactError, match="compiler/lowering identity"):
        read_artifact(wrong_compiler)
