"""Read and validate Tensor executable bundles without compiler imports."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

from tensor.runtime.signature import INTEGER_TYPES, SCALAR_TYPES, validate_expression

FORMAT = "tensor.module"
FORMAT_VERSION = 3
DOMAIN_FORMAT_VERSION = 4
MAX_UNCOMPRESSED = 128 * 1024 * 1024
MAX_MANIFEST = 2 * 1024 * 1024
from tensor.runtime.cuda_target import TARGET

# AMDGPU EF_AMDGPU_MACH values from the HSA code-object ABI. A target is only
# accepted when its HSACO payload can be checked against the manifest target.
HIP_TARGETS = {
    "gfx600": 0x020,
    "gfx601": 0x021,
    "gfx700": 0x022,
    "gfx701": 0x023,
    "gfx702": 0x024,
    "gfx703": 0x025,
    "gfx704": 0x026,
    "gfx801": 0x028,
    "gfx802": 0x029,
    "gfx803": 0x02A,
    "gfx810": 0x02B,
    "gfx900": 0x02C,
    "gfx902": 0x02D,
    "gfx904": 0x02E,
    "gfx906": 0x02F,
    "gfx908": 0x030,
    "gfx909": 0x031,
    "gfx90c": 0x032,
    "gfx1010": 0x033,
    "gfx1011": 0x034,
    "gfx1012": 0x035,
    "gfx1030": 0x036,
    "gfx1031": 0x037,
    "gfx1032": 0x038,
    "gfx1033": 0x039,
    "gfx602": 0x03A,
    "gfx705": 0x03B,
    "gfx805": 0x03C,
    "gfx1035": 0x03D,
    "gfx1034": 0x03E,
    "gfx90a": 0x03F,
    "gfx940": 0x040,
    "gfx1100": 0x041,
    "gfx1013": 0x042,
    "gfx1150": 0x043,
    "gfx1103": 0x044,
    "gfx1036": 0x045,
    "gfx1101": 0x046,
    "gfx1102": 0x047,
    "gfx1200": 0x048,
    "gfx1151": 0x04A,
    "gfx941": 0x04B,
    "gfx942": 0x04C,
    "gfx1201": 0x04E,
    "gfx950": 0x04F,
    "gfx1250": 0x049,
    "gfx1152": 0x055,
    "gfx1153": 0x058,
}

HASH = re.compile(r"[0-9a-f]{64}\Z")
NAME = re.compile(r"[A-Za-z_]\w*\Z")


class ArtifactError(ValueError):
    pass


def _expression(value, symbols: dict) -> None:
    try:
        validate_expression(value, symbols)
    except (ValueError, TypeError) as exc:
        raise ArtifactError(str(exc)) from exc


def validate_manifest(manifest: object) -> dict:
    if not isinstance(manifest, dict):
        raise ArtifactError("manifest must be an object")
    revision = manifest.get("format_version")
    if (
        type(revision) is not int
        or revision not in (1, 2, FORMAT_VERSION, DOMAIN_FORMAT_VERSION)
        or manifest.get("format") != (FORMAT if revision >= 3 else "tensor.cuda")
    ):
        raise ArtifactError("unsupported Tensor artifact format/version")
    provider = manifest.get("provider", "cuda") if revision >= 3 else "cuda"
    if provider not in ("cuda", "cpu", "webgpu", "hip"):
        raise ArtifactError("unsupported runtime provider")
    if (
        manifest.get("kind")
        != {"cuda": "cubin", "cpu": "native", "webgpu": "wgsl", "hip": "hsaco"}[
            provider
        ]
    ):
        raise ArtifactError("invalid executable kind for provider")
    target = manifest.get("target")
    if not isinstance(target, str) or (
        not TARGET.fullmatch(target)
        if provider == "cuda"
        else target not in HIP_TARGETS
        if provider == "hip"
        else target
        != {"cpu": "cpu-linux-x86_64", "webgpu": "webgpu-portable-v1"}[provider]
    ):
        raise ArtifactError("invalid provider target")
    if revision >= 3:
        from tensor.runtime.abi import check_requirement, check_workspace

        try:
            check_requirement(manifest.get("runtime_abi"))
            if manifest["runtime_abi"]["minor"] >= 1 or "workspace" in manifest:
                check_workspace(manifest.get("workspace"))
            if manifest["runtime_abi"]["minor"] >= 1 and not {
                "executable_descriptors",
                "no_external_workspace",
            } <= set(manifest["runtime_abi"]["required_capabilities"]):
                raise ValueError(
                    "runtime ABI 1.1 requires executable and workspace capabilities"
                )
        except ValueError as exc:
            raise ArtifactError(str(exc)) from exc
        if "provider" not in manifest:
            raise ArtifactError("missing runtime provider")
        compiler = manifest.get("compiler")
        if (
            not isinstance(compiler, dict)
            or not isinstance(compiler.get("name"), str)
            or not isinstance(compiler.get("version"), str)
        ):
            raise ArtifactError("missing compiler provenance")
        if provider == "hip" and (
            compiler.get("name") != "hipcc"
            or compiler.get("lowering") != "tensor-hip-simt-v1"
            or compiler.get("options") != ["--genco", f"--offload-arch={target}"]
            or not isinstance(compiler.get("pass_config"), dict)
            or any(
                not isinstance(compiler.get(field), str)
                or not HASH.fullmatch(compiler[field])
                for field in ("sha256", "lowering_sha256")
            )
        ):
            raise ArtifactError("invalid HIP compiler/lowering identity")
    entrypoint = manifest.get("entrypoint")
    if not isinstance(entrypoint, str) or not NAME.fullmatch(entrypoint):
        raise ArtifactError("invalid executable entrypoint")
    symbols = manifest.get("symbols", {})
    if (
        not isinstance(symbols, dict)
        or len(symbols) > 128
        or any(
            not isinstance(name, str)
            or not NAME.fullmatch(name)
            or not isinstance(dtype, str)
            or dtype not in INTEGER_TYPES
            for name, dtype in symbols.items()
        )
    ):
        raise ArtifactError("invalid dimension symbols")
    if revision == 1 and symbols:
        raise ArtifactError("v1 artifacts cannot contain dimension symbols")
    if revision == DOMAIN_FORMAT_VERSION:
        from tensor.runtime.domain import validate_domain

        try:
            if provider != "cuda":
                raise ValueError("bounded shape artifacts currently require CUDA")
            validate_domain(manifest.get("shape_domain"), symbols)
        except (ValueError, TypeError) as exc:
            raise ArtifactError(str(exc)) from exc
    elif "shape_domain" in manifest:
        raise ArtifactError("shape domains require artifact format 4")
    launch = manifest.get("launch")
    if not isinstance(launch, dict) or set(launch) != {
        "grid",
        "block",
        "shared_memory_bytes",
    }:
        raise ArtifactError("invalid launch description")
    for field in ("grid", "block"):
        dimensions = launch[field]
        if not isinstance(dimensions, list) or len(dimensions) != 3:
            raise ArtifactError(f"{field} must contain three dimensions")
        for extent in dimensions:
            _expression(extent, symbols)
            if type(extent) is int and not 1 <= extent < (1 << 31):
                raise ArtifactError(f"{field} must have positive int32 dimensions")
            if revision == 1 and type(extent) is not int:
                raise ArtifactError("v1 launch dimensions must be static")
    block = launch["block"]
    if (
        all(type(value) is int for value in block)
        and block[0] * block[1] * block[2] > 1024
    ):
        raise ArtifactError("launch block exceeds 1024 threads")
    shared = launch["shared_memory_bytes"]
    _expression(shared, symbols)
    if (type(shared) is int and not 0 <= shared < (1 << 31)) or (
        revision == 1 and type(shared) is not int
    ):
        raise ArtifactError("invalid shared memory size")
    arguments = manifest.get("arguments")
    if not isinstance(arguments, list) or not arguments or len(arguments) > 256:
        raise ArtifactError("invalid artifact argument count")
    names = []
    buffers = set()
    for argument in arguments:
        if not isinstance(argument, dict):
            raise ArtifactError("invalid argument")
        kind = argument.get("kind", "buffer")
        fields = (
            {"name", "dtype", "shape"}
            if revision == 1
            else (
                {"kind", "name", "dtype", "shape", "alignment"}
                if kind == "buffer"
                else {"kind", "name", "dtype"}
            )
        )
        if (
            set(argument) != fields
            or kind not in ("buffer", "scalar")
            or (revision == 1 and kind != "buffer")
        ):
            raise ArtifactError("invalid argument descriptor")
        name, dtype = argument["name"], argument["dtype"]
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ArtifactError("invalid argument name")
        if not isinstance(dtype, str) or not dtype:
            raise ArtifactError("invalid argument dtype")
        if dtype not in {*SCALAR_TYPES, "float16", "bfloat16"}:
            raise ArtifactError(f"unsupported argument dtype {dtype}")
        if dtype == "bfloat16" and (
            revision < 3
            or provider != "cuda"
            or manifest["runtime_abi"]["minor"] < 3
            or "bfloat16_storage"
            not in manifest["runtime_abi"]["required_capabilities"]
        ):
            raise ArtifactError(
                "BF16 buffers require CUDA runtime ABI 1.3 and bfloat16_storage"
            )
        if kind == "scalar":
            if dtype not in SCALAR_TYPES or (
                name in symbols and symbols[name] != dtype
            ):
                raise ArtifactError("invalid scalar argument dtype")
        else:
            if name in symbols:
                raise ArtifactError("buffer and dimension names must be distinct")
            buffers.add(name)
            shape = argument["shape"]
            if not isinstance(shape, list) or not shape or len(shape) > 64:
                raise ArtifactError("invalid buffer shape")
            for extent in shape:
                _expression(extent, symbols)
                if (type(extent) is int and extent < 1) or (
                    revision == 1 and type(extent) is not int
                ):
                    raise ArtifactError("invalid buffer shape")
            if revision >= 2:
                alignment = argument["alignment"]
                if (
                    type(alignment) is not int
                    or not 1 <= alignment <= 4096
                    or alignment & (alignment - 1)
                ):
                    raise ArtifactError("invalid buffer alignment")
        names.append(name)
    if len(names) != len(set(names)):
        raise ArtifactError("duplicate argument")
    if not buffers:
        raise ArtifactError("artifact has no buffer arguments")
    outputs = manifest.get("outputs", [])
    if (
        not isinstance(outputs, list)
        or any(not isinstance(name, str) or name not in buffers for name in outputs)
        or len(outputs) != len(set(outputs))
    ):
        raise ArtifactError("invalid output names")
    if revision >= 2:
        abi = manifest.get("abi")
        if not isinstance(abi, list) or not abi or len(abi) > 256:
            raise ArtifactError("missing or invalid kernel ABI")
        frontend = {item["name"]: item for item in arguments}
        abi_names = []
        for item in abi:
            if not isinstance(item, dict) or set(item) != {"kind", "name", "dtype"}:
                raise ArtifactError("invalid kernel ABI argument")
            name, kind, dtype = item["name"], item["kind"], item["dtype"]
            if (
                not isinstance(name, str)
                or kind not in ("scalar", "buffer")
                or not isinstance(dtype, str)
            ):
                raise ArtifactError("invalid kernel ABI argument")
            original = frontend.get(name)
            if original is not None:
                if kind != original["kind"] or dtype != original["dtype"]:
                    raise ArtifactError("kernel ABI does not match frontend argument")
            elif kind != "scalar" or symbols.get(name) != dtype:
                raise ArtifactError(f"unmapped kernel ABI argument {name}")
            abi_names.append(name)
        if len(abi_names) != len(set(abi_names)) or buffers - set(abi_names):
            raise ArtifactError("duplicate or missing kernel buffer ABI argument")
    from tensor.runtime.tensor_map import validate_manifest as validate_tensor_maps
    try:
        validate_tensor_maps(manifest)
    except (ValueError, KeyError, TypeError) as exc:
        raise ArtifactError(str(exc)) from exc
    for field in ("source_sha256",):
        value = manifest.get(field)
        if not isinstance(value, str) or not HASH.fullmatch(value):
            raise ArtifactError(f"invalid {field}")
    for field in ("tilelang_version", "tvm_ffi_version"):
        if not isinstance(manifest.get(field), str) or not manifest[field]:
            raise ArtifactError(f"missing {field}")
    if not isinstance(manifest.get("op_set"), list) or any(
        not isinstance(name, str) for name in manifest["op_set"]
    ):
        raise ArtifactError("invalid frontend operator set")
    files = manifest.get("files")
    if provider == "webgpu":
        from tensor.artifacts.webgpu import validate_metadata

        try:
            validate_metadata(manifest.get("webgpu"), manifest["abi"])
            if (
                manifest["runtime_abi"]["minor"] < 2
                or "opaque_buffer_handles"
                not in manifest["runtime_abi"]["required_capabilities"]
            ):
                raise ValueError("WebGPU requires ABI 1.2 opaque buffer handles")
            if launch["grid"][2] != 1 or launch["shared_memory_bytes"] != 0:
                raise ValueError(
                    "WebGPU uses a flattened z grid and static workgroup storage"
                )
            if any(type(value) is not int for value in launch["block"]):
                raise ValueError("WebGPU needs a static workgroup size")
        except (KeyError, ValueError) as exc:
            raise ArtifactError(str(exc)) from exc
    image = {
        "cuda": "kernel.cubin",
        "cpu": "kernel.so",
        "webgpu": "kernel.wgsl",
        "hip": "kernel.hsaco",
    }[provider]
    if not isinstance(files, dict) or {image, "kernel.tirx.json"} - files.keys():
        raise ArtifactError("missing executable or frontend IR")
    for name, digest in files.items():
        if not isinstance(name, str) or not (
            name in (image, "kernel.tirx.json")
            or re.fullmatch(r"licenses/[A-Za-z0-9_.-]+", name)
        ):
            raise ArtifactError(f"invalid payload name: {name}")
        if not isinstance(digest, str) or not HASH.fullmatch(digest):
            raise ArtifactError(f"invalid payload hash: {name}")
    return manifest


def validate_hsaco(image: bytes, target: str) -> None:
    """Check the AMDGPU ELF envelope and its declared machine target."""
    if (
        len(image) < 64
        or image[:7] != b"\x7fELF\x02\x01\x01"
        or image[7] != 64  # ELFOSABI_AMDGPU_HSA
        or int.from_bytes(image[16:18], "little") not in (2, 3)
        or int.from_bytes(image[18:20], "little") != 224  # EM_AMDGPU
    ):
        raise ArtifactError("kernel.hsaco is not an AMDGPU ELF code object")
    flags = int.from_bytes(image[48:52], "little")
    if flags & 0xFF != HIP_TARGETS[target]:
        raise ArtifactError(
            f"kernel.hsaco machine does not match target {target}"
        )


def read_artifact(path: str | Path) -> tuple[dict, dict[str, bytes]]:
    """Verify all members before any binary is handed to the CUDA driver."""
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            names = [item.filename for item in members]
            if len(names) != len(set(names)) or len(names) > 1024:
                raise ArtifactError("duplicate or excessive archive members")
            if sum(item.file_size for item in members) > MAX_UNCOMPRESSED:
                raise ArtifactError("artifact exceeds the 128 MiB limit")
            if (
                "manifest.json" not in names
                or archive.getinfo("manifest.json").file_size > MAX_MANIFEST
            ):
                raise ArtifactError("missing or oversized manifest")
            manifest = validate_manifest(json.loads(archive.read("manifest.json")))
            if set(names) != {"manifest.json", *manifest["files"]}:
                raise ArtifactError("archive members do not match the manifest")
            files = {name: archive.read(name) for name in manifest["files"]}
    except (
        zipfile.BadZipFile,
        KeyError,
        json.JSONDecodeError,
        UnicodeDecodeError,
    ) as exc:
        raise ArtifactError(f"invalid artifact: {exc}") from exc
    for name, content in files.items():
        if hashlib.sha256(content).hexdigest() != manifest["files"][name]:
            raise ArtifactError(f"payload hash mismatch: {name}")
    provider = manifest.get("provider", "cuda")
    image = {
        "cuda": "kernel.cubin",
        "cpu": "kernel.so",
        "webgpu": "kernel.wgsl",
        "hip": "kernel.hsaco",
    }[provider]
    if provider == "webgpu":
        from tensor.artifacts.webgpu import reflect

        try:
            contract = reflect(
                files[image].decode("utf-8"),
                manifest["entrypoint"],
                manifest["abi"],
                manifest["launch"],
            )
            if contract != manifest["webgpu"]:
                raise ValueError(
                    "WGSL feature/binding/limit contract differs from manifest"
                )
        except (UnicodeDecodeError, ValueError) as exc:
            raise ArtifactError(str(exc)) from exc
    elif provider == "hip":
        validate_hsaco(files[image], manifest["target"])
    elif not files[image].startswith(b"\x7fELF"):
        raise ArtifactError(f"{image} is not an ELF executable")
    try:
        ir = json.loads(files["kernel.tirx.json"])
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ArtifactError(f"invalid frontend IR: {exc}") from exc
    if not isinstance(ir, dict) or "nodes" not in ir:
        raise ArtifactError("invalid frontend IR graph")
    return manifest, files
