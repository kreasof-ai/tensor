"""GPU-free producer for Tensor's custom HIP SIMT profile.

The produced artifact is a normal AMDGPU ELF code object (HSACO) plus the
portable frontend IR.  It is intentionally separate from TileLang's HIP
backend: Tensor owns every tile-to-SIMT decision before HIP source emission.
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from importlib.metadata import version
from pathlib import Path
from threading import Lock

from tensor.artifacts.format import (
    FORMAT,
    FORMAT_VERSION,
    HIP_TARGETS,
    validate_hsaco,
    validate_manifest,
)
from tensor.compiler.cache import _cache_root, _cached_image, _write_cache
from tensor.compiler.errors import BuildError
from tensor.compiler.frontend.ir import _op_set
from tensor.compiler.hip.identity import lowering_hash
from tensor.compiler.hip.lowering import hip_source, lower_hip_kernel
from tensor.compiler.hip.toolchain import HipCompiler
from tensor.runtime.abi import runtime_requirement, workspace_requirement


_VERSION_LOCK = Lock()
_PACKAGE_VERSIONS = None


def _package_versions():
    # importlib.metadata discovery is not reliable under concurrent builds.
    global _PACKAGE_VERSIONS
    if _PACKAGE_VERSIONS is None:
        with _VERSION_LOCK:
            if _PACKAGE_VERSIONS is None:
                import time
                from importlib.metadata import PackageNotFoundError

                for attempt in range(5):
                    try:
                        _PACKAGE_VERSIONS = (
                            version("tilelang"),
                            version("apache-tvm-ffi"),
                        )
                        break
                    except PackageNotFoundError:
                        if attempt == 4:
                            raise
                        time.sleep(0.01)
    return _PACKAGE_VERSIONS


def build_hip(
    source_path,
    output_path,
    *,
    target=None,
    cache_dir=None,
    compiler=None,
    nvcc=None,
    nvrtc_home=None,
):
    started = time.perf_counter()
    source_path, output_path = Path(source_path), Path(output_path)
    if nvcc or nvrtc_home:
        raise BuildError(
            "HIP builds use TENSOR_HIPCC; CUDA compiler options do not apply"
        )
    if compiler not in (None, "hipcc"):
        raise BuildError("HIP builds use compiler hipcc")
    if not isinstance(target, str) or target not in HIP_TARGETS:
        if target is None:
            from tensor.providers.hip.device import Device

            try:
                with Device() as device:
                    target = device.info["arch"]
            except Exception as exc:
                raise BuildError(
                    "no HIP device found; pass --target gfx1031 for a "
                    "GPU-free build host"
                ) from exc
        if not isinstance(target, str) or target not in HIP_TARGETS:
            raise BuildError(
                "HIP target must be an exact supported AMDGPU arch, e.g. gfx1031"
            )
    if output_path.exists():
        raise BuildError(f"output already exists: {output_path}")
    if not source_path.is_file() or source_path.suffix not in (".py", ".tbin"):
        raise BuildError("source must be an existing Python file or portable .tbin")

    from tensor.artifacts.portable import preflight
    from tensor.compiler.frontend.portable import export_spec

    checked = preflight(source_path) if source_path.suffix == ".tbin" else None
    try:
        import tilelang  # noqa: F401  (registers TileLang's TIRx dialect)
        import tvm

        spec = export_spec(source_path, checked)
        if (
            not isinstance(spec, dict)
            or "kernel" not in spec
            or set(spec) - {"kernel", "outputs"}
        ):
            raise BuildError("HIP exports need kernel and optional outputs")
        kernel = spec["kernel"]
        if not isinstance(kernel, tvm.tirx.PrimFunc):
            raise BuildError("HIP export needs a TIRx PrimFunc")
        symbol = str(kernel.attrs["global_symbol"])
        frontend_ir = tvm.ir.save_json(tvm.IRModule({symbol: kernel}))
        from tensor.compiler.frontend.signature import (
            device_signature,
            frontend_arguments,
        )

        lowered_kernel = lower_hip_kernel(kernel)
        lowered_ir = tvm.ir.save_json(tvm.IRModule({symbol: lowered_kernel}))
        lowered, source = hip_source(lowered_kernel)
        symbols = {}
        arguments = frontend_arguments(lowered_kernel, symbols)
        if any(
            arg["dtype"] not in ("float16", "float32", "int32", "uint32")
            or (arg["kind"] == "scalar" and arg["dtype"] == "float16")
            for arg in arguments
        ):
            raise BuildError(
                "unsupported HIP dtype: profile accepts FP16/FP32/int32/uint32 "
                "buffers and 32-bit scalars"
            )
        if any(dtype not in ("int32", "uint32") for dtype in symbols.values()):
            raise BuildError("unsupported HIP dimension dtype")
        entrypoint, abi, launch = device_signature(
            lowered_kernel, lowered, source, symbols
        )
        outputs = spec.get("outputs", [])
        argument_names = {
            argument["name"] for argument in arguments if argument["kind"] == "buffer"
        }
        if (
            not isinstance(outputs, list)
            or any(
                not isinstance(name, str) or name not in argument_names
                for name in outputs
            )
            or len(outputs) != len(set(outputs))
        ):
            raise BuildError("outputs must be distinct kernel buffer names")
        toolchain = HipCompiler()
        tilelang_version, tvm_ffi_version = _package_versions()
        compiler_identity = {
            **toolchain.identity(target),
            "lowering": "tensor-hip-simt-v1",
            "lowering_sha256": lowering_hash(),
            "pass_config": {},
            "tilelang_version": tilelang_version,
            "tvm_ffi_version": tvm_ffi_version,
        }
        source_hash = (
            checked[0]["source_sha256"]
            if checked
            else hashlib.sha256(source_path.read_bytes()).hexdigest()
        )
        cache_identity = {
            "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frontend_sha256": hashlib.sha256(frontend_ir.encode()).hexdigest(),
            "lowered_sha256": hashlib.sha256(lowered_ir.encode()).hexdigest(),
            "arguments": arguments,
            "symbols": symbols,
            "target": target,
            "compiler": compiler_identity,
            "source_sha256": source_hash,
            "outputs": outputs,
        }
        key = hashlib.sha256(
            json.dumps(cache_identity, sort_keys=True).encode()
        ).hexdigest()
        root = _cache_root(cache_dir) / "hip"
        image = _cached_image(root, key, "hsaco")
        cache_hit = image is not None
        compile_seconds = 0.0
        if image is None:
            compile_started = time.perf_counter()
            image = toolchain.compile(source, target)
            compile_seconds = time.perf_counter() - compile_started
        try:
            validate_hsaco(image, target)
        except ValueError as exc:
            raise BuildError(f"invalid HIP code object: {exc}") from exc
        if not cache_hit:
            try:
                _write_cache(root, key, image, "hsaco")
            except OSError:
                pass
        files = {
            "kernel.hsaco": image,
            "kernel.tirx.json": frontend_ir.encode(),
        }
        manifest = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "provider": "hip",
            "kind": "hsaco",
            "target": target,
            "entrypoint": entrypoint,
            "compiler": compiler_identity,
            "runtime_abi": runtime_requirement(arguments, symbols),
            "workspace": workspace_requirement(),
            "arguments": arguments,
            "outputs": outputs,
            "symbols": symbols,
            "abi": abi,
            "launch": launch,
            "source_sha256": source_hash,
            "tilelang_version": tilelang_version,
            "tvm_ffi_version": tvm_ffi_version,
            "op_set": _op_set(frontend_ir),
            "files": {
                name: hashlib.sha256(data).hexdigest() for name, data in files.items()
            },
        }
        if checked:
            manifest["frontend_artifact_sha256"] = hashlib.sha256(
                source_path.read_bytes()
            ).hexdigest()
        validate_manifest(manifest)
    except BuildError:
        raise
    except Exception as exc:
        raise BuildError(
            f"HIP lowering failed: {type(exc).__name__}: {str(exc)[-3000:]}"
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with output_path.open("xb") as stream:
            created = True
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as bundle:
                for name, data in files.items():
                    bundle.writestr(name, data)
                bundle.writestr(
                    "manifest.json", json.dumps(manifest, sort_keys=True, indent=2)
                )
    except BaseException:
        if created:
            output_path.unlink(missing_ok=True)
        raise
    return {
        "status": "built",
        "provider": "hip",
        "compiler": "hipcc",
        "target": target,
        "path": str(output_path.resolve()),
        "bytes": output_path.stat().st_size,
        "entrypoint": entrypoint,
        "arguments": arguments,
        "seconds": time.perf_counter() - started,
        "compile_seconds": compile_seconds,
        "gpu_execution": "unverified",
        "cache_hit": cache_hit,
        "cache_key": key,
    }
