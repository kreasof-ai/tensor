"""AMD HIP runtime provider for Tensor's custom HSACO artifacts."""

from __future__ import annotations

import ctypes as c
import os
import shutil
from pathlib import Path

from tensor.artifacts.format import ArtifactError, read_artifact
from tensor.runtime.abi import CAPABILITIES, StreamDescriptor, check_requirement
from tensor.runtime.buffer import Buffer
from tensor.runtime.errors import TensorRuntimeError
from tensor.runtime.event import Event
from tensor.runtime.executable import Executable
from tensor.runtime.session import Session


class HipError(TensorRuntimeError):
    pass


def _runtime_candidates():
    configured = os.environ.get("TENSOR_HIP_RUNTIME")
    if configured:
        yield Path(configured)
    roots = [
        os.environ.get("TENSOR_HIP_HOME"),
        os.environ.get("HIP_PATH"),
        os.environ.get("ROCM_PATH"),
    ]
    hipcc = os.environ.get("TENSOR_HIPCC") or shutil.which("hipcc")
    if hipcc:
        root = Path(hipcc).resolve().parent.parent
        roots.extend(
            [
                root / "Lib" / "site-packages" / "_rocm_sdk_core",
                root / "_rocm_sdk_core",
            ]
        )
        roots.extend(root.glob("lib/python*/site-packages/_rocm_sdk_core"))
    names = (
        ("amdhip64_7.dll", "amdhip64.dll")
        if os.name == "nt"
        else ("libamdhip64.so", "libamdhip64.so.7")
    )
    for root in roots:
        if not root:
            continue
        root = Path(root)
        layouts = [
            root,
            root / "bin",
            root / "lib",
            root / "lib64",
            root / "_rocm_sdk_core" / "bin",
            root / "_rocm_sdk_core" / "lib",
            root / "Lib" / "site-packages" / "_rocm_sdk_core" / "bin",
            root / "Lib" / "site-packages" / "_rocm_sdk_core" / "lib",
            root / "lib" / "site-packages" / "_rocm_sdk_core" / "bin",
            root / "lib" / "site-packages" / "_rocm_sdk_core" / "lib",
        ]
        for package in root.glob("lib/python*/site-packages/_rocm_sdk_core"):
            layouts.extend((package / "bin", package / "lib"))
        for directory in layouts:
            for name in names:
                yield directory / name


def _load_runtime():
    errors = []
    for candidate in _runtime_candidates():
        if not candidate.is_file():
            continue
        try:
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(candidate.parent))
                sibling = candidate.parent.parent.parent / "_rocm_sdk_libraries" / "bin"
                if sibling.is_dir():
                    os.add_dll_directory(str(sibling))
            return (
                c.WinDLL(str(candidate)) if os.name == "nt" else c.CDLL(str(candidate))
            )
        except OSError as exc:
            errors.append(f"{candidate}: {exc}")
    raise HipError(
        "HIP runtime unavailable; set TENSOR_HIP_RUNTIME or TENSOR_HIP_HOME "
        f"({'; '.join(errors) if errors else 'no candidates found'})"
    )


class _Driver:
    def __init__(self):
        self.lib = _load_runtime()
        ptr, integer, uint, size = c.c_void_p, c.c_int, c.c_uint, c.c_size_t
        signatures = {
            "hipInit": [uint],
            "hipGetDeviceCount": [c.POINTER(integer)],
            "hipSetDevice": [integer],
            "hipDeviceGetName": [ptr, integer, integer],
            "hipGetDevicePropertiesR0600": [ptr, integer],
            "hipDeviceSynchronize": [],
            "hipStreamSynchronize": [ptr],
            "hipStreamCreate": [c.POINTER(ptr), uint],
            "hipStreamDestroy": [ptr],
            "hipMalloc": [c.POINTER(ptr), size],
            "hipFree": [ptr],
            "hipMemcpyHtoD": [ptr, ptr, size],
            "hipMemcpyDtoH": [ptr, ptr, size],
            "hipMemcpyDtoD": [ptr, ptr, size],
            "hipMemcpyDtoDAsync": [ptr, ptr, size, ptr],
            "hipMemsetD8Async": [ptr, c.c_ubyte, size, ptr],
            "hipModuleLoadData": [c.POINTER(ptr), ptr],
            "hipModuleUnload": [ptr],
            "hipModuleGetFunction": [c.POINTER(ptr), ptr, c.c_char_p],
            "hipModuleLaunchKernel": [
                ptr,
                uint,
                uint,
                uint,
                uint,
                uint,
                uint,
                uint,
                ptr,
                c.POINTER(ptr),
                c.POINTER(ptr),
            ],
            "hipEventCreate": [c.POINTER(ptr), uint],
            "hipEventRecord": [ptr, ptr],
            "hipEventSynchronize": [ptr],
            "hipEventDestroy": [ptr],
            "hipStreamWaitEvent": [ptr, ptr, uint],
        }
        for name, args in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = args
            function.restype = integer
        self.call("hipInit", 0)

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise HipError(f"{name} failed with HIP error {code}")
        return code


class Device(Session):
    device_type = 10  # DLPack kDLROCM
    error = HipError
    capabilities = CAPABILITIES | {"events", "async_launch"}

    def __init__(self, ordinal=0, *, stream=None):
        if stream is not None:
            raise ValueError("HIP provider currently uses its default stream")
        if type(ordinal) is not int or ordinal < 0:
            raise ValueError("HIP ordinal must be a non-negative integer")
        self.driver = _Driver()
        count = c.c_int()
        self.driver.call("hipGetDeviceCount", c.byref(count))
        if ordinal >= count.value:
            raise HipError(f"HIP device {ordinal} unavailable ({count.value} detected)")
        self.ordinal = ordinal
        name = c.create_string_buffer(256)
        self.driver.call("hipDeviceGetName", name, len(name), ordinal)
        # hipGetDevicePropertiesR0600 uses the versioned R0600 layout. gcnArchName
        # starts at offset 1160 in that 1472-byte structure; the versioned entry
        # point keeps this stable even when later ROCm releases append fields.
        properties = c.create_string_buffer(1472)
        self.driver.call("hipGetDevicePropertiesR0600", properties, ordinal)
        arch = properties.raw[1160:1416].split(b"\0", 1)[0].decode(errors="replace")
        arch = arch.split(":", 1)[0]
        self.info = {
            "ordinal": ordinal,
            "provider": "hip",
            "name": name.value.decode(errors="replace"),
            "arch": arch,
        }
        self.limits = {
            "grid": [2147483647, 65535, 65535],
            "block": [1024, 1024, 1024],
            "threads": 1024,
            "shared_memory_bytes": 65536,
        }
        self._buffers = set()
        self._modules = []
        self._events = set()
        self._generation = 0
        self._open = False
        self.stream = c.c_void_p()

    def __enter__(self):
        if self._open:
            raise self.error("device session is already open")
        self.driver.call("hipSetDevice", self.ordinal)
        self._generation += 1
        self.driver.call("hipStreamCreate", c.byref(self.stream), 0)
        self._start_session()
        self._open = True
        return self

    def _check(self):
        if not self._open:
            raise self.error("HIP device session is closed")

    def stream_descriptor(self):
        return StreamDescriptor(self.device_type, self.ordinal, 0)

    def synchronize(self):
        self._check()
        self.driver.call("hipDeviceSynchronize")

    def empty(self, shape, dtype="float32"):
        self._check()
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if not shape or any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("buffer shape must contain positive integers")
        from tensor.runtime.dtypes import dtype as normalize_dtype

        dtype = normalize_dtype(dtype)
        nbytes = dtype.itemsize
        for extent in shape:
            nbytes *= extent
        pointer = c.c_void_p()
        self.driver.call("hipMalloc", c.byref(pointer), nbytes)
        buffer = Buffer(self, pointer.value, shape, dtype)
        self._buffers.add(buffer)
        return buffer

    def from_numpy(self, array, dtype=None):
        import numpy as np

        host = np.ascontiguousarray(array, dtype=dtype)
        buffer = self.empty(host.shape, host.dtype)
        try:
            self.driver.call(
                "hipMemcpyHtoD",
                buffer.pointer,
                c.c_void_p(host.ctypes.data),
                host.nbytes,
            )
            return buffer
        except BaseException:
            buffer.release()
            raise

    def from_dlpack(self, source):
        raise BufferError("HIP provider does not yet import DLPack buffers")

    def full(self, shape, fill_value, dtype="float32"):
        import numpy as np

        return self.from_numpy(np.full(shape, fill_value, dtype=dtype))

    def zeros(self, shape, dtype="float32"):
        buffer = self.empty(shape, dtype)
        try:
            self.driver.call("hipMemsetD8Async", buffer.pointer, 0, buffer.nbytes, self.stream)
            return buffer
        except BaseException:
            buffer._dispose()
            raise

    def ones(self, shape, dtype="float32"):
        return self.full(shape, 1, dtype)

    def randn(self, shape, dtype="float32", *, seed=None):
        import numpy as np

        return self.from_numpy(
            np.random.default_rng(seed).standard_normal(shape).astype(dtype)
        )

    def arange(self, stop, dtype="float32"):
        import numpy as np

        return self.from_numpy(np.arange(stop, dtype=dtype))

    def _download(self, buffer):
        import numpy as np

        result = np.empty(buffer.shape, dtype=buffer.dtype)
        self.driver.call(
            "hipMemcpyDtoH",
            c.c_void_p(result.ctypes.data),
            buffer.pointer,
            buffer.nbytes,
        )
        return result

    def _copy(self, destination, source):
        if destination.pointer != source.pointer:
            self.driver.call(
                "hipMemcpyDtoDAsync",
                destination.pointer,
                source.pointer,
                source.nbytes,
                self.stream,
            )

    def _copy_columns(self, destination, source, offset):
        if (
            destination.pointer == source.pointer
            and offset == 0
            and destination.nbytes == source.nbytes
        ):
            return
        if (
            source.pointer < destination.pointer + destination.nbytes
            and destination.pointer < source.pointer + source.nbytes
        ):
            raise ValueError("overlapping column copies are unsupported")
        width = source.dtype.itemsize
        for row in range(source.shape[0]):
            self.driver.call(
                "hipMemcpyDtoDAsync",
                destination.pointer + (row * destination.shape[1] + offset) * width,
                source.pointer + row * source.shape[1] * width,
                source.shape[1] * width,
                self.stream,
            )

    def _dispose_buffer(self, buffer):
        self.driver.call("hipFree", buffer.pointer)

    def load(self, artifact):
        self._check()
        manifest, files = read_artifact(artifact)
        if manifest.get("provider") != "hip":
            raise ArtifactError("artifact requires a different runtime provider")
        check_requirement(manifest["runtime_abi"], self.capabilities)
        if manifest["target"] != self.info["arch"]:
            raise ArtifactError(
                f"artifact target {manifest['target']} does not match device "
                f"{self.info['arch']}"
            )
        module, function = c.c_void_p(), c.c_void_p()
        image = c.create_string_buffer(files["kernel.hsaco"])
        self.driver.call("hipModuleLoadData", c.byref(module), image)
        try:
            self.driver.call(
                "hipModuleGetFunction",
                c.byref(function),
                module,
                manifest["entrypoint"].encode(),
            )
        except BaseException:
            self.driver.call("hipModuleUnload", module)
            raise
        self._modules.append(module)
        return Executable(self, manifest, module, function, image)

    def _unload_executable(self, executable):
        self.driver.call("hipModuleUnload", executable.module)
        self._modules.remove(executable.module)

    def _launch(self, executable, call):
        self._check()
        descriptor = call.descriptor
        self.driver.call(
            "hipModuleLaunchKernel",
            executable.function,
            *descriptor.grid,
            *descriptor.block,
            descriptor.shared_memory_bytes,
            self.stream,
            call.cuda_parameters(),
            None,
        )

    def record_event(self):
        self._check()
        handle = c.c_void_p()
        self.driver.call("hipEventCreate", c.byref(handle), 0)
        try:
            self.driver.call("hipEventRecord", handle, self.stream)
        except BaseException:
            self.driver.call("hipEventDestroy", handle)
            raise
        event = Event(self, handle)
        self._events.add(event)
        return event

    def wait(self, event):
        self._check()
        event._check(self)
        self.driver.call("hipStreamWaitEvent", self.stream, event.handle, 0)

    def _dispose_event(self, event):
        self.driver.call("hipEventDestroy", event.handle)

    def _cleanup(self):
        errors = []
        for event in list(self._events):
            try:
                event.release()
            except HipError as exc:
                errors.append(exc)
        for buffer in list(self._buffers):
            try:
                buffer._dispose()
            except HipError as exc:
                errors.append(exc)
        for executable in list(getattr(self, "_executables", {}).values()):
            try:
                executable._dispose()
            except HipError as exc:
                errors.append(exc)
        self._open = False
        self._buffers.clear()
        self._modules.clear()
        self._events.clear()
        if self.stream.value:
            self.driver.call("hipStreamSynchronize", self.stream)
            self.driver.call("hipStreamDestroy", self.stream)
            self.stream = c.c_void_p()
        if errors:
            raise errors[0]

    def __exit__(self, exc_type, exc, tb):
        try:
            self._cleanup()
        except HipError:
            if exc_type is None:
                raise
