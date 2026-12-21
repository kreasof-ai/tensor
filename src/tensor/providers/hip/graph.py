"""Driver-only HIP graph capture for fixed-buffer Tensor launch plans."""

from __future__ import annotations

import ctypes as c

from tensor.providers.hip.device import HipError


class HipGraph:
    """Own a captured HIP graph and validate retained resources before replay.

    Capture submits only already-loaded kernels. Allocation, image loading,
    host copies and readbacks must happen outside the callback. Device-buffer
    contents may change between replays.
    """

    def __init__(self, device, submit, *, resources=()):
        device._check()
        self.device = device
        self.resources = tuple(resources)
        self.graph = c.c_void_p()
        self.executable = c.c_void_p()
        self._closed = False
        ptr = c.c_void_p
        integer = c.c_int
        signatures = {
            "hipStreamBeginCapture": [ptr, integer],
            "hipStreamEndCapture": [ptr, c.POINTER(ptr)],
            "hipGraphInstantiateWithFlags": [
                c.POINTER(ptr),
                ptr,
                c.c_ulonglong,
            ],
            "hipGraphLaunch": [ptr, ptr],
            "hipGraphDestroy": [ptr],
            "hipGraphExecDestroy": [ptr],
        }
        for name, args in signatures.items():
            try:
                function = getattr(device.driver.lib, name)
            except AttributeError as error:
                raise HipError(f"HIP runtime is missing {name}") from error
            function.argtypes = args
            function.restype = integer
        self._generation = device._generation
        self.device.driver.call(
            "hipStreamBeginCapture", self.device.stream, 1
        )  # Thread local.
        try:
            submit()
        except BaseException:
            try:
                device.driver.call(
                    "hipStreamEndCapture", self.device.stream, c.byref(self.graph)
                )
            except HipError:
                pass
            if self.graph.value:
                device.driver.call("hipGraphDestroy", self.graph)
            self._closed = True
            raise
        try:
            device.driver.call(
                "hipStreamEndCapture", self.device.stream, c.byref(self.graph)
            )
            device.driver.call(
                "hipGraphInstantiateWithFlags",
                c.byref(self.executable),
                self.graph,
                0,
            )
        except BaseException:
            if self.graph.value:
                device.driver.call("hipGraphDestroy", self.graph)
            self._closed = True
            raise

    def launch(self, readback=None):
        self.device._check()
        if self._closed or self._generation != self.device._generation:
            raise HipError("HIP graph is released or belongs to an old session")
        for resource in self.resources:
            while resource is not None:
                if (
                    getattr(resource, "_released", False)
                    or getattr(resource, "_generation", self._generation)
                    != self._generation
                ):
                    raise HipError("HIP graph references a released resource")
                resource = getattr(resource, "_base", None)
        self.device.driver.call("hipGraphLaunch", self.executable, self.device.stream)
        if readback is None:
            return None
        if isinstance(readback, (tuple, list)):
            return tuple(buffer.to_numpy() for buffer in readback)
        return readback.to_numpy()

    def close(self):
        if self._closed:
            return
        self.device._check()
        self.device.synchronize()
        try:
            self.device.driver.call("hipGraphExecDestroy", self.executable)
        finally:
            self.device.driver.call("hipGraphDestroy", self.graph)
            self._closed = True
            self.resources = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()