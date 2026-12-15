"""Tensor-native NCCL communicator for local CUDA device groups.

The library is loaded lazily and is not a core Tensor dependency. This provider
uses NCCL's local multi-device initialization; cross-process bootstrap belongs
to a future transport.
"""

import ctypes as c
from ctypes.util import find_library
from functools import lru_cache
import os
from pathlib import Path
import sys
import threading

from tensor.runtime.communication import BoundCommunicator, Communicator
from tensor.runtime.dtypes import dtype as dtype_info


_DTYPES = {
    "int8": 0,
    "uint8": 1,
    "int32": 2,
    "uint32": 3,
    "int64": 4,
    "uint64": 5,
    "float16": 6,
    "float32": 7,
    "float64": 8,
    "bfloat16": 9,
}
_OPS = {"sum": 0, "prod": 1, "max": 2, "min": 3}


class _UniqueId(c.Structure):
    _fields_ = [("internal", c.c_ubyte * 128)]


@lru_cache(maxsize=4)
def _library(path=None):
    candidates = [path, os.environ.get("TENSOR_NCCL_LIBRARY")]
    found = find_library("nccl")
    if found:
        candidates.append(found)
    candidates.extend(
        (
            "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
            "/usr/local/cuda/lib64/libnccl.so.2",
        )
    )
    for root in Path(sys.prefix).glob("lib/python*/site-packages/nvidia/nccl/lib"):
        candidates.extend(sorted(root.glob("libnccl.so*"), reverse=True))
    for candidate in candidates:
        if not candidate:
            continue
        try:
            library = c.CDLL(str(candidate))
        except OSError as error:
            if path is not None and str(candidate) == str(path):
                raise OSError(
                    f"failed to load communication library {candidate}: {error}"
                ) from error
            continue
        _bind_api(library)
        return library
    raise OSError("NCCL library not found; set TENSOR_NCCL_LIBRARY to libnccl.so.2")


def _bind_api(lib):
    integer = c.c_int
    size = c.c_size_t
    pointer = c.c_void_p
    signatures = {
        "ncclGetErrorString": ([integer], c.c_char_p),
        "ncclGetVersion": ([c.POINTER(integer)], integer),
        "ncclGetUniqueId": ([c.POINTER(_UniqueId)], integer),
        "ncclCommInitAll": ([c.POINTER(pointer), integer, c.POINTER(integer)], integer),
        "ncclCommInitRank": (
            [c.POINTER(pointer), integer, _UniqueId, integer],
            integer,
        ),
        "ncclCommDestroy": ([pointer], integer),
        "ncclAllReduce": (
            [pointer, pointer, size, integer, integer, pointer, pointer],
            integer,
        ),
        "ncclAllGather": (
            [pointer, pointer, size, integer, pointer, pointer],
            integer,
        ),
        "ncclReduceScatter": (
            [pointer, pointer, size, integer, integer, pointer, pointer],
            integer,
        ),
        "ncclSend": ([pointer, size, integer, integer, pointer, pointer], integer),
        "ncclRecv": ([pointer, size, integer, integer, pointer, pointer], integer),
        "ncclGroupStart": ([], integer),
        "ncclGroupEnd": ([], integer),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = arguments
        function.restype = result


class NCCLCommunicator(Communicator):
    """A caller-formed group of local CUDA devices using NCCL."""

    ranked_initialization = False
    bound_type = None

    def __init__(self, devices, *, library=None):
        super().__init__(devices=devices)
        self._library_path = library
        self._library = None
        self._comms = ()

    def _initialize(self):
        if self._comms:
            return
        library = _library(self._library_path)
        self._library = library
        for device in self.devices:
            device._check()
        if self.ranked_initialization:
            self._initialize_ranked()
        else:
            self._initialize_grouped()

    def _activate_device(self, device):
        """Make this rank's device current in the caller's thread."""
        device._check()

    def _initialize_grouped(self):
        comms = (c.c_void_p * len(self.devices))()
        ordinals = (c.c_int * len(self.devices))(
            *(device.ordinal for device in self.devices)
        )
        self._check(self._library.ncclCommInitAll(comms, len(self.devices), ordinals))
        self._comms = tuple(comms)

    def _initialize_ranked(self):
        """Join one communicator per rank concurrently for rank-based bootstraps."""
        unique_id = _UniqueId()
        self._check(self._library.ncclGetUniqueId(c.byref(unique_id)))
        comms = [None] * len(self.devices)
        errors = []
        barrier = threading.Barrier(len(self.devices))

        def initialize(rank, device):
            try:
                self._activate_device(device)
                barrier.wait(timeout=60)
                comm = c.c_void_p()
                self._check(
                    self._library.ncclCommInitRank(
                        c.byref(comm), len(self.devices), unique_id, rank
                    )
                )
                comms[rank] = comm
            except BaseException as error:
                errors.append(error)

        threads = [
            threading.Thread(target=initialize, args=(rank, device), daemon=True)
            for rank, device in enumerate(self.devices)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=90)
        if any(thread.is_alive() for thread in threads):
            raise RuntimeError("NCCL rank initialization did not complete")
        if errors:
            for comm in comms:
                if comm:
                    self._library.ncclCommDestroy(comm)
            raise RuntimeError(
                f"NCCL rank initialization failed: {errors[0]}"
            ) from errors[0]
        self._comms = tuple(comms)

    def bind(self, device):
        self._initialize()
        for rank, candidate in enumerate(self.devices):
            if candidate is device:
                bound_type = self.bound_type or NCCLBoundCommunicator
                return bound_type(self, device, self._comms[rank])
        raise ValueError("device is outside this communicator's group")

    def close(self):
        if not self._comms:
            return
        comms, self._comms = self._comms, ()
        for comm in comms:
            if comm:
                self._check(self._library.ncclCommDestroy(comm))

    def _check(self, result):
        if result == 0:
            return
        library = self._library or _library(self._library_path)
        message = library.ncclGetErrorString(result)
        raise RuntimeError(f"NCCL error {result}: {message.decode(errors='replace')}")

    def nccl_version(self):
        library = self._library or _library(self._library_path)
        value = c.c_int()
        self._check(library.ncclGetVersion(c.byref(value)))
        return value.value

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class NCCLBoundCommunicator(BoundCommunicator):
    capture_safe = False

    def __init__(self, communicator, device, comm):
        super().__init__(communicator, device)
        self.comm = comm
        self.capture_safe = False

    @property
    def _library(self):
        return self.communicator._library

    def _buffer(self, buffer):
        if buffer.device is not self.device:
            raise ValueError("communication buffer belongs to another device")
        name = str(buffer.dtype)
        if name not in _DTYPES:
            raise ValueError(f"NCCL does not support dtype {name}")
        itemsize = dtype_info(name).itemsize
        if buffer.nbytes % itemsize:
            raise ValueError("buffer size is not a whole number of elements")
        return _DTYPES[name], buffer.nbytes // itemsize

    def _pointer(self, buffer, offset=0):
        return c.c_void_p(buffer.pointer + offset)

    def _stream(self):
        self.device._check()
        return self.device.stream

    def group_start(self):
        self.communicator._check(self._library.ncclGroupStart())

    def group_end(self):
        self.communicator._check(self._library.ncclGroupEnd())

    def all_reduce(self, buffer, out=None, *, op="sum"):
        dtype, count = self._buffer(buffer)
        target = buffer if out is None else out
        self._buffer(target)
        if target.nbytes != buffer.nbytes:
            raise ValueError("all-reduce output must match input storage")
        self.communicator._check(
            self._library.ncclAllReduce(
                self._pointer(buffer),
                self._pointer(target),
                count,
                dtype,
                _OPS[op],
                self.comm,
                self._stream(),
            )
        )

    def all_gather(self, buffer, out):
        dtype, count = self._buffer(buffer)
        self._buffer(out)
        if out.nbytes != buffer.nbytes * self.world_size:
            raise ValueError("all-gather output must contain one input per rank")
        self.communicator._check(
            self._library.ncclAllGather(
                self._pointer(buffer),
                self._pointer(out),
                count,
                dtype,
                self.comm,
                self._stream(),
            )
        )

    def reduce_scatter(self, buffer, out):
        dtype, count = self._buffer(out)
        self._buffer(buffer)
        if buffer.nbytes != out.nbytes * self.world_size:
            raise ValueError("reduce-scatter input must contain one output per rank")
        self.communicator._check(
            self._library.ncclReduceScatter(
                self._pointer(buffer),
                self._pointer(out),
                count,
                dtype,
                _OPS["sum"],
                self.comm,
                self._stream(),
            )
        )

    def all_to_all(self, buffer, out, *, split_bytes=()):
        dtype, _ = self._buffer(buffer)
        self._buffer(out)
        if out.nbytes != buffer.nbytes:
            raise ValueError("all-to-all requires symmetric local storage")
        if split_bytes:
            splits = tuple(split_bytes)
            if len(splits) != self.world_size or sum(splits) != buffer.nbytes:
                raise ValueError("all-to-all splits must cover every destination")
        else:
            if buffer.nbytes % self.world_size:
                raise ValueError("all-to-all buffer must split evenly")
            splits = (buffer.nbytes // self.world_size,) * self.world_size
        self.communicator._check(self._library.ncclGroupStart())
        for peer, nbytes in enumerate(splits):
            if nbytes % dtype_info(str(buffer.dtype)).itemsize:
                raise ValueError("all-to-all split is not a whole element count")
            count = nbytes // dtype_info(str(buffer.dtype)).itemsize
            offset = sum(splits[:peer])
            self.communicator._check(
                self._library.ncclSend(
                    self._pointer(buffer, offset),
                    count,
                    dtype,
                    peer,
                    self.comm,
                    self._stream(),
                )
            )
            self.communicator._check(
                self._library.ncclRecv(
                    self._pointer(out, offset),
                    count,
                    dtype,
                    peer,
                    self.comm,
                    self._stream(),
                )
            )
        self.communicator._check(self._library.ncclGroupEnd())

    def send(self, buffer, destination):
        dtype, count = self._buffer(buffer)
        self.communicator._check(
            self._library.ncclSend(
                self._pointer(buffer),
                count,
                dtype,
                destination,
                self.comm,
                self._stream(),
            )
        )

    def recv(self, buffer, source):
        dtype, count = self._buffer(buffer)
        self.communicator._check(
            self._library.ncclRecv(
                self._pointer(buffer),
                count,
                dtype,
                source,
                self.comm,
                self._stream(),
            )
        )

    def send_recv(self, send, recv, *, source, destination):
        send_dtype, send_count = self._buffer(send)
        recv_dtype, recv_count = self._buffer(recv)
        self.communicator._check(self._library.ncclGroupStart())
        self.communicator._check(
            self._library.ncclSend(
                self._pointer(send),
                send_count,
                send_dtype,
                destination,
                self.comm,
                self._stream(),
            )
        )
        self.communicator._check(
            self._library.ncclRecv(
                self._pointer(recv),
                recv_count,
                recv_dtype,
                source,
                self.comm,
                self._stream(),
            )
        )
        self.communicator._check(self._library.ncclGroupEnd())
