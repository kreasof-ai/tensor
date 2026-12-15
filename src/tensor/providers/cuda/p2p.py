"""Tensor-native peer-copy communication for local CUDA device groups.

This provider uses CUDA peer memory directly and Tensor-owned kernels. It does
not use NCCL, MSCCL++, CUDA IPC handles, or a framework. Small messages use a
single fused kernel per rank that reads peer inputs or writes peer outputs;
repeated calls are replayed through CUDA graphs. Larger messages use CUDA peer
copies and separate reduction kernels. It is the compatibility transport for
hosts where direct peer memory mapping is unavailable.
"""

import ctypes as c

from tensor.runtime.communication import BoundCommunicator, Communicator
from tensor.runtime.dtypes import dtype as dtype_info


_LIBRARY_SOURCE = r"""
__device__ __forceinline__ float bf16_to_float(unsigned short value) {
  return __int_as_float(((unsigned int)value) << 16);
}

__device__ __forceinline__ unsigned short float_to_bf16(float value) {
  unsigned int bits = __float_as_int(value);
  unsigned int rounding = 0x7fffu + ((bits >> 16) & 1u);
  bits += rounding;
  return (unsigned short)(bits >> 16);
}

__device__ __forceinline__ float load_value(const float* value, unsigned long long i) {
  return value[i];
}

__device__ __forceinline__ float load_value(
    const unsigned short* value, unsigned long long i
) {
  return bf16_to_float(value[i]);
}

__device__ __forceinline__ void store_value(
    float* output, unsigned long long i, float value
) {
  output[i] = value;
}

__device__ __forceinline__ void store_value(
    unsigned short* output, unsigned long long i, float value
) {
  output[i] = float_to_bf16(value);
}

extern "C" __global__ void add_f32(
    const float* a, const float* b, float* out, unsigned long long n
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) out[i] = a[i] + b[i];
}

extern "C" __global__ void add_bf16(
    const unsigned short* a, const unsigned short* b,
    unsigned short* out, unsigned long long n
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    out[i] = float_to_bf16(bf16_to_float(a[i]) + bf16_to_float(b[i]));
  }
}

template <typename T>
__device__ void one_all_reduce(
    const unsigned long long* inputs, T* out, unsigned long long n, int ranks,
    int rank
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    float total = load_value((const T*)inputs[0], i);
    for (int rank = 1; rank < ranks; ++rank) {
      total += load_value((const T*)inputs[rank], i);
    }
    store_value(out, i, total);
  }
}

template <typename T>
__device__ void one_all_gather(
    const unsigned long long* inputs, T* out, unsigned long long n, int ranks,
    int rank
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    for (int rank = 0; rank < ranks; ++rank) {
      store_value(out + rank * n, i, load_value((const T*)inputs[rank], i));
    }
  }
}

template <typename T>
__device__ void one_reduce_scatter(
    const unsigned long long* inputs, T* out, unsigned long long n,
    int ranks, int destination
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  unsigned long long offset = (unsigned long long)destination * n;
  for (; i < n; i += stride) {
    float total = load_value((const T*)inputs[0], offset + i);
    for (int rank = 1; rank < ranks; ++rank) {
      total += load_value((const T*)inputs[rank], offset + i);
    }
    store_value(out, i, total);
  }
}

template <typename T>
__device__ void one_all_to_all(
    const unsigned long long* inputs, T* out, unsigned long long n,
    int ranks, int destination
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  unsigned long long offset = (unsigned long long)destination * n;
  for (; i < n; i += stride) {
    for (int source = 0; source < ranks; ++source) {
      store_value(
          out + source * n, i, load_value((const T*)inputs[source], offset + i)
      );
    }
  }
}

template <typename T>
__device__ void one_send_recv(
    const unsigned long long* inputs, T* out, unsigned long long n,
    int ranks, int rank
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    store_value(out, i, load_value((const T*)inputs[0], i));
  }
}

extern "C" __global__ void one_all_gather_bytes(
    const unsigned long long* inputs, uint4* out, unsigned long long n,
    int ranks, int rank
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    for (int source = 0; source < ranks; ++source) {
      out[source * n + i] = ((const uint4*)inputs[source])[i];
    }
  }
}

extern "C" __global__ void one_all_to_all_bytes(
    const unsigned long long* inputs, uint4* out, unsigned long long n,
    int ranks, int destination
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  unsigned long long offset = (unsigned long long)destination * n;
  for (; i < n; i += stride) {
    for (int source = 0; source < ranks; ++source) {
      out[source * n + i] = ((const uint4*)inputs[source])[offset + i];
    }
  }
}

extern "C" __global__ void one_all_reduce_f32_vec(
    const unsigned long long* inputs, float4* out, unsigned long long n,
    int ranks, int rank
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    float4 total = ((const float4*)inputs[0])[i];
    for (int source = 1; source < ranks; ++source) {
      float4 value = ((const float4*)inputs[source])[i];
      total.x += value.x;
      total.y += value.y;
      total.z += value.z;
      total.w += value.w;
    }
    out[i] = total;
  }
}

extern "C" __global__ void one_reduce_scatter_f32_vec(
    const unsigned long long* inputs, float4* out, unsigned long long n,
    int ranks, int destination
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  unsigned long long offset = (unsigned long long)destination * n;
  for (; i < n; i += stride) {
    float4 total = ((const float4*)inputs[0])[offset + i];
    for (int source = 1; source < ranks; ++source) {
      float4 value = ((const float4*)inputs[source])[offset + i];
      total.x += value.x;
      total.y += value.y;
      total.z += value.z;
      total.w += value.w;
    }
    out[i] = total;
  }
}

extern "C" __global__ void one_all_reduce_bf16_vec(
    const unsigned long long* inputs, uint4* out, unsigned long long n,
    int ranks, int rank
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    float total[8];
    uint4 first = ((const uint4*)inputs[0])[i];
    const unsigned short* values = (const unsigned short*)&first;
    for (int k = 0; k < 8; ++k) total[k] = bf16_to_float(values[k]);
    for (int source = 1; source < ranks; ++source) {
      uint4 value = ((const uint4*)inputs[source])[i];
      values = (const unsigned short*)&value;
      for (int k = 0; k < 8; ++k) total[k] += bf16_to_float(values[k]);
    }
    uint4 result;
    unsigned short* output = (unsigned short*)&result;
    for (int k = 0; k < 8; ++k) output[k] = float_to_bf16(total[k]);
    out[i] = result;
  }
}

extern "C" __global__ void one_reduce_scatter_bf16_vec(
    const unsigned long long* inputs, uint4* out, unsigned long long n,
    int ranks, int destination
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  unsigned long long offset = (unsigned long long)destination * n;
  for (; i < n; i += stride) {
    float total[8];
    uint4 first = ((const uint4*)inputs[0])[offset + i];
    const unsigned short* values = (const unsigned short*)&first;
    for (int k = 0; k < 8; ++k) total[k] = bf16_to_float(values[k]);
    for (int source = 1; source < ranks; ++source) {
      uint4 value = ((const uint4*)inputs[source])[offset + i];
      values = (const unsigned short*)&value;
      for (int k = 0; k < 8; ++k) total[k] += bf16_to_float(values[k]);
    }
    uint4 result;
    unsigned short* output = (unsigned short*)&result;
    for (int k = 0; k < 8; ++k) output[k] = float_to_bf16(total[k]);
    out[i] = result;
  }
}

template <typename T>
__device__ void push_send_recv(
    const T* send, T* recv, unsigned long long n
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) {
    store_value(recv, i, load_value(send, i));
  }
}

extern "C" __global__ void push_bytes(
    const uint4* send, uint4* recv, unsigned long long n
) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
  for (; i < n; i += stride) recv[i] = send[i];
}

#define DEFINE_PUSH_SEND_RECV(suffix, type)                                      \
  extern "C" __global__ void push_send_recv_##suffix(                            \
      const type* send, type* recv, unsigned long long n                         \
  ) {                                                                            \
    push_send_recv(send, recv, n);                                               \
  }

DEFINE_PUSH_SEND_RECV(f32, float)
DEFINE_PUSH_SEND_RECV(bf16, unsigned short)

#define DEFINE_ONE_SHOT(name, suffix, type)                                      \
  extern "C" __global__ void one_##name##_##suffix(                              \
      const unsigned long long* inputs, type* out, unsigned long long n,         \
      int ranks, int rank                                                        \
  ) {                                                                            \
    one_##name(inputs, out, n, ranks, rank);                                      \
  }

DEFINE_ONE_SHOT(all_reduce, f32, float)
DEFINE_ONE_SHOT(all_reduce, bf16, unsigned short)
DEFINE_ONE_SHOT(all_gather, f32, float)
DEFINE_ONE_SHOT(all_gather, bf16, unsigned short)
DEFINE_ONE_SHOT(reduce_scatter, f32, float)
DEFINE_ONE_SHOT(reduce_scatter, bf16, unsigned short)
DEFINE_ONE_SHOT(all_to_all, f32, float)
DEFINE_ONE_SHOT(all_to_all, bf16, unsigned short)
DEFINE_ONE_SHOT(send_recv, f32, float)
DEFINE_ONE_SHOT(send_recv, bf16, unsigned short)
"""


class _Kernels:
    def __init__(self, device):
        from tensor.compiler.cuda.nvcc import NvccCompiler

        self.device = device
        device._check()
        compiler = NvccCompiler()
        image = compiler.compile(_LIBRARY_SOURCE, device.info["arch"], ())
        self.module = c.c_void_p()
        buffer = c.create_string_buffer(image)
        device.driver.call("cuModuleLoadData", c.byref(self.module), buffer)
        self._buffer = buffer
        self.functions = {}
        names = [
            ("add_f32", "add", "float32"),
            ("add_bf16", "add", "bfloat16"),
            ("push_send_recv_f32", "push_send_recv", "float32"),
            ("push_send_recv_bf16", "push_send_recv", "bfloat16"),
            ("push_bytes", "push_bytes", "bytes"),
            ("one_all_gather_bytes", "all_gather_bytes", "bytes"),
            ("one_all_to_all_bytes", "all_to_all_bytes", "bytes"),
            ("one_all_reduce_f32_vec", "all_reduce_vec", "float32"),
            ("one_all_reduce_bf16_vec", "all_reduce_vec", "bfloat16"),
            ("one_reduce_scatter_f32_vec", "reduce_scatter_vec", "float32"),
            ("one_reduce_scatter_bf16_vec", "reduce_scatter_vec", "bfloat16"),
        ]
        for kind in (
            "all_reduce",
            "all_gather",
            "reduce_scatter",
            "all_to_all",
            "send_recv",
        ):
            names.extend(
                (
                    (f"one_{kind}_f32", kind, "float32"),
                    (f"one_{kind}_bf16", kind, "bfloat16"),
                )
            )
        for name, operation, dtype in names:
            function = c.c_void_p()
            device.driver.call(
                "cuModuleGetFunction",
                c.byref(function),
                self.module,
                name.encode(),
            )
            self.functions[(operation, dtype)] = function

    def _launch(self, function, arguments, count):
        block = 256
        grid = min(65535, max(1, (count + block - 1) // block))
        parameters = (c.c_void_p * len(arguments))(
            *(c.addressof(value) for value in arguments)
        )
        self.device.driver.call(
            "cuLaunchKernel",
            function,
            grid,
            1,
            1,
            block,
            1,
            1,
            0,
            self.device.stream,
            parameters,
            None,
        )

    def add(self, left, right, out):
        dtype = str(left.dtype)
        if ("add", dtype) not in self.functions:
            raise ValueError(f"Tensor P2P reduction does not support {dtype}")
        count = left.nbytes // dtype_info(dtype).itemsize
        self._launch(
            self.functions[("add", dtype)],
            [
                c.c_void_p(left.pointer),
                c.c_void_p(right.pointer),
                c.c_void_p(out.pointer),
                c.c_uint64(count),
            ],
            count,
        )

    def one_shot(self, kind, pointers, out, count, ranks, rank):
        dtype = str(out.dtype)
        key = (kind, dtype)
        if key not in self.functions:
            raise ValueError(f"Tensor P2P one-shot does not support {dtype}")
        return self._prepare_one_shot(
            self.functions[key], pointers, out, count, ranks, rank
        )

    def one_shot_bytes(self, kind, pointers, out, nbytes, ranks, rank):
        key = (f"{kind}_bytes", "bytes")
        count = nbytes // 16
        return self._prepare_one_shot(
            self.functions[key], pointers, out, count, ranks, rank
        )

    def one_shot_vectors(self, kind, dtype, pointers, out, nbytes, ranks, rank):
        key = (f"{kind}_vec", dtype)
        if key not in self.functions:
            raise ValueError(f"Tensor P2P vector one-shot does not support {dtype}")
        count = nbytes // 16
        return self._prepare_one_shot(
            self.functions[key], pointers, out, count, ranks, rank
        )

    def _prepare_one_shot(self, function, pointers, out, count, ranks, rank):
        arguments = [
            c.c_void_p(pointers.pointer),
            c.c_void_p(out.pointer),
            c.c_uint64(count),
            c.c_int(ranks),
            c.c_int(rank),
        ]
        parameters = (c.c_void_p * len(arguments))(
            *(c.addressof(value) for value in arguments)
        )
        block = 256
        grid = min(65535, max(1, (count + block - 1) // block))
        return (
            function,
            parameters,
            grid,
            block,
            self.device.stream,
            arguments,
        )

    def push_send_recv(self, send, recv, count):
        dtype = str(send.dtype)
        key = ("push_send_recv", dtype)
        if key not in self.functions:
            raise ValueError(f"Tensor P2P push does not support {dtype}")
        return self._prepare_copy(self.functions[key], send, recv, count)

    def push_bytes(self, send, recv, nbytes):
        count = nbytes // 16
        return self._prepare_copy(
            self.functions[("push_bytes", "bytes")], send, recv, count
        )

    def _prepare_copy(self, function, send, recv, count):
        arguments = [
            c.c_void_p(send.pointer),
            c.c_void_p(recv.pointer),
            c.c_uint64(count),
        ]
        parameters = (c.c_void_p * len(arguments))(
            *(c.addressof(value) for value in arguments)
        )
        block = 256
        grid = min(65535, max(1, (count + block - 1) // block))
        return (
            function,
            parameters,
            grid,
            block,
            self.device.stream,
            arguments,
        )

    def launch_prepared(self, prepared):
        function, parameters, grid, block, stream, _arguments = prepared
        self.device.driver.call(
            "cuLaunchKernel",
            function,
            grid,
            1,
            1,
            block,
            1,
            1,
            0,
            stream,
            parameters,
            None,
        )


class P2PCommunicator(Communicator):
    """A local device group using Tensor-owned CUDA peer memory operations."""

    supported_movements = frozenset(
        {"all_reduce", "all_gather", "reduce_scatter", "all_to_all", "send_recv"}
    )

    def __init__(
        self, devices, *, one_shot_bytes=256 << 10, graph_replay=True, vector=True
    ):
        super().__init__(devices=devices)
        if type(one_shot_bytes) is not int or one_shot_bytes < 0:
            raise ValueError("one_shot_bytes must be a nonnegative integer")
        self.one_shot_bytes = one_shot_bytes
        self.graph_replay = bool(graph_replay)
        self.vector = bool(vector)
        self._generation = 0
        self._registrations = {}
        self._workspaces = {}
        self._pointers = {}
        self._kernels = {}
        self._graphs = {}
        self._peer_access = False
        self._closed = False

    def _initialize(self):
        if self._peer_access:
            return
        for source in self.devices:
            source._check()
            for destination in self.devices:
                if source is destination:
                    continue
                result = source.driver.lib.cuCtxEnablePeerAccess(destination.context, 0)
                if result not in (0, 704):
                    raise RuntimeError(f"cuCtxEnablePeerAccess failed: {result}")
        self._peer_access = True

    def begin_call(self):
        self._generation += 1

    def _key(self, movement):
        if movement.kind in ("send", "recv", "send_recv"):
            return (
                movement.kind,
                movement.world_size,
                movement.group,
                movement.dtype,
                movement.bytes,
            )
        return movement.key

    def bind(self, device):
        self._initialize()
        for rank, candidate in enumerate(self.devices):
            if candidate is device:
                return P2PBoundCommunicator(self, device, rank)
        raise ValueError("device is outside this communicator's group")

    def _register(self, rank, movement, buffers):
        key = (self._generation, self._key(movement), rank)
        self._registrations[key] = tuple(buffers)

    def _peer_buffers(self, movement, rank):
        key = (self._generation, self._key(movement), rank)
        try:
            return self._registrations[key]
        except KeyError as error:
            raise RuntimeError(
                "P2P communication requires all rank buffers to be registered "
                "before submission"
            ) from error

    def _workspace(self, rank, name, nbytes, dtype):
        key = (self._generation, rank, name, nbytes, dtype)
        if key not in self._workspaces:
            device = self.devices[rank]
            itemsize = dtype_info(dtype).itemsize
            if nbytes % itemsize:
                raise ValueError("workspace size is not a whole element count")
            self._workspaces[key] = device.empty(nbytes // itemsize, dtype)
        return self._workspaces[key]

    def _pointer_buffer(self, rank, name, pointers):
        key = (self._generation, rank, name)
        if key not in self._pointers:
            device = self.devices[rank]
            device._check()
            host = (c.c_uint64 * len(pointers))(*pointers)
            buffer = device.empty(len(pointers), "uint64")
            try:
                device.driver.call(
                    "cuMemcpyHtoD_v2",
                    buffer.pointer,
                    c.c_void_p(c.addressof(host)),
                    buffer.nbytes,
                )
            except BaseException:
                buffer.release()
                raise
            self._pointers[key] = buffer
        return self._pointers[key]

    def _kernel(self, rank):
        if rank not in self._kernels:
            self._kernels[rank] = _Kernels(self.devices[rank])
        return self._kernels[rank]

    def _replay(self, rank, key, launch):
        graph_key = (rank, key)
        entry = self._graphs.get(graph_key)
        device = self.devices[rank]
        device._check()
        if not self.graph_replay:
            launch()
            return
        if entry is None:
            driver = device.driver
            graph = c.c_void_p()
            driver.call("cuStreamBeginCapture", device.stream, 1)
            try:
                launch()
                driver.call("cuStreamEndCapture", device.stream, c.byref(graph))
            except BaseException:
                if not graph.value:
                    try:
                        driver.call("cuStreamEndCapture", device.stream, c.byref(graph))
                    except Exception:
                        pass
                raise
            executable = c.c_void_p()
            try:
                driver.call(
                    "cuGraphInstantiateWithFlags",
                    c.byref(executable),
                    graph,
                    0,
                )
            finally:
                driver.call("cuGraphDestroy", graph)
            self._graphs[graph_key] = (rank, executable)
            entry = executable
        else:
            entry = entry[1]
        device.driver.call("cuGraphLaunch", entry, device.stream)

    def close(self):
        self._closed = True
        self._registrations.clear()
        self._workspaces.clear()
        self._pointers.clear()
        self._kernels.clear()
        for rank, graph in self._graphs.values():
            device = self.devices[rank]
            device._check()
            device.driver.call("cuGraphExecDestroy", graph)
        self._graphs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class P2PBoundCommunicator(BoundCommunicator):
    """Stream-ordered DP/TP/EP/PP operations over CUDA peer memory."""

    capture_safe = False
    concurrent_submit = False

    def __init__(self, communicator, device, rank):
        super().__init__(communicator, device)
        self.rank = rank
        self.capture_safe = False
        self.concurrent_submit = False
        self._prepared = {}

    def begin_call(self):
        self.communicator.begin_call()

    def register_buffers(self, movement, buffers):
        registered = tuple(buffers)
        if movement.kind == "all_reduce":
            source = registered[0]
            snapshot = self.communicator._workspace(
                self.rank,
                "all-reduce-input",
                source.nbytes,
                str(source.dtype),
            )
            self._copy(source, snapshot, source.nbytes)
            self.device.synchronize()
            registered = (snapshot,) + registered[1:]
        self.communicator._register(self.rank, movement, registered)

    def _copy(self, source, destination, nbytes, source_offset=0, destination_offset=0):
        if nbytes <= 0:
            return
        if source.device is self.device and destination.device is self.device:
            self.device.driver.call(
                "cuMemcpyDtoDAsync_v2",
                destination.pointer + destination_offset,
                source.pointer + source_offset,
                nbytes,
                self.device.stream,
            )
            return
        destination.device._check()
        self.communicator._initialize()
        self.device.driver.call(
            "cuMemcpyPeerAsync",
            destination.pointer + destination_offset,
            destination.device.context,
            source.pointer + source_offset,
            source.device.context,
            nbytes,
            destination.device.stream,
        )

    def _peer_input(self, movement, rank):
        buffers = self.communicator._peer_buffers(movement, rank)
        return buffers[0]

    def _one_shot(self, movement, out, count_bytes):
        communicator = self.communicator
        if not communicator.one_shot_bytes or count_bytes > communicator.one_shot_bytes:
            return False
        dtype = str(out.dtype)
        if dtype not in ("float32", "bfloat16"):
            return False
        key = (communicator._generation, movement.key, out.pointer, count_bytes)
        prepared = self._prepared.get(key)
        if prepared is None:
            kernel = communicator._kernel(self.rank)
            if (movement.kind, dtype) not in kernel.functions:
                return False
            if movement.kind == "send_recv":
                peers = (movement.source,)
            else:
                peers = range(self.world_size)
            pointers = [self._peer_input(movement, peer).pointer for peer in peers]
            name = (
                "one-shot",
                movement.key,
                movement.source,
                movement.destination,
            )
            pointer_buffer = communicator._pointer_buffer(self.rank, name, pointers)
            if (
                communicator.vector
                and count_bytes % 16 == 0
                and movement.kind in ("all_gather", "all_to_all")
            ):
                prepared = kernel.one_shot_bytes(
                    movement.kind,
                    pointer_buffer,
                    out,
                    count_bytes,
                    self.world_size,
                    self.rank,
                )
            elif (
                communicator.vector
                and count_bytes % 16 == 0
                and movement.kind in ("all_reduce", "reduce_scatter")
            ):
                prepared = kernel.one_shot_vectors(
                    movement.kind,
                    dtype,
                    pointer_buffer,
                    out,
                    count_bytes,
                    self.world_size,
                    self.rank,
                )
            else:
                count = count_bytes // dtype_info(dtype).itemsize
                prepared = kernel.one_shot(
                    movement.kind,
                    pointer_buffer,
                    out,
                    count,
                    self.world_size,
                    self.rank,
                )
            self._prepared[key] = prepared
        communicator._replay(
            self.rank,
            key,
            lambda: communicator._kernel(self.rank).launch_prepared(prepared),
        )
        return True

    def prepare_submit(self, movement, buffers):
        communicator = self.communicator
        if not communicator.one_shot_bytes:
            return None
        if movement.kind == "send_recv":
            send, recv = buffers
            if send.nbytes > communicator.one_shot_bytes:
                return None
            vector = communicator.vector and send.nbytes % 16 == 0
            dtype = str(send.dtype)
            if not vector and (
                dtype not in ("float32", "bfloat16")
                or send.nbytes % dtype_info(dtype).itemsize
            ):
                return None
            key = (
                "push",
                communicator._generation,
                movement.key,
                send.pointer,
                recv.pointer,
                send.nbytes,
                vector,
            )
        else:
            if movement.kind == "all_reduce":
                buffer = buffers[0]
                out = buffers[1] if len(buffers) == 2 else buffer
                count_bytes = buffer.nbytes
            elif movement.kind == "all_gather":
                buffer, out = buffers
                count_bytes = buffer.nbytes
            elif movement.kind == "reduce_scatter":
                _buffer, out = buffers
                count_bytes = out.nbytes
            elif movement.kind == "all_to_all":
                buffer, out = buffers
                if movement.split_bytes:
                    splits = movement.split_bytes
                else:
                    if buffer.nbytes % self.world_size:
                        return None
                    splits = (buffer.nbytes // self.world_size,) * self.world_size
                if any(value != splits[0] for value in splits):
                    return None
                count_bytes = splits[0]
            else:
                return None
            if count_bytes > communicator.one_shot_bytes:
                return None
            dtype = str(out.dtype)
            if dtype not in ("float32", "bfloat16"):
                return None
            key = (
                communicator._generation,
                movement.key,
                out.pointer,
                count_bytes,
            )
        if key not in self._prepared:
            return None
        prepared = self._prepared[key]
        device = self.device
        driver = device.driver
        stream = device.stream
        if communicator.graph_replay:
            entry = communicator._graphs.get((self.rank, key))
            if entry is None:
                return None
            graph = entry[1]

            def submit():
                driver.call("cuGraphLaunch", graph, stream)

            return submit
        kernel = communicator._kernel(self.rank)

        def submit():
            kernel.launch_prepared(prepared)

        return submit

    def all_reduce(self, buffer, out=None, *, op="sum"):
        if op != "sum":
            raise ValueError("Tensor P2P all-reduce currently supports sum")
        target = buffer if out is None else out
        if target.nbytes != buffer.nbytes:
            raise ValueError("all-reduce output must match input storage")
        if str(buffer.dtype) not in ("float32", "bfloat16"):
            raise ValueError(f"Tensor P2P reduction does not support {buffer.dtype}")
        if self._one_shot(self.movement, target, buffer.nbytes):
            return
        if target is not buffer:
            self._copy(buffer, target, buffer.nbytes)
        workspace = self.communicator._workspace(
            self.rank, "all-reduce", buffer.nbytes, str(buffer.dtype)
        )
        reduction = self.communicator._kernel(self.rank)
        for peer in range(self.world_size):
            if peer == self.rank:
                continue
            peer_input = self._peer_input(self.movement, peer)
            self._copy(peer_input, workspace, buffer.nbytes)
            reduction.add(target, workspace, target)

    def all_gather(self, buffer, out):
        if out.nbytes != buffer.nbytes * self.world_size:
            raise ValueError("all-gather output must contain one input per rank")
        if self._one_shot(self.movement, out, buffer.nbytes):
            return
        for rank in range(self.world_size):
            peer_input = self._peer_input(self.movement, rank)
            self._copy(
                peer_input,
                out,
                buffer.nbytes,
                destination_offset=rank * buffer.nbytes,
            )

    def reduce_scatter(self, buffer, out):
        if buffer.nbytes != out.nbytes * self.world_size:
            raise ValueError("reduce-scatter input must contain one output per rank")
        if str(buffer.dtype) not in ("float32", "bfloat16"):
            raise ValueError(f"Tensor P2P reduction does not support {buffer.dtype}")
        if self._one_shot(self.movement, out, out.nbytes):
            return
        reduced = self.communicator._workspace(
            self.rank, "reduce-scatter-full", buffer.nbytes, str(buffer.dtype)
        )
        peer_workspace = self.communicator._workspace(
            self.rank, "reduce-scatter-peer", buffer.nbytes, str(buffer.dtype)
        )
        self._copy(buffer, reduced, buffer.nbytes)
        reduction = self.communicator._kernel(self.rank)
        for peer in range(self.world_size):
            if peer == self.rank:
                continue
            peer_input = self._peer_input(self.movement, peer)
            self._copy(peer_input, peer_workspace, buffer.nbytes)
            reduction.add(reduced, peer_workspace, reduced)
        self._copy(
            reduced,
            out,
            out.nbytes,
            source_offset=self.rank * out.nbytes,
        )

    def all_to_all(self, buffer, out, *, split_bytes=()):
        if out.nbytes != buffer.nbytes:
            raise ValueError("all-to-all requires symmetric local storage")
        if split_bytes:
            splits = tuple(split_bytes)
        else:
            if buffer.nbytes % self.world_size:
                raise ValueError("all-to-all buffer must split evenly")
            splits = (buffer.nbytes // self.world_size,) * self.world_size
        if len(splits) != self.world_size or sum(splits) != buffer.nbytes:
            raise ValueError("all-to-all splits must cover every destination")
        if any(value != splits[0] for value in splits):
            raise NotImplementedError(
                "Tensor P2P all-to-all currently requires equal splits"
            )
        chunk = splits[0]
        if self._one_shot(self.movement, out, chunk):
            return
        for destination in range(self.world_size):
            if destination == self.rank:
                self._copy(
                    buffer,
                    out,
                    chunk,
                    source_offset=self.rank * chunk,
                    destination_offset=self.rank * chunk,
                )
            else:
                peer_out = self.communicator._peer_buffers(self.movement, destination)[
                    1
                ]
                self._copy(
                    buffer,
                    peer_out,
                    chunk,
                    source_offset=destination * chunk,
                    destination_offset=self.rank * chunk,
                )

    def send(self, buffer, destination):
        raise NotImplementedError("Tensor P2P send requires paired send_recv")

    def recv(self, buffer, source):
        raise NotImplementedError("Tensor P2P recv requires paired send_recv")

    def _push_send_recv(self, movement, send, recv):
        communicator = self.communicator
        if not communicator.one_shot_bytes or send.nbytes > communicator.one_shot_bytes:
            return False
        dtype = str(send.dtype)
        vector = communicator.vector and send.nbytes % 16 == 0
        if not vector and (
            dtype not in ("float32", "bfloat16")
            or send.nbytes % dtype_info(dtype).itemsize
        ):
            return False
        key = (
            "push",
            communicator._generation,
            movement.key,
            send.pointer,
            recv.pointer,
            send.nbytes,
            vector,
        )
        prepared = self._prepared.get(key)
        if prepared is None:
            kernel = communicator._kernel(self.rank)
            peer_recv = communicator._peer_buffers(movement, movement.destination)[1]
            if vector:
                prepared = kernel.push_bytes(send, peer_recv, send.nbytes)
            else:
                if ("push_send_recv", dtype) not in kernel.functions:
                    return False
                count = send.nbytes // dtype_info(dtype).itemsize
                prepared = kernel.push_send_recv(send, peer_recv, count)
            self._prepared[key] = prepared
        communicator._replay(
            self.rank,
            key,
            lambda: communicator._kernel(self.rank).launch_prepared(prepared),
        )
        return True

    def send_recv(self, send, recv, *, source, destination):
        if self._push_send_recv(self.movement, send, recv):
            return
        peer_recv = self.communicator._peer_buffers(self.movement, destination)[1]
        self._copy(send, peer_recv, send.nbytes)


__all__ = ["P2PCommunicator", "P2PBoundCommunicator"]
