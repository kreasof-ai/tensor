# Vendored MSCCL++ device primitives

This directory contains the minimal CUDA device-side headers from
[MSCCL++](https://github.com/microsoft/mscclpp) reserved for Tensor's isolated
communication primitive work. It is not the MSCCL++ runtime and is not an
enabled communicator provider.

Included surface:

- `MemoryChannelDeviceHandle`: `put`, `get`, `read`, `write`, `signal`, `wait`
- `MemoryDevice2DeviceSemaphoreDeviceHandle`
- Vectorized copy, atomic, polling, and packet helpers required by those headers

Excluded deliberately:

- Host `MemoryChannel`, `Communicator`, `Connection`, and bootstrap
- `Executor`, `ProxyService`, FIFO, NVLS, RDMA/IB, and port channels
- The NCCL compatibility library, Python package, DSL, and algorithm collection

Tensor owns peer discovery, IPC mapping, semaphore allocation, kernel
construction, and stream submission. The headers are vendored from MSCCL++
commit `b7eb7834af1d176d55ead3e4072e9ca408d044a5` under the MIT license in
`LICENSE`.