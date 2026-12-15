"""Provider-neutral communication plans and stream-ordered runtime calls.

The communication compiler may choose algorithms without importing this module's
runtime dependencies. Providers implement ``Communicator``; AKAS supplies the
higher-level parallel semantics and graph composition.
"""

from dataclasses import dataclass
from math import prod

from tensor.runtime.dtypes import dtype as dtype_info

_KINDS = frozenset(
    {"all_reduce", "all_gather", "reduce_scatter", "all_to_all", "send", "recv", "send_recv"}
)


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Topology:
    """A rank graph with directed per-link latency and bandwidth."""

    name: str
    bandwidth_gbps: tuple[tuple[float, ...], ...]
    latency_us: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self):
        ranks = len(self.bandwidth_gbps)
        if not self.name or ranks < 2:
            raise ValueError("topology needs a name and at least two ranks")
        if any(
            len(row) != ranks
            or any(not isinstance(value, (int, float)) or value < 0 for value in row)
            for row in self.bandwidth_gbps
        ):
            raise ValueError("topology bandwidth must be a nonnegative square matrix")
        if self.latency_us and (
            len(self.latency_us) != ranks
            or any(
                len(row) != ranks
                or any(
                    not isinstance(value, (int, float)) or value < 0 for value in row
                )
                for row in self.latency_us
            )
        ):
            raise ValueError("topology latency must be a nonnegative square matrix")
        for rank, row in enumerate(self.bandwidth_gbps):
            if row[rank] != 0:
                raise ValueError("topology diagonal bandwidth must be zero")

    @classmethod
    def full(cls, ranks, *, bandwidth_gbps, latency_us=0.0, name="full"):
        return cls(
            name,
            tuple(
                tuple(0.0 if i == j else float(bandwidth_gbps) for j in range(ranks))
                for i in range(ranks)
            ),
            tuple(
                tuple(0.0 if i == j else float(latency_us) for j in range(ranks))
                for i in range(ranks)
            ),
        )

    @property
    def ranks(self):
        return len(self.bandwidth_gbps)

    @property
    def identity(self):
        import hashlib
        import json

        payload = json.dumps(
            [self.name, self.bandwidth_gbps, self.latency_us],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:24]

    def bandwidth(self, source, destination):
        if source == destination:
            raise ValueError("local communication does not use an inter-rank link")
        return self.bandwidth_gbps[source][destination]


@dataclass(frozen=True)
class Movement:
    """One provider-neutral data movement in a distributed program."""

    kind: str
    bytes: int
    dtype: str
    world_size: int
    group: tuple[int, ...] = ()
    split_bytes: tuple[int, ...] = ()
    source: int | None = None
    destination: int | None = None
    graph_capture: bool = False

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError(f"unknown communication kind: {self.kind}")
        _positive(self.bytes, "bytes")
        _positive(self.world_size, "world_size")
        if self.world_size < 2:
            raise ValueError("communication needs at least two ranks")
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ValueError("movement needs a dtype")
        group = self.group or tuple(range(self.world_size))
        if (
            len(set(group)) != len(group)
            or any(type(rank) is not int or not 0 <= rank < self.world_size for rank in group)
            or len(group) < 2
        ):
            raise ValueError("movement group must contain distinct ranks")
        if self.split_bytes and (
            any(type(value) is not int or value < 0 for value in self.split_bytes)
            or sum(self.split_bytes) != self.bytes
        ):
            raise ValueError("split_bytes must be nonnegative and sum to bytes")
        if self.kind in ("send", "recv"):
            peer = self.destination if self.kind == "send" else self.source
            if type(peer) is not int or peer not in group:
                raise ValueError(f"{self.kind} needs a peer rank in its group")
        elif self.kind == "send_recv":
            if (
                type(self.source) is not int
                or type(self.destination) is not int
                or self.source not in group
                or self.destination not in group
            ):
                raise ValueError("send_recv needs source and destination ranks in its group")
        elif self.source is not None or self.destination is not None:
            raise ValueError("only point-to-point movements name a source or destination")
        object.__setattr__(self, "group", tuple(group))
        object.__setattr__(self, "split_bytes", tuple(self.split_bytes))

    @property
    def key(self):
        return (
            self.kind,
            self.world_size,
            self.group,
            self.dtype,
            self.split_bytes,
            self.source,
            self.destination,
            self.graph_capture,
        )


@dataclass(frozen=True)
class CommunicationPlan:
    """A selected communication algorithm and its resource requirements."""

    backend: str
    algorithm: str
    protocol: str = "default"
    channels: int = 1
    chunk_bytes: int = 0
    predicted_seconds: float = 0.0
    predicted_bandwidth_gbps: float = 0.0
    workspace_bytes: int = 0
    capturable: bool = False

    def __post_init__(self):
        if not self.backend or not self.algorithm or not self.protocol:
            raise ValueError("communication plan needs backend, algorithm and protocol")
        _positive(self.channels, "channels")
        if type(self.chunk_bytes) is not int or self.chunk_bytes < 0:
            raise ValueError("chunk_bytes must be a nonnegative integer")
        if type(self.workspace_bytes) is not int or self.workspace_bytes < 0:
            raise ValueError("workspace_bytes must be a nonnegative integer")
        for name in ("predicted_seconds", "predicted_bandwidth_gbps"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be nonnegative")

    @property
    def key(self):
        return (
            self.backend,
            self.algorithm,
            self.protocol,
            self.channels,
            self.chunk_bytes,
            self.capturable,
        )


class Communicator:
    """A rank-local endpoint that providers bind to a device session.

    A provider may represent either an explicitly ranked distributed endpoint
    or a caller-formed group of local device sessions. Local groups infer their
    rank when bound, which keeps the first CUDA implementation independent of a
    process-group bootstrap.
    """

    def __init__(self, rank=None, world_size=None, *, devices=()):
        if devices:
            if rank is not None or world_size is not None:
                raise ValueError("local device groups infer rank and world size")
            if len(devices) < 2 or any(
                device is None for device in devices
            ):
                raise ValueError("a local communicator needs at least two devices")
            self.devices = tuple(devices)
            self.rank = None
            self.world_size = len(self.devices)
        else:
            if type(rank) is not int or type(world_size) is not int:
                raise ValueError("communicator rank and world size must be integers")
            if world_size < 2 or not 0 <= rank < world_size:
                raise ValueError("communicator rank must be inside its world")
            self.devices = ()
            self.rank, self.world_size = rank, world_size

    def bind(self, device):
        return BoundCommunicator(self, device)


class BoundCommunicator:
    """Communication operations ordered on the bound device's stream."""

    capture_safe = False

    def __init__(self, communicator, device):
        if not isinstance(communicator, Communicator):
            raise TypeError("communicator must implement Tensor's Communicator interface")
        if getattr(device, "ordinal", None) is None:
            raise ValueError("communication requires a device session")
        self.communicator = communicator
        self.device = device
        self.world_size = communicator.world_size
        if communicator.devices:
            try:
                self.rank = next(
                    index
                    for index, candidate in enumerate(communicator.devices)
                    if candidate is device
                )
            except StopIteration as exc:
                raise ValueError("device is outside this communicator's group") from exc
        else:
            self.rank = communicator.rank

    def all_reduce(self, buffer, out=None, *, op="sum"):
        raise NotImplementedError

    def all_gather(self, buffer, out):
        raise NotImplementedError

    def reduce_scatter(self, buffer, out):
        raise NotImplementedError

    def all_to_all(self, buffer, out, *, split_bytes=()):
        raise NotImplementedError

    def send(self, buffer, destination):
        raise NotImplementedError

    def recv(self, buffer, source):
        raise NotImplementedError

    def send_recv(self, send, recv, *, source, destination):
        """Paired point-to-point exchange, the deadlock-safe PP primitive."""
        raise NotImplementedError


class BoundCommunication:
    """A runtime call that AKAS can place beside kernel calls in an execution plan."""

    def __init__(self, communicator, movement, plan, buffers):
        if not isinstance(communicator, BoundCommunicator):
            raise TypeError("bind a Tensor Communicator before submitting a movement")
        if not isinstance(movement, Movement) or not isinstance(plan, CommunicationPlan):
            raise TypeError("communication calls need a Movement and CommunicationPlan")
        self.communicator, self.movement, self.plan = communicator, movement, plan
        self.buffers = tuple(buffers)
        self.capturable = plan.capturable and communicator.capture_safe
        self._fast_submit = None
        register = getattr(communicator, "register_buffers", None)
        if callable(register):
            register(movement, self.buffers)
        expected = 1 if movement.kind in ("all_reduce", "send", "recv") else 2
        if len(self.buffers) not in (
            (1, 2) if movement.kind == "all_reduce" else (expected,)
        ):
            raise ValueError(f"{movement.kind} expects {expected} buffers")
        for buffer in self.buffers:
            if getattr(buffer, "nbytes", None) is None or getattr(buffer, "dtype", None) is None:
                raise TypeError("communication buffers must be Tensor buffers")
        if self.buffers[0].nbytes < movement.bytes:
            raise ValueError("input buffer is smaller than the declared movement")

    def submit(self):
        if self._fast_submit is not None:
            return self._fast_submit()
        result = self._submit()
        prepare = getattr(self.communicator, "prepare_submit", None)
        if callable(prepare):
            fast = prepare(self.movement, self.buffers)
            if callable(fast):
                self._fast_submit = fast
        return result

    def _submit(self):
        kind = self.movement.kind
        self.communicator.movement = self.movement
        if kind == "all_reduce":
            out = self.buffers[1] if len(self.buffers) == 2 else None
            return self.communicator.all_reduce(self.buffers[0], out)
        if kind == "all_gather":
            return self.communicator.all_gather(self.buffers[0], self.buffers[1])
        if kind == "reduce_scatter":
            return self.communicator.reduce_scatter(self.buffers[0], self.buffers[1])
        if kind == "all_to_all":
            return self.communicator.all_to_all(
                self.buffers[0],
                self.buffers[1],
                split_bytes=self.movement.split_bytes,
            )
        if kind == "send_recv":
            return self.communicator.send_recv(
                self.buffers[0],
                self.buffers[1],
                source=self.movement.source,
                destination=self.movement.destination,
            )
        if kind == "send":
            return self.communicator.send(self.buffers[0], self.movement.destination)
        return self.communicator.recv(self.buffers[0], self.movement.source)

    def launch(self):
        """Alias matching Tensor's executable submission vocabulary."""
        return self.submit()


def buffer_nbytes(shape, dtype):
    """Byte count for a movement's local buffer declaration."""
    return prod(shape) * dtype_info(dtype).itemsize