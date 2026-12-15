"""Communication descriptors, runtime calls, and compile-free imports."""

import numpy as np
import pytest

import tensor as tx
from tensor.runtime.communication import (
    BoundCommunication,
    BoundCommunicator,
    CommunicationPlan,
    Communicator,
    Movement,
    Topology,
    buffer_nbytes,
)


class RecordingCommunicator(Communicator):
    def __init__(self, rank=0, world_size=2):
        super().__init__(rank, world_size)
        self.calls = []

    def bind(self, device):
        return RecordingBound(self, device)


class RecordingBound(BoundCommunicator):
    def all_reduce(self, buffer, out=None, *, op="sum"):
        self.communicator.calls.append(("all_reduce", buffer, out, op))

    def all_gather(self, buffer, out):
        self.communicator.calls.append(("all_gather", buffer, out))

    def reduce_scatter(self, buffer, out):
        self.communicator.calls.append(("reduce_scatter", buffer, out))

    def all_to_all(self, buffer, out, *, split_bytes=()):
        self.communicator.calls.append(("all_to_all", buffer, out, split_bytes))

    def send(self, buffer, destination):
        self.communicator.calls.append(("send", buffer, destination))

    def recv(self, buffer, source):
        self.communicator.calls.append(("recv", buffer, source))

    def send_recv(self, send, recv, *, source, destination):
        self.communicator.calls.append(
            ("send_recv", send, recv, source, destination)
        )


def test_topology_movement_and_plan_validation():
    topology = Topology.full(2, bandwidth_gbps=900, latency_us=1.5)
    assert topology.ranks == 2
    assert topology.bandwidth(0, 1) == 900
    assert topology.identity == Topology.full(
        2, bandwidth_gbps=900, latency_us=1.5
    ).identity
    movement = Movement("all_reduce", 4096, "float32", 2)
    assert movement.group == (0, 1)
    assert movement.key[:4] == ("all_reduce", 2, (0, 1), "float32")
    assert buffer_nbytes((32, 32), "float32") == 4096
    assert CommunicationPlan("mscclpp", "memory_channel").key[:3] == (
        "mscclpp",
        "memory_channel",
        "default",
    )
    assert CommunicationPlan("mscclpp", "memory_channel").key == (
        "mscclpp",
        "memory_channel",
        "default",
        1,
        0,
        False,
    )
    with pytest.raises(ValueError, match="sum"):
        Movement("all_to_all", 10, "float32", 2, split_bytes=(4, 4))
    with pytest.raises(ValueError, match="peer"):
        Movement("send", 10, "float32", 2)


def test_bound_communication_uses_tensor_buffers_and_stream_order():
    communicator = RecordingCommunicator()
    with tx.Device(provider="cpu") as device:
        bound = communicator.bind(device)
        bound.capture_safe = True
        source = device.from_numpy(np.arange(8, dtype=np.float32))
        output = device.empty(8, "float32")
        plan = CommunicationPlan("loopback", "direct", capturable=True)
        call = BoundCommunication(
            bound,
            Movement("all_reduce", source.nbytes, "float32", 2),
            plan,
            (source, output),
        )
        assert call.capturable is True
        call.submit()
        assert communicator.calls[-1][0:2] == ("all_reduce", source)
        assert communicator.calls[-1][2] is output
        gather = BoundCommunication(
            bound,
            Movement("all_gather", source.nbytes, "float32", 2),
            plan,
            (source, output),
        )
        gather.submit()
        assert communicator.calls[-1][0:2] == ("all_gather", source)
        assert communicator.calls[-1][2] is output
        paired = BoundCommunication(
            bound,
            Movement(
                "send_recv",
                source.nbytes,
                "float32",
                2,
                source=0,
                destination=1,
            ),
            plan,
            (source, output),
        )
        paired.submit()
        assert communicator.calls[-1][0] == "send_recv"
        assert communicator.calls[-1][3:] == (0, 1)


def test_bound_communication_rejects_wrong_buffer_count():
    communicator = RecordingCommunicator()
    with tx.Device(provider="cpu") as device:
        bound = communicator.bind(device)
        source = device.from_numpy(np.arange(8, dtype=np.float32))
        with pytest.raises(ValueError, match="expects"):
            BoundCommunication(
                bound,
                Movement("all_gather", source.nbytes, "float32", 2),
                CommunicationPlan("loopback", "direct"),
                (source,),
            )


def test_communicator_can_infer_ranks_from_a_local_device_group():
    with tx.Device(provider="cpu") as first, tx.Device(provider="cpu") as second:
        communicator = Communicator(devices=(first, second))
        assert communicator.world_size == 2
        assert communicator.bind(first).rank == 0
        assert communicator.bind(second).rank == 1
        with tx.Device(provider="cpu") as outsider, pytest.raises(
            ValueError, match="outside"
        ):
            communicator.bind(outsider)