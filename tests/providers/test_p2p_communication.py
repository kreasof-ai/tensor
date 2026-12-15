"""Opt-in local multi-GPU checks for Tensor-native P2P communication."""

import os

import numpy as np
import pytest

import tensor as tx
from tensor.runtime.communication import BoundCommunication, CommunicationPlan, Movement

pytestmark = pytest.mark.skipif(
    os.environ.get("TENSOR_P2P_CUDA") != "1",
    reason="set TENSOR_P2P_CUDA=1 with two CUDA devices",
)


def submit(communicator, endpoints, movement, buffers, plan=None):
    communicator.begin_call()
    calls = [
        BoundCommunication(
            endpoint,
            movement,
            plan or CommunicationPlan("p2p", "auto"),
            buffers[rank],
        )
        for rank, endpoint in enumerate(endpoints)
    ]
    for call in calls:
        call.submit()
    return calls


def test_p2p_replayed_calls_match_reference():
    from tensor.providers.cuda.p2p import P2PCommunicator

    try:
        first = tx.Device(0)
        second = tx.Device(1)
    except Exception as exc:
        pytest.skip(f"two CUDA devices unavailable: {exc}")

    with first, second, P2PCommunicator((first, second)) as communicator:
        endpoints = (communicator.bind(first), communicator.bind(second))
        a = first.from_numpy(np.array([1, 2], dtype=np.float32))
        b = second.from_numpy(np.array([3, 4], dtype=np.float32))
        out_a, out_b = first.empty(2, "float32"), second.empty(2, "float32")
        movement = Movement("all_reduce", 8, "float32", 2)
        calls = submit(
            communicator,
            endpoints,
            movement,
            [(a, out_a), (b, out_b)],
        )
        for call in calls:
            call.submit()
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(out_a.to_numpy(), [4, 6])
        np.testing.assert_array_equal(out_b.to_numpy(), [4, 6])


@pytest.mark.parametrize("dtype", ("float32", "bfloat16"))
def test_p2p_vector_primitives_match_reference(dtype):
    from tensor.providers.cuda.p2p import P2PCommunicator

    try:
        first = tx.Device(0)
        second = tx.Device(1)
    except Exception as exc:
        pytest.skip(f"two CUDA devices unavailable: {exc}")

    count = 1024
    width = 4 if dtype == "float32" else 2
    with first, second, P2PCommunicator((first, second)) as communicator:
        endpoints = (communicator.bind(first), communicator.bind(second))
        a = first.from_numpy(np.full(count, 1, dtype=np.float32), dtype=dtype)
        b = second.from_numpy(np.full(count, 2, dtype=np.float32), dtype=dtype)
        out_a = first.empty(count, dtype)
        out_b = second.empty(count, dtype)
        movement = Movement("all_reduce", count * width, dtype, 2)
        submit(communicator, endpoints, movement, [(a, out_a), (b, out_b)])
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(out_a.to_numpy(), np.full(count, 3))
        np.testing.assert_array_equal(out_b.to_numpy(), np.full(count, 3))

        gathered_a = first.empty(count * 2, dtype)
        gathered_b = second.empty(count * 2, dtype)
        movement = Movement("all_gather", count * width, dtype, 2)
        submit(
            communicator,
            endpoints,
            movement,
            [(a, gathered_a), (b, gathered_b)],
        )
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(
            gathered_a.to_numpy(), np.concatenate([np.ones(count), np.full(count, 2)])
        )
        np.testing.assert_array_equal(
            gathered_b.to_numpy(), np.concatenate([np.ones(count), np.full(count, 2)])
        )

        full_a = first.from_numpy(np.ones(count * 2, dtype=np.float32), dtype=dtype)
        full_b = second.from_numpy(np.full(count * 2, 2, dtype=np.float32), dtype=dtype)
        reduced_a = first.empty(count, dtype)
        reduced_b = second.empty(count, dtype)
        movement = Movement("reduce_scatter", count * width, dtype, 2)
        submit(
            communicator,
            endpoints,
            movement,
            [(full_a, reduced_a), (full_b, reduced_b)],
        )
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(reduced_a.to_numpy(), np.full(count, 3))
        np.testing.assert_array_equal(reduced_b.to_numpy(), np.full(count, 3))

        exchange_a = first.from_numpy(
            np.concatenate([np.ones(count), np.full(count, 3)]).astype(np.float32),
            dtype=dtype,
        )
        exchange_b = second.from_numpy(
            np.concatenate([np.full(count, 2), np.full(count, 4)]).astype(np.float32),
            dtype=dtype,
        )
        out_a = first.empty(count * 2, dtype)
        out_b = second.empty(count * 2, dtype)
        movement = Movement(
            "all_to_all",
            count * width * 2,
            dtype,
            2,
            split_bytes=(count * width, count * width),
        )
        submit(
            communicator,
            endpoints,
            movement,
            [(exchange_a, out_a), (exchange_b, out_b)],
        )
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(
            out_a.to_numpy(), np.concatenate([np.ones(count), np.full(count, 2)])
        )
        np.testing.assert_array_equal(
            out_b.to_numpy(), np.concatenate([np.full(count, 3), np.full(count, 4)])
        )

        recv_a = first.empty(count, dtype)
        recv_b = second.empty(count, dtype)
        movements = [
            Movement("send_recv", count * width, dtype, 2, source=1, destination=1),
            Movement("send_recv", count * width, dtype, 2, source=0, destination=0),
        ]
        communicator.begin_call()
        calls = [
            BoundCommunication(
                endpoints[rank],
                movements[rank],
                CommunicationPlan("p2p", "auto"),
                (a, recv_a) if rank == 0 else (b, recv_b),
            )
            for rank in range(2)
        ]
        for call in calls:
            call.submit()
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(recv_a.to_numpy(), np.full(count, 2))
        np.testing.assert_array_equal(recv_b.to_numpy(), np.full(count, 1))


@pytest.mark.parametrize("one_shot_bytes", (0, 256 << 10))
def test_p2p_primitives_match_reference(one_shot_bytes):
    from tensor.providers.cuda.p2p import P2PCommunicator

    try:
        first = tx.Device(0)
        second = tx.Device(1)
    except Exception as exc:
        pytest.skip(f"two CUDA devices unavailable: {exc}")

    with (
        first,
        second,
        P2PCommunicator((first, second), one_shot_bytes=one_shot_bytes) as communicator,
    ):
        left, right = communicator.bind(first), communicator.bind(second)
        endpoints = (left, right)
        a = first.from_numpy(np.array([1, 2], dtype=np.float32))
        b = second.from_numpy(np.array([3, 4], dtype=np.float32))
        movement = Movement("all_reduce", 8, "float32", 2)
        submit(communicator, endpoints, movement, [(a,), (b,)])
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(a.to_numpy(), [4, 6])
        np.testing.assert_array_equal(b.to_numpy(), [4, 6])

        gathered_a = first.empty(4, "float32")
        gathered_b = second.empty(4, "float32")
        movement = Movement("all_gather", 8, "float32", 2)
        submit(
            communicator,
            endpoints,
            movement,
            [(a, gathered_a), (b, gathered_b)],
        )
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(gathered_a.to_numpy(), [4, 6, 4, 6])
        np.testing.assert_array_equal(gathered_b.to_numpy(), [4, 6, 4, 6])

        full_a = first.from_numpy(np.array([1, 2, 3, 4], dtype=np.float32))
        full_b = second.from_numpy(np.array([5, 6, 7, 8], dtype=np.float32))
        reduced_a = first.empty(2, "float32")
        reduced_b = second.empty(2, "float32")
        movement = Movement("reduce_scatter", 8, "float32", 2)
        submit(
            communicator,
            endpoints,
            movement,
            [(full_a, reduced_a), (full_b, reduced_b)],
        )
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(reduced_a.to_numpy(), [6, 8])
        np.testing.assert_array_equal(reduced_b.to_numpy(), [10, 12])

        exchange_a = first.from_numpy(np.array([1, 2, 3, 4], dtype=np.float32))
        exchange_b = second.from_numpy(np.array([5, 6, 7, 8], dtype=np.float32))
        out_a = first.empty(4, "float32")
        out_b = second.empty(4, "float32")
        movement = Movement("all_to_all", 16, "float32", 2, split_bytes=(8, 8))
        submit(
            communicator,
            endpoints,
            movement,
            [(exchange_a, out_a), (exchange_b, out_b)],
        )
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(out_a.to_numpy(), [1, 2, 5, 6])
        np.testing.assert_array_equal(out_b.to_numpy(), [3, 4, 7, 8])

        send_a = first.from_numpy(np.array([9, 10], dtype=np.float32))
        send_b = second.from_numpy(np.array([11, 12], dtype=np.float32))
        recv_a = first.empty(2, "float32")
        recv_b = second.empty(2, "float32")
        movements = [
            Movement("send_recv", 8, "float32", 2, source=1, destination=1),
            Movement("send_recv", 8, "float32", 2, source=0, destination=0),
        ]
        communicator.begin_call()
        calls = [
            BoundCommunication(
                endpoints[rank],
                movements[rank],
                CommunicationPlan("p2p", "auto"),
                (send_a, recv_a) if rank == 0 else (send_b, recv_b),
            )
            for rank in range(2)
        ]
        for call in calls:
            call.submit()
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(recv_a.to_numpy(), [11, 12])
        np.testing.assert_array_equal(recv_b.to_numpy(), [9, 10])


def test_p2p_four_rank_primitives_match_reference():
    from tensor.providers.cuda.p2p import P2PCommunicator

    try:
        devices = tuple(tx.Device(rank) for rank in range(4))
    except Exception as exc:
        pytest.skip(f"four CUDA devices unavailable: {exc}")

    with (
        devices[0],
        devices[1],
        devices[2],
        devices[3],
        P2PCommunicator(devices) as communicator,
    ):
        endpoints = tuple(communicator.bind(device) for device in devices)
        inputs = [
            device.from_numpy(np.array([rank + 1, rank + 2], dtype=np.float32))
            for rank, device in enumerate(devices)
        ]
        movement = Movement("all_reduce", 8, "float32", 4)
        submit(communicator, endpoints, movement, [(value,) for value in inputs])
        for device in devices:
            device.synchronize()
        for value in inputs:
            np.testing.assert_array_equal(value.to_numpy(), [10, 14])

        gathered = [device.empty(8, "float32") for device in devices]
        movement = Movement("all_gather", 8, "float32", 4)
        submit(
            communicator,
            endpoints,
            movement,
            [(inputs[rank], gathered[rank]) for rank in range(4)],
        )
        for device in devices:
            device.synchronize()
        for value in gathered:
            np.testing.assert_array_equal(value.to_numpy(), [10, 14] * 4)

        full = [
            device.from_numpy(np.arange(rank * 4 + 1, rank * 4 + 5, dtype=np.float32))
            for rank, device in enumerate(devices)
        ]
        reduced = [device.empty(1, "float32") for device in devices]
        movement = Movement("reduce_scatter", 4, "float32", 4)
        submit(
            communicator,
            endpoints,
            movement,
            [(full[rank], reduced[rank]) for rank in range(4)],
        )
        for device in devices:
            device.synchronize()
        expected = [[28], [32], [36], [40]]
        for value, wanted in zip(reduced, expected):
            np.testing.assert_array_equal(value.to_numpy(), wanted)

        exchange = [
            device.from_numpy(np.arange(rank * 8 + 1, rank * 8 + 9, dtype=np.float32))
            for rank, device in enumerate(devices)
        ]
        out = [device.empty(8, "float32") for device in devices]
        movement = Movement("all_to_all", 32, "float32", 4, split_bytes=(8, 8, 8, 8))
        submit(
            communicator,
            endpoints,
            movement,
            [(exchange[rank], out[rank]) for rank in range(4)],
        )
        for device in devices:
            device.synchronize()
        expected = [
            [1, 2, 9, 10, 17, 18, 25, 26],
            [3, 4, 11, 12, 19, 20, 27, 28],
            [5, 6, 13, 14, 21, 22, 29, 30],
            [7, 8, 15, 16, 23, 24, 31, 32],
        ]
        for value, wanted in zip(out, expected):
            np.testing.assert_array_equal(value.to_numpy(), wanted)

        send = [
            device.from_numpy(np.array([rank * 2 + 1, rank * 2 + 2], dtype=np.float32))
            for rank, device in enumerate(devices)
        ]
        recv = [device.empty(2, "float32") for device in devices]
        movements = [
            Movement(
                "send_recv",
                8,
                "float32",
                4,
                source=(rank - 1) % 4,
                destination=(rank + 1) % 4,
            )
            for rank in range(4)
        ]
        communicator.begin_call()
        calls = [
            BoundCommunication(
                endpoints[rank],
                movements[rank],
                CommunicationPlan("p2p", "auto"),
                (send[rank], recv[rank]),
            )
            for rank in range(4)
        ]
        for call in calls:
            call.submit()
        for device in devices:
            device.synchronize()
        for rank, value in enumerate(recv):
            source = (rank - 1) % 4
            np.testing.assert_array_equal(
                value.to_numpy(), [source * 2 + 1, source * 2 + 2]
            )


@pytest.mark.parametrize("one_shot_bytes", (0, 256 << 10))
def test_p2p_bfloat16_reduction_matches_reference(one_shot_bytes):
    from tensor.providers.cuda.p2p import P2PCommunicator

    try:
        first = tx.Device(0)
        second = tx.Device(1)
    except Exception as exc:
        pytest.skip(f"two CUDA devices unavailable: {exc}")

    with (
        first,
        second,
        P2PCommunicator((first, second), one_shot_bytes=one_shot_bytes) as communicator,
    ):
        endpoints = (communicator.bind(first), communicator.bind(second))
        a = first.from_numpy(np.array([1.5, -2.0], dtype=np.float32), dtype="bfloat16")
        b = second.from_numpy(np.array([3.0, 4.25], dtype=np.float32), dtype="bfloat16")
        movement = Movement("all_reduce", 4, "bfloat16", 2)
        submit(communicator, endpoints, movement, [(a,), (b,)])
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(
            a.to_numpy(), np.array([4.5, 2.25], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            b.to_numpy(), np.array([4.5, 2.25], dtype=np.float32)
        )
