"""Opt-in local multi-GPU NCCL transport checks without a framework dependency."""

import os

import numpy as np
import pytest

import tensor as tx

pytestmark = pytest.mark.skipif(
    os.environ.get("TENSOR_NCCL_CUDA") != "1",
    reason="set TENSOR_NCCL_CUDA=1 with two CUDA devices and NCCL",
)


def devices():
    try:
        first = tx.Device(0)
        second = tx.Device(1)
    except Exception as exc:
        pytest.skip(f"two CUDA devices unavailable: {exc}")
    return first, second


def test_nccl_all_reduce_all_gather_and_reduce_scatter():
    from tensor.providers.cuda.communication import NCCLCommunicator

    first, second = devices()
    with first, second, NCCLCommunicator((first, second)) as communicator:
        left, right = communicator.bind(first), communicator.bind(second)
        a = first.from_numpy(np.array([1, 2], dtype=np.float32))
        b = second.from_numpy(np.array([3, 4], dtype=np.float32))
        left.all_reduce(a)
        right.all_reduce(b)
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(a.to_numpy(), [4, 6])
        np.testing.assert_array_equal(b.to_numpy(), [4, 6])

        gathered_a = first.empty(4, "float32")
        gathered_b = second.empty(4, "float32")
        left.all_gather(a, gathered_a)
        right.all_gather(b, gathered_b)
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(gathered_a.to_numpy(), [4, 6, 4, 6])
        np.testing.assert_array_equal(gathered_b.to_numpy(), [4, 6, 4, 6])

        full_a = first.from_numpy(np.array([1, 2, 3, 4], dtype=np.float32))
        full_b = second.from_numpy(np.array([5, 6, 7, 8], dtype=np.float32))
        reduced_a = first.empty(2, "float32")
        reduced_b = second.empty(2, "float32")
        left.reduce_scatter(full_a, reduced_a)
        right.reduce_scatter(full_b, reduced_b)
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(reduced_a.to_numpy(), [6, 8])
        np.testing.assert_array_equal(reduced_b.to_numpy(), [10, 12])


def test_nccl_all_to_all_and_paired_send_recv():
    from tensor.providers.cuda.communication import NCCLCommunicator

    first, second = devices()
    with first, second, NCCLCommunicator((first, second)) as communicator:
        left, right = communicator.bind(first), communicator.bind(second)
        a = first.from_numpy(np.array([1, 2, 3, 4], dtype=np.float32))
        b = second.from_numpy(np.array([5, 6, 7, 8], dtype=np.float32))
        out_a = first.empty(4, "float32")
        out_b = second.empty(4, "float32")
        left.all_to_all(a, out_a)
        right.all_to_all(b, out_b)
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(out_a.to_numpy(), [1, 2, 5, 6])
        np.testing.assert_array_equal(out_b.to_numpy(), [3, 4, 7, 8])

        send_a = first.from_numpy(np.array([9, 10], dtype=np.float32))
        send_b = second.from_numpy(np.array([11, 12], dtype=np.float32))
        recv_a = first.empty(2, "float32")
        recv_b = second.empty(2, "float32")
        left.send_recv(send_a, recv_a, source=1, destination=1)
        right.send_recv(send_b, recv_b, source=0, destination=0)
        first.synchronize()
        second.synchronize()
        np.testing.assert_array_equal(recv_a.to_numpy(), [11, 12])
        np.testing.assert_array_equal(recv_b.to_numpy(), [9, 10])