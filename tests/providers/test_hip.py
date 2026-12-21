"""Native AMD HIP runtime checks for the custom HSACO artifacts.

Set TENSOR_HIP=1 and TENSOR_HIPCC to run on a machine with TheRock HIP tools.
"""

import os
from pathlib import Path

import numpy as np
import pytest

import tensor as tx

ROOT = Path(__file__).resolve().parents[2]
HIP = pytest.mark.skipif(
    os.environ.get("TENSOR_HIP") != "1" or not os.environ.get("TENSOR_HIPCC"),
    reason="set TENSOR_HIP=1 and TENSOR_HIPCC for native AMD HIP validation",
)


def build(tmp_path, example):
    output = tmp_path / (Path(example).stem + ".tbin")
    tx.build(
        ROOT / "examples" / example,
        output,
        provider="hip",
        target="gfx1031",
        cache_dir=tmp_path / "cache",
    )
    return output


@HIP
def test_hip_elementwise_and_dynamic_affine(tmp_path):
    with tx.Device(provider="hip") as device:
        assert device.info["arch"] == "gfx1031"
        kernel = device.load(build(tmp_path, "elementwise.py"))
        a = device.from_numpy(np.arange(129, dtype=np.float32))
        b = device.ones(129)
        out = device.empty(129)
        kernel.launch(a, b, out)
        np.testing.assert_array_equal(
            out.to_numpy(), np.maximum(2 * np.arange(129, dtype=np.float32) + 1, 0)
        )

        dynamic = device.load(build(tmp_path, "dynamic_affine.py"))
        n = 4097
        values = device.from_numpy(np.arange(n, dtype=np.float32))
        ones = device.ones(n)
        result = device.empty(n)
        dynamic.launch(values, ones, result, scale=2.5)
        np.testing.assert_allclose(
            result.to_numpy(),
            np.maximum(2.5 * np.arange(n, dtype=np.float32) + 1, 0),
        )


@HIP
def test_hip_fp16_gemm_matches_numpy(tmp_path):
    artifact = build(tmp_path, "webgpu_gemm.py")
    rng = np.random.default_rng(3)
    a = rng.normal(size=(33, 37)).astype("float16")
    b = rng.normal(size=(37, 65)).astype("float16")
    bias = rng.normal(size=65).astype("float16")
    expected = np.maximum(a.astype("float32") @ b.astype("float32") + bias, 0).astype(
        "float16"
    )
    with tx.Device(provider="hip") as device:
        actual = device.load(artifact)(
            device.from_numpy(a), device.from_numpy(b), device.from_numpy(bias)
        )
        np.testing.assert_allclose(actual.to_numpy(), expected, rtol=0.01, atol=0.015)


@HIP
def test_hip_dynamic_gemm_matches_numpy(tmp_path):
    artifact = build(tmp_path, "dynamic_gemm.py")
    with tx.Device(provider="hip") as device:
        kernel = device.load(artifact)
        for rows in (1, 31, 32, 33, 65):
            rng = np.random.default_rng(rows)
            a = rng.normal(size=(rows, 32)).astype("float16")
            b = rng.normal(size=(32, 32)).astype("float16")
            expected = (a.astype("float32") @ b.astype("float32")).astype("float16")
            actual = kernel(device.from_numpy(a), device.from_numpy(b))
            np.testing.assert_allclose(
                actual.to_numpy(), expected, rtol=0.01, atol=0.015
            )


@HIP
def test_hip_flash_attention_matches_numpy(tmp_path):
    artifact = build(tmp_path, "flash_attention.py")
    rng = np.random.default_rng(4)
    shape = (1, 8, 128, 64)
    q, k, v = [rng.normal(size=shape).astype("float16") for _ in range(3)]
    scores = q.astype("float32") @ k.astype("float32").swapaxes(-1, -2) * (64**-0.5)
    probability = np.exp(scores - scores.max(-1, keepdims=True))
    probability /= probability.sum(-1, keepdims=True)
    expected = (probability @ v.astype("float32")).astype("float16")
    with tx.Device(provider="hip") as device:
        actual = device.load(artifact)(
            device.from_numpy(q), device.from_numpy(k), device.from_numpy(v)
        )
        np.testing.assert_allclose(actual.to_numpy(), expected, rtol=0.02, atol=0.02)


@HIP
def test_hip_completed_call_tuning_measurement(tmp_path):
    from tensor.compiler.tuning import measure

    artifact = build(tmp_path, "elementwise.py")
    with tx.Device(provider="hip") as device:
        kernel = device.load(artifact)
        values = device.from_numpy(np.arange(129, dtype=np.float32))
        ones = device.ones(129)
        result = device.empty(129)
        timing = measure(
            device,
            lambda: kernel.launch(values, ones, result),
            warmup=1,
            samples=2,
            repeats=2,
        )
        assert timing["metric"] == "completed_seconds"
        assert timing["median_seconds"] > 0
        np.testing.assert_array_equal(
            result.to_numpy(),
            np.maximum(2 * np.arange(129, dtype=np.float32) + 1, 0),
        )


@HIP
def test_hip_session_lifetimes_device_copies_and_events(tmp_path, monkeypatch):
    artifact = build(tmp_path, "elementwise.py")
    with tx.Device(provider="hip") as device:
        with monkeypatch.context() as patch:

            def host_fill(*args, **kwargs):
                raise AssertionError("zeros must not use a host fill")

            patch.setattr(device, "full", host_fill)
            zeros = device.zeros((3, 5), "float32")
            np.testing.assert_array_equal(
                zeros.to_numpy(), np.zeros((3, 5), dtype="float32")
            )

        values = np.arange(15, dtype=np.float32).reshape(3, 5)
        source = device.from_numpy(values)
        destination = device.full((3, 8), -1, "float32")
        destination.copy_columns_from(source, 2)
        expected = np.full((3, 8), -1, dtype=np.float32)
        expected[:, 2:7] = values
        np.testing.assert_array_equal(destination.to_numpy(), expected)

        copied = device.empty((3, 5), "float32")
        copied.copy_from(source.view((3, 5)))
        np.testing.assert_array_equal(copied.to_numpy(), values)
        np.testing.assert_array_equal(source.prefix((2, 5)).to_numpy(), values[:2])

        event = device.record_event()
        assert event.descriptor.flags == 0
        device.wait(event)
        event.release()
        saved = device.from_numpy(values)
        kernel = device.load(artifact)
        ones = device.ones(129)
        result = kernel(device.from_numpy(np.arange(129, dtype=np.float32)), ones)
        np.testing.assert_allclose(
            result.to_numpy(),
            np.maximum(2 * np.arange(129, dtype=np.float32) + 1, 0),
        )

    with pytest.raises(RuntimeError, match="closed"):
        saved.to_numpy()
    with device:
        with pytest.raises(RuntimeError, match="previous"):
            saved.to_numpy()
        kernel = device.load(artifact)
        result = kernel(
            device.from_numpy(np.arange(129, dtype=np.float32)), device.ones(129)
        )
        np.testing.assert_allclose(
            result.to_numpy(),
            np.maximum(2 * np.arange(129, dtype=np.float32) + 1, 0),
        )
