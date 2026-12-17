"""Matched resident-kernel comparison for Tensor's WebGPU and AMD HIP providers.

The five workload families mirror README's CUDA showcase: FP16 matmul, Flash
Attention, dense MLA decode, GGUF prefill, and GGUF single-row decode. GGUF
kernels come from the sibling AKAS checkout; pass --akas if it is elsewhere.
Compilation and host transfers are excluded from timing. Each sample submits
preallocated kernel calls and synchronizes the provider, matching Tensor's
portable completed-call latency metric.
"""
# Benchmark trials retain compiler/runtime failures and continue other cases.
# ruff: noqa: BLE001

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import tensor as tx
from tensor.artifacts.format import read_artifact
from tools.validation.webgpu_validation import specialize

M, N, K = 128, 1024, 1024
MLA_BATCH, MLA_HEADS, MLA_LENGTH = 1, 16, 1024
MLA_SPLITS, MLA_BLOCK_N, MLA_BLOCK_M, MLA_VALUE_DIM = 8, 16, 4, 512
GGUF_N = GGUF_K = 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def matmul_source():
    text = (ROOT / "examples" / "webgpu_gemm.py").read_text()
    return specialize(
        text,
        {
            "M": M,
            "N": N,
            "K": K,
            "DTYPE": "float16",
            "OUTPUT_DTYPE": "float16",
            "TRANSPOSE_B": False,
            "USE_BIAS": False,
            "RELU": False,
            "BLOCK": 32,
            "BLOCK_K": 16,
        },
    )


def attention_source():
    text = (ROOT / "examples" / "flash_attention.py").read_text()
    return specialize(
        text,
        {
            "BATCH": 1,
            "HEADS": 8,
            "SEQ_LEN": 512,
            "HEAD_DIM": 64,
            "IS_CAUSAL": False,
            "BLOCK_M": 8,
            "BLOCK_N": 16,
        },
    )


def mla_sources():
    partial = f"""from benchmarks.kernels.showcase.kernels import mla_partial
def tensor_export():
    return {{'kernel': mla_partial({MLA_BATCH}, {MLA_HEADS}, {MLA_LENGTH},
        splits={MLA_SPLITS}, block_n={MLA_BLOCK_N}, threads=128,
        value_dim={MLA_VALUE_DIM}, block_m={MLA_BLOCK_M}),
        'outputs': ['parts', 'lse']}}
"""
    merge = f"""from benchmarks.kernels.showcase.kernels import mla_merge
def tensor_export():
    return {{'kernel': mla_merge({MLA_BATCH}, {MLA_HEADS}, {MLA_SPLITS}),
        'outputs': ['out']}}
"""
    return partial, merge


def gguf_source(encoding, rows):
    if rows == 1:
        factory = "gemv_packed"
    else:
        factory = "_packed"
    return f"""from akas.ops.linear.webgpu import {factory}
def tensor_export():
    return {{'kernel': {factory}({{'r': {rows}, 'k': {GGUF_K}, 'o': {GGUF_N},
        'type': {encoding}}}), 'outputs': ['out']}}
"""


def cases():
    result = [
        {"name": "matmul-128x1024x1024", "kind": "matmul"},
        {"name": "flash-attention-b1-h8-s512-d64", "kind": "attention"},
        {"name": "mla-decode-b1-h16-s1024", "kind": "mla"},
    ]
    for encoding, label in ((2, "q4_0"), (12, "q4_k"), (14, "q6_k")):
        result.append(
            {
                "name": f"gguf-prefill-{label}-m32-n1024-k1024",
                "kind": "gguf_prefill",
                "encoding": encoding,
            }
        )
        result.append(
            {
                "name": f"gguf-decode-{label}-n1024-k1024",
                "kind": "gguf_decode",
                "encoding": encoding,
            }
        )
    return result


def build_case(out, cache, name, source, provider, target):
    directory = out / "sources"
    directory.mkdir(parents=True, exist_ok=True)
    source_path = directory / f"{name}-{provider}.py"
    source_path.write_text(source)
    artifact = out / "artifacts" / f"{name}-{provider}.tbin"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.unlink(missing_ok=True)
    started = time.perf_counter()
    result = tx.build(
        source_path,
        artifact,
        provider=provider,
        target=target,
        cache_dir=cache,
    )
    result["wall_build_seconds"] = time.perf_counter() - started
    manifest, files = read_artifact(artifact)
    return artifact, manifest, files, result


def raw_weights(encoding, rng):
    from akas.quantization.storage.ggml import ENCODINGS

    _, block, size = ENCODINGS[encoding]
    blocks = GGUF_N * GGUF_K // block
    raw = rng.integers(0, 256, size=(blocks, size), dtype=np.uint8)
    if encoding == 2:
        raw[:, :2] = np.array([0x00, 0x3C], dtype=np.uint8)
    elif encoding == 12:
        raw[:, :2] = np.array([0x00, 0x3C], dtype=np.uint8)
        raw[:, 2:4] = 0
        raw[:, 4:16] = 1
    elif encoding == 14:
        raw[:, 192:208] = 1
        raw[:, 208:210] = np.array([0x00, 0x3C], dtype=np.uint8)
    else:
        raise ValueError(f"unsupported benchmark GGML encoding {encoding}")
    return raw.reshape(-1)


def pack_words(raw):
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    if raw.size % 4:
        raw = np.pad(raw, (0, 4 - raw.size % 4))
    return raw.view(np.uint32)


def input_data(case, rng):
    kind = case["kind"]
    if kind == "matmul":
        a = rng.normal(size=(M, K)).astype(np.float16)
        b = rng.normal(size=(K, N)).astype(np.float16)
        expected = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
        return {"a": a, "b": b}, expected, 0.02, 0.02
    if kind == "attention":
        shape = (1, 8, 512, 64)
        q, k, v = [rng.normal(size=shape).astype(np.float16) for _ in range(3)]
        scores = q.astype(np.float32) @ k.astype(np.float32).swapaxes(-1, -2)
        scores *= 64**-0.5
        probability = np.exp(scores - scores.max(-1, keepdims=True))
        probability /= probability.sum(-1, keepdims=True)
        expected = (probability @ v.astype(np.float32)).astype(np.float16)
        return {"q": q, "k": k, "v": v}, expected, 0.02, 0.02
    if kind == "mla":
        q = rng.normal(size=(MLA_BATCH, MLA_HEADS, 576)).astype(np.float16)
        cache = rng.normal(size=(MLA_BATCH, MLA_LENGTH, 576)).astype(np.float16)
        scores = q.astype(np.float32) @ cache.astype(np.float32).swapaxes(-1, -2)
        scores *= 576**-0.5
        probability = np.exp(scores - scores.max(-1, keepdims=True))
        probability /= probability.sum(-1, keepdims=True)
        expected = (probability @ cache[..., :512].astype(np.float32)).astype(
            np.float16
        )
        return {"q": q, "cache": cache}, expected, 0.03, 0.03
    if kind in ("gguf_prefill", "gguf_decode"):
        from akas.quantization.weights.ggml.kernel import decode_host

        encoding = case["encoding"]
        raw = raw_weights(encoding, rng)
        decoded = decode_host(raw, encoding).reshape(GGUF_N, GGUF_K)
        if kind == "gguf_prefill":
            x = rng.normal(size=(32, GGUF_K)).astype(np.float32)
            operands_x = x.astype(np.float16).astype(np.float32)
            operands_w = decoded.astype(np.float16).astype(np.float32)
            expected = (operands_x @ operands_w.T).reshape(-1)
            return (
                {"x": x.reshape(-1), "w": pack_words(raw)},
                expected,
                0.03,
                0.05,
            )
        x = rng.normal(size=GGUF_K).astype(np.float32)
        expected = decoded @ x
        return {"x": x, "w": pack_words(raw)}, expected, 0.001, 0.001
    raise ValueError(kind)


def release_all(values):
    for value in values:
        if value is not None:
            value.release()


def measure(device, call, warmup, samples, repeats):
    for _ in range(warmup):
        call()
    device.synchronize()
    observations = []
    for _ in range(samples):
        started = time.perf_counter()
        for _ in range(repeats):
            call()
        device.synchronize()
        observations.append((time.perf_counter() - started) / repeats)
    return {
        "median_seconds": statistics.median(observations),
        "min_seconds": min(observations),
        "max_seconds": max(observations),
        "samples_seconds": observations,
        "warmup": warmup,
        "samples": samples,
        "repeats": repeats,
    }


def run_provider(provider, target, out, cache, args, akas):
    sys.path.insert(0, str(akas / "src"))
    device = tx.Device(provider=provider)
    report = {"device": device.info, "cases": {}}
    with device:
        for case in cases():
            if args.only and case["name"] not in args.only:
                continue
            name = case["name"]
            record = {"workload": case["kind"]}
            report["cases"][name] = record
            try:
                if case["kind"] == "matmul":
                    sources = [("kernel", matmul_source())]
                elif case["kind"] == "attention":
                    sources = [("kernel", attention_source())]
                elif case["kind"] == "mla":
                    partial_source, merge_source = mla_sources()
                    sources = [
                        ("partial", partial_source),
                        ("merge", merge_source),
                    ]
                elif case["kind"] == "gguf_prefill":
                    sources = [("kernel", gguf_source(case["encoding"], 32))]
                else:
                    sources = [("kernel", gguf_source(case["encoding"], 1))]
                built = [
                    build_case(out, cache, f"{name}-{stage}", source, provider, target)
                    for stage, source in sources
                ]
                inputs, expected, rtol, atol = input_data(
                    case, np.random.default_rng(20261217)
                )
                if case["kind"] == "mla":
                    partial_artifact, merge_artifact = built[0][0], built[1][0]
                    partial_kernel = device.load(partial_artifact)
                    merge_kernel = device.load(merge_artifact)
                    kernels = [partial_kernel, merge_kernel]
                    q_buffer = device.from_numpy(inputs["q"])
                    cache_buffer = device.from_numpy(inputs["cache"])
                    partial_ordered, partial_dims, partial_outputs = (
                        partial_kernel.prepare(q_buffer, cache_buffer)
                    )
                    parts, lse = partial_outputs["parts"], partial_outputs["lse"]
                    merge_ordered, merge_dims, merge_outputs = merge_kernel.prepare(
                        parts, lse
                    )
                    output_buffer = merge_outputs["out"]
                    generated = [q_buffer, cache_buffer, parts, lse, output_buffer]
                    record["artifact_sha256"] = [
                        sha(partial_artifact.read_bytes()),
                        sha(merge_artifact.read_bytes()),
                    ]
                    record["build"] = [
                        {
                            "cache_hit": item[3]["cache_hit"],
                            "seconds": item[3]["seconds"],
                            "wall_seconds": item[3]["wall_build_seconds"],
                        }
                        for item in built
                    ]

                    def invoke(
                        partial_kernel=partial_kernel,
                        partial_ordered=partial_ordered,
                        partial_dims=partial_dims,
                        merge_kernel=merge_kernel,
                        merge_ordered=merge_ordered,
                        merge_dims=merge_dims,
                    ):
                        partial_kernel.launch(*partial_ordered, **partial_dims)
                        merge_kernel.launch(*merge_ordered, **merge_dims)

                else:
                    artifact, manifest, _files, build = built[0]
                    kernel = device.load(artifact)
                    kernels = [kernel]
                    values = {
                        key: device.from_numpy(value) for key, value in inputs.items()
                    }
                    args_for_kernel = [
                        values[item["name"]]
                        for item in manifest["arguments"]
                        if item["name"] in values
                    ]
                    call_ordered, dimensions, outputs = kernel.prepare(*args_for_kernel)
                    output_buffer = outputs["out"]
                    generated = [output_buffer, *values.values()]
                    record["artifact_sha256"] = sha(artifact.read_bytes())
                    record["build"] = {
                        "cache_hit": build["cache_hit"],
                        "seconds": build["seconds"],
                        "wall_seconds": build["wall_build_seconds"],
                    }

                    def invoke(
                        kernel=kernel, call_ordered=call_ordered, dimensions=dimensions
                    ):
                        kernel.launch(*call_ordered, **dimensions)

                invoke()
                device.synchronize()
                actual = output_buffer.to_numpy()
                np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
                error = float(
                    np.max(
                        np.abs(actual.astype(np.float32) - expected.astype(np.float32))
                    )
                )
                timing = measure(
                    device, invoke, args.warmup, args.samples, args.repeats
                )
                record.update(
                    status="passed",
                    max_absolute_error=error,
                    rtol=rtol,
                    atol=atol,
                    **timing,
                )
                for kernel in kernels:
                    kernel.release()
                release_all(generated)
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            report["cases"][name] = record
            (out / f"{provider}-report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(
                provider,
                name,
                record["status"],
                record.get("median_seconds", record.get("error", "")),
                flush=True,
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "build" / "webgpu-hip-comparison"
    )
    parser.add_argument("--akas", type=Path, default=ROOT.parent / "akas")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    if not (args.akas / "src" / "akas").is_dir():
        parser.error(f"AKAS checkout not found at {args.akas}")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"output directory must be empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"

    reports = {}
    for provider, target in (("webgpu", None), ("hip", "gfx1031")):
        reports[provider] = run_provider(
            provider, target, args.out, cache, args, args.akas
        )

    rows = []
    for case in cases():
        name = case["name"]
        if name not in reports["webgpu"]["cases"]:
            continue
        wgpu = reports["webgpu"]["cases"][name]
        hip = reports["hip"]["cases"].get(name, {"status": "missing"})
        if wgpu["status"] == hip["status"] == "passed":
            rows.append(
                {
                    "case": name,
                    "webgpu_ms": wgpu["median_seconds"] * 1e3,
                    "hip_ms": hip["median_seconds"] * 1e3,
                    "hip_speedup": wgpu["median_seconds"] / hip["median_seconds"],
                }
            )
        else:
            rows.append(
                {
                    "case": name,
                    "webgpu": wgpu.get("status"),
                    "hip": hip.get("status"),
                }
            )
    summary = {"methodology": "preallocated completed-call latency", "results": rows}
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print("\n| Workload | WebGPU ms | HIP ms | HIP speedup |")
    print("|---|---:|---:|---:|")
    for row in rows:
        if "hip_speedup" in row:
            print(
                f"| {row['case']} | {row['webgpu_ms']:.3f} | "
                f"{row['hip_ms']:.3f} | {row['hip_speedup']:.2f}x |"
            )
        else:
            print(f"| {row['case']} | {row['webgpu']} | {row['hip']} | - |")


if __name__ == "__main__":
    main()
