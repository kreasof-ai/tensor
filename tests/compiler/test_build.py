"""Reject ambiguous explicit launch overrides before lowering."""

import hashlib
import os
from pathlib import Path

import pytest

from tensor.compiler.errors import BuildError
from tensor.compiler.frontend.signature import _launch


def test_launch_rejects_noninteger_and_oversized_blocks():
    with pytest.raises(BuildError, match="positive integers"):
        _launch({"grid": [2, True, 1], "block": [128, 1, 1], "shared_memory_bytes": 0})
    with pytest.raises(BuildError, match="1024 threads"):
        _launch({"grid": [1, 1, 1], "block": [1024, 2, 1], "shared_memory_bytes": 0})


@pytest.mark.skipif(os.getenv("TENSOR_NVRTC") != "1", reason="requires pinned NVRTC")
def test_cuda_lowering_cache_reuses_ir_and_checks_launch(tmp_path, monkeypatch):
    from tensor.artifacts.format import read_artifact
    from tensor.compiler.build import build_artifact
    from tensor.compiler.cuda import lowering

    original = (Path(__file__).parents[2] / "examples/elementwise.py").read_text()
    source = tmp_path / "entry.py"
    cache = tmp_path / "cache"

    def build(name, text):
        source.write_text(text)
        return build_artifact(source, tmp_path / name, target="sm_89", cache_dir=cache)

    first = build("first.tbin", original)
    assert not first["cache_hit"]
    with monkeypatch.context() as m:
        m.setattr(lowering, "emit_cuda", lambda *a: pytest.fail("repeated lowering"))
        hit = build("hit.tbin", original + "\n# different dependency fingerprint\n")
        assert hit["cache_hit"] and hit["cache_key"] == first["cache_key"]
        manifest, files = read_artifact(tmp_path / "hit.tbin")
        assert manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert files["kernel.cubin"] == read_artifact(tmp_path / "first.tbin")[1]["kernel.cubin"]
        with pytest.raises(BuildError, match="disagrees"):
            build("bad.tbin", original.replace('"outputs":', '''"launch": {
                "grid":[1,1,1], "block":[1,1,1], "shared_memory_bytes":0}, "outputs":'''))
    next(cache.glob("*.lowering.json")).write_text("{}")
    assert not build("repair.tbin", original)["cache_hit"]
    assert not build("changed.tbin", original.replace("* 2.0", "* 3.0"))["cache_hit"]
