"""Cache identity for Tensor's custom HIP lowering and shared SIMT passes."""

import hashlib
from pathlib import Path


def lowering_hash():
    """Hash every Tensor source that can change the emitted HIP program."""
    compiler = Path(__file__).parent.parent
    digest = hashlib.sha256()
    paths = [
        *sorted((compiler / "hip").glob("*.py")),
        *sorted((compiler / "simt").glob("*.py")),
        compiler / "cuda" / "lowering.py",
        compiler / "cuda" / "tensor_map.py",
        compiler / "frontend" / "signature.py",
    ]
    for path in paths:
        digest.update(path.relative_to(compiler).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()
