"""HIP code-object compiler for the custom Tensor HIP lowering."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tensor.compiler.errors import BuildError


def _find_unbundler(hipcc):
    names = ("clang-offload-bundler.exe", "clang-offload-bundler")
    candidates = []
    for directory in (
        Path(hipcc).parent,
        Path(hipcc).parent.parent / "lib" / "llvm" / "bin",
        Path(hipcc).parent.parent / "_rocm_sdk_core" / "lib" / "llvm" / "bin",
        Path(hipcc).parent.parent
        / "Lib"
        / "site-packages"
        / "_rocm_sdk_core"
        / "lib"
        / "llvm"
        / "bin",
    ):
        candidates.extend(directory / name for name in names)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    raise BuildError(
        "clang-offload-bundler not found next to hipcc; set "
        "TENSOR_HIP_UNBUNDLER to the ROCm LLVM tool"
    )


class HipCompiler:
    name = "hipcc"

    def __init__(self, path=None):
        candidate = path or os.environ.get("TENSOR_HIPCC") or shutil.which("hipcc")
        if candidate is None:
            raise BuildError(
                "HIP compiler not found; install TheRock HIP tools and set "
                "TENSOR_HIPCC or put hipcc on PATH"
            )
        self.path = str(Path(candidate).resolve())
        configured = os.environ.get("TENSOR_HIP_UNBUNDLER")
        if configured:
            unbundler = Path(configured)
            if not unbundler.is_file():
                raise BuildError(f"TENSOR_HIP_UNBUNDLER is not a file: {unbundler}")
            self.unbundler = str(unbundler.resolve())
        else:
            try:
                self.unbundler = _find_unbundler(self.path)
            except BuildError:
                # Raw ELF --genco output does not need unbundling.
                self.unbundler = None
        try:
            version = subprocess.run(
                [self.path, "--version"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise BuildError(f"HIP compiler version check failed: {exc}") from exc
        self.version = version.stdout.strip()

    def identity(self, target):
        identity = {
            "name": self.name,
            "path": self.path,
            "version": self.version,
            "sha256": hashlib.sha256(Path(self.path).read_bytes()).hexdigest(),
            "options": ["--genco", f"--offload-arch={target}"],
        }
        if self.unbundler is not None:
            identity["unbundler_sha256"] = hashlib.sha256(
                Path(self.unbundler).read_bytes()
            ).hexdigest()
        return identity

    def compile(self, source, target):
        with tempfile.TemporaryDirectory(prefix="tensor-hip-") as directory:
            root = Path(directory)
            source_path = root / "kernel.hip"
            bundle, image = root / "kernel.bundle", root / "kernel.hsaco"
            source_path.write_text(source, encoding="utf-8")
            try:
                result = subprocess.run(
                    [
                        self.path,
                        "--genco",
                        f"--offload-arch={target}",
                        str(source_path),
                        "-o",
                        str(bundle),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=300,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise BuildError(f"HIP compiler failed to start: {exc}") from exc
            if result.returncode:
                raise BuildError(
                    f"HIP compilation failed ({result.returncode}):\n"
                    f"{result.stderr or result.stdout}"
                )
            bundled = bundle.read_bytes() if bundle.is_file() else b""
            if bundled.startswith(b"\x7fELF"):
                return bundled
            if self.unbundler is None:
                raise BuildError(
                    "HIP compiler emitted a clang offload bundle but "
                    "clang-offload-bundler is unavailable"
                )
            try:
                listed = subprocess.run(
                    [
                        self.unbundler,
                        "--list",
                        f"--input={bundle}",
                        "--type=o",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=120,
                )
                targets = [
                    line.strip()
                    for line in listed.stdout.splitlines()
                    if line.strip().startswith("hipv4-")
                ]
                if len(targets) != 1:
                    raise BuildError(
                        f"HIP bundle has unexpected targets: {listed.stdout!r}"
                    )
                subprocess.run(
                    [
                        self.unbundler,
                        "--unbundle",
                        f"--input={bundle}",
                        f"--output={image}",
                        f"--targets={targets[0]}",
                        "--type=o",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=120,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise BuildError(f"HIP code-object unbundling failed: {exc}") from exc
            binary = image.read_bytes() if image.is_file() else b""
            if not binary.startswith(b"\x7fELF"):
                raise BuildError(
                    "HIP compiler did not produce an AMDGPU ELF code object"
                )
            return binary
