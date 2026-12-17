# DSPARK-EXPERIMENTAL: unqualified DSpark/speculative work.
# See DSPARK_EXPERIMENTAL.md. Do not promote without qualification.
"""Diagnose serial loops that write loop-indexed outputs.

The pass inspects TileLang source rather than a lowered TVM graph. It is
intentionally conservative: a serial ``range``/``T.serial`` loop inside a
``T.Kernel`` is reported when its body writes a buffer through a subscript that
contains the loop variable. Those iterations own distinct output slices and
should normally be mapped to a thread/block axis. ``T.unroll`` and
``T.Parallel`` loops are already explicit compiler choices and are ignored.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path


# DSPARK-EXPERIMENTAL
@dataclass(frozen=True)
class SerializationFinding:
    """One serial loop whose iterations write distinct output slices."""

    function: str
    loop_variable: str
    extent: int | str | None
    buffers: tuple[str, ...]
    reason: str
    line: int | None = None

    # DSPARK-EXPERIMENTAL
    def as_dict(self):
        return asdict(self)


# DSPARK-EXPERIMENTAL
def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


# DSPARK-EXPERIMENTAL
def _contains_name(node, name):
    return any(isinstance(child, ast.Name) and child.id == name for child in ast.walk(node))


# DSPARK-EXPERIMENTAL
def _buffer_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


# DSPARK-EXPERIMENTAL
def _written_buffers(body, variable):
    buffers = set()
    for node in ast.walk(ast.Module(body=list(body), type_ignores=[])):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript) and _contains_name(
                    target.slice, variable
                ):
                    name = _buffer_name(target.value)
                    if name:
                        buffers.add(name)
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name not in ("buffer_store", "assign_slice") or len(node.args) < 3:
                continue
            if _contains_name(node.args[2], variable):
                buffer = _buffer_name(node.args[0])
                if buffer:
                    buffers.add(buffer)
    return tuple(sorted(buffers))


# DSPARK-EXPERIMENTAL
def inspect_source(path):
    """Return serialization findings for a TileLang Python source file."""
    path = Path(path)
    if not path.is_file() or path.suffix != ".py":
        raise ValueError("serialization inspection requires a Python source")
    return inspect_text(path.read_text(), filename=str(path))


# DSPARK-EXPERIMENTAL
def inspect_text(source, *, filename="<kernel>"):
    """Return serialization findings from TileLang source text."""
    tree = ast.parse(source, filename=filename)
    findings = []

    # DSPARK-EXPERIMENTAL
    class Visitor(ast.NodeVisitor):
        # DSPARK-EXPERIMENTAL
        def __init__(self):
            self.functions = []
            self.kernel_depth = 0

        # DSPARK-EXPERIMENTAL
        def visit_FunctionDef(self, node):
            self.functions.append(node.name)
            self.generic_visit(node)
            self.functions.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        # DSPARK-EXPERIMENTAL
        def visit_With(self, node):
            kernel = any(
                isinstance(item.context_expr, ast.Call)
                and _call_name(item.context_expr.func) == "Kernel"
                for item in node.items
            )
            if kernel:
                self.kernel_depth += 1
            self.generic_visit(node)
            if kernel:
                self.kernel_depth -= 1

        # DSPARK-EXPERIMENTAL
        def visit_For(self, node):
            if self.kernel_depth:
                call = node.iter if isinstance(node.iter, ast.Call) else None
                name = _call_name(call.func) if call is not None else None
                serial = name == "range" or name == "serial"
                if serial and isinstance(node.target, ast.Name):
                    extent = None
                    if call.args:
                        argument = call.args[0]
                        if isinstance(argument, ast.Constant) and isinstance(
                            argument.value, int
                        ):
                            extent = argument.value
                        elif isinstance(argument, ast.Name):
                            extent = argument.id
                    if extent != 1:
                        buffers = _written_buffers(node.body, node.target.id)
                        if buffers:
                            findings.append(
                                SerializationFinding(
                                    function=".".join(self.functions) or "<module>",
                                    loop_variable=node.target.id,
                                    extent=extent,
                                    buffers=buffers,
                                    reason=(
                                        "serial loop writes loop-indexed output; "
                                        "iterations may be parallel"
                                    ),
                                    line=node.lineno,
                                )
                            )
            self.generic_visit(node)

    Visitor().visit(tree)
    return findings


# DSPARK-EXPERIMENTAL
def format_findings(findings):
    """Render findings for a CLI or log message."""
    import json

    return json.dumps([finding.as_dict() for finding in findings], indent=2)


# DSPARK-EXPERIMENTAL
def warn_serialized_loops(path):
    """Emit compiler warnings for serialization findings in a source file."""
    import logging
    import os

    if not os.environ.get("TENSOR_SERIALIZATION_WARNINGS"):
        return ()
    findings = inspect_source(path)
    logger = logging.getLogger(__name__)
    for finding in findings:
        logger.warning(
            "%s:%s: serial loop '%s' over %s writes %s; %s",
            path,
            finding.line,
            finding.loop_variable,
            finding.extent,
            ", ".join(finding.buffers),
            finding.reason,
        )
    return findings
