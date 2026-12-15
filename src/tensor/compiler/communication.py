"""Calibrated communication planning without combinatorial GPU measurement.

Observations are collected with Tensor's timing primitives. The model fits one
latency/bandwidth curve per topology, movement signature, and algorithm
configuration; candidate enumeration then runs entirely on the host.
"""

import itertools
import math
from dataclasses import dataclass, replace

from tensor.runtime.communication import CommunicationPlan, Movement, Topology

DEFAULT_PAYLOADS = (
    1 << 10,
    4 << 10,
    16 << 10,
    64 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
    16 << 20,
    64 << 20,
    256 << 20,
)


def _movement_signature(movement):
    """Size-independent identity for calibrated communication curves."""
    return (
        movement.kind,
        movement.world_size,
        movement.group,
        movement.dtype,
        movement.graph_capture,
    )


@dataclass(frozen=True)
class Observation:
    topology: Topology
    movement: Movement
    plan: CommunicationPlan
    seconds: float

    def __post_init__(self):
        if not isinstance(self.topology, Topology):
            raise TypeError("observation topology must be a Topology")
        if not isinstance(self.movement, Movement):
            raise TypeError("observation movement must be a Movement")
        if not isinstance(self.plan, CommunicationPlan):
            raise TypeError("observation plan must be a CommunicationPlan")
        if (
            not isinstance(self.seconds, (int, float))
            or not math.isfinite(self.seconds)
            or self.seconds <= 0
        ):
            raise ValueError("observation seconds must be finite and positive")


@dataclass(frozen=True)
class Curve:
    """A measured latency/bandwidth curve for one algorithm configuration."""

    points: tuple[tuple[int, float], ...]

    def __post_init__(self):
        if len(self.points) < 2:
            raise ValueError("a communication curve needs at least two sizes")
        previous = 0
        for size, seconds in self.points:
            if type(size) is not int or size <= previous:
                raise ValueError("curve sizes must be strictly increasing")
            if not isinstance(seconds, (int, float)) or seconds <= 0:
                raise ValueError("curve seconds must be finite and positive")
            previous = size

    def predict(self, size):
        if type(size) is not int or size < 1:
            raise ValueError("prediction size must be a positive integer")
        points = self.points
        if size <= points[0][0]:
            return points[0][1]
        if size >= points[-1][0]:
            (left, a), (right, b) = points[-2:]
            slope = (b - a) / (right - left)
            return b + max(0.0, slope) * (size - right)
        for (left, a), (right, b) in itertools.pairwise(points):
            if left <= size <= right:
                fraction = (size - left) / (right - left)
                return a + fraction * (b - a)
        raise AssertionError("unreachable communication interpolation")


class CommunicationModel:
    """Host-side interpolation over measured communication configurations."""

    def __init__(self, observations=()):
        curves = {}
        for observation in observations:
            if not isinstance(observation, Observation):
                raise TypeError("communication model needs Observation records")
            key = self.signature(
                observation.topology,
                observation.movement,
                observation.plan,
            )
            curves.setdefault(key, {}).setdefault(
                observation.movement.bytes, []
            ).append(float(observation.seconds))
        self.curves = {
            key: Curve(
                tuple(
                    (size, sum(values) / len(values))
                    for size, values in sorted(points.items())
                )
            )
            for key, points in curves.items()
        }
        if not self.curves:
            raise ValueError("communication model needs observations")

    @staticmethod
    def signature(topology, movement, plan):
        # Split layouts and point-to-point peers describe one execution shape;
        # calibration curves are shared across payload sizes for the same
        # collective, dtype, rank group, and selected plan.
        movement_key = _movement_signature(movement)
        return (
            topology.identity,
            movement_key,
            plan.key,
        )

    @classmethod
    def fit(cls, observations):
        return cls(observations)

    def known_plans(self, topology, movement):
        prefix = (topology.identity, _movement_signature(movement))
        plans = {}
        for topology_id, movement_key, plan_key in self.curves:
            if (topology_id, movement_key) == prefix:
                plan = CommunicationPlan(
                    backend=plan_key[0],
                    algorithm=plan_key[1],
                    protocol=plan_key[2],
                    channels=plan_key[3],
                    chunk_bytes=plan_key[4],
                    capturable=plan_key[5],
                )
                plans[plan.key] = plan
        return tuple(plans.values())

    def predict(self, topology, movement, plan):
        key = self.signature(topology, movement, plan)
        if key not in self.curves:
            raise ValueError("no calibration for this communication configuration")
        return self.curves[key].predict(movement.bytes)

    def rank(self, topology, movement, plans):
        ranked = []
        for plan in plans:
            try:
                seconds = self.predict(topology, movement, plan)
            except ValueError:
                continue
            ranked.append((seconds, plan))
        if not ranked:
            raise ValueError("no calibrated communication candidate")
        return tuple(
            (plan, seconds)
            for seconds, plan in sorted(ranked, key=lambda row: (row[0], row[1].key))
        )


def candidate_plans(
    movement,
    *,
    backend="mscclpp",
    algorithms=("ring", "tree"),
    protocols=("default",),
    channels=(1, 2, 4, 8),
    chunk_bytes=(64 << 10, 256 << 10, 1 << 20),
    capturable=None,
):
    """Enumerate cheap host-side candidates; calibration gates their use."""
    if movement.world_size < 2:
        raise ValueError("communication candidates need at least two ranks")
    if capturable is None:
        capturable = movement.graph_capture
    if movement.kind in ("send", "recv", "send_recv"):
        algorithms = ("direct",)
        protocols = ("default",)
        channels = (1,)
        chunk_bytes = (0,)
    plans = {}
    for algorithm in algorithms:
        for protocol in protocols:
            for channel in channels:
                for chunk in chunk_bytes:
                    plan = CommunicationPlan(
                        backend=backend,
                        algorithm=algorithm,
                        protocol=protocol,
                        channels=channel,
                        chunk_bytes=chunk,
                        capturable=capturable,
                    )
                    plans[plan.key] = plan
    return tuple(plans.values())


def select_plan(model, topology, movement, candidates=None):
    """Return the fastest calibrated candidate with its predicted performance."""
    if candidates is None:
        candidates = model.known_plans(topology, movement)
        if not candidates:
            candidates = candidate_plans(movement)
    plan, seconds = model.rank(topology, movement, candidates)[0]
    return replace(
        plan,
        predicted_seconds=seconds,
        predicted_bandwidth_gbps=movement.bytes / seconds / 1e9,
    )


def select_finalists(model, topology, movement, candidates=None, *, count=3):
    if type(count) is not int or count < 1:
        raise ValueError("finalist count must be a positive integer")
    if candidates is None:
        candidates = model.known_plans(topology, movement)
        if not candidates:
            candidates = candidate_plans(movement)
    return tuple(
        replace(
            plan,
            predicted_seconds=seconds,
            predicted_bandwidth_gbps=movement.bytes / seconds / 1e9,
        )
        for plan, seconds in model.rank(topology, movement, candidates)[:count]
    )
