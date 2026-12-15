"""Calibrated communication selection without compiling every candidate."""

import pytest

from tensor.compiler.communication import (
    CommunicationModel,
    Observation,
    candidate_plans,
    select_finalists,
    select_plan,
)
from tensor.runtime.communication import CommunicationPlan, Movement, Topology


def test_model_selects_small_message_latency_and_large_message_bandwidth():
    topology = Topology.full(2, bandwidth_gbps=900, latency_us=1.0)
    low_latency = CommunicationPlan("mscclpp", "memory", channels=2)
    high_bandwidth = CommunicationPlan("mscclpp", "switch", channels=8)
    observations = []
    for size in (1 << 10, 64 << 10, 1 << 20, 16 << 20):
        movement = Movement("all_reduce", size, "float32", 2)
        observations.extend(
            [
                Observation(
                    topology,
                    movement,
                    low_latency,
                    20e-6 + size / 100e9,
                ),
                Observation(
                    topology,
                    movement,
                    high_bandwidth,
                    60e-6 + size / 400e9,
                ),
            ]
        )
    model = CommunicationModel.fit(observations)
    small = Movement("all_reduce", 4 << 10, "float32", 2)
    large = Movement("all_reduce", 64 << 20, "float32", 2)
    assert select_plan(model, topology, small).algorithm == "memory"
    assert select_plan(model, topology, large).algorithm == "switch"
    assert select_plan(model, topology, small).predicted_seconds == pytest.approx(
        20e-6 + 4096 / 100e9
    )
    finalists = select_finalists(
        model,
        topology,
        large,
        (low_latency, high_bandwidth),
        count=2,
    )
    assert [plan.algorithm for plan in finalists] == ["switch", "memory"]


def test_candidate_enumeration_is_host_side_and_deduplicated():
    movement = Movement("all_gather", 1 << 20, "float32", 4)
    plans = candidate_plans(
        movement,
        algorithms=("ring", "tree"),
        protocols=("default",),
        channels=(1, 2),
        chunk_bytes=(64 << 10, 256 << 10),
        capturable=True,
    )
    assert len(plans) == 8
    assert len({plan.key for plan in plans}) == 8
    assert all(plan.capturable for plan in plans)


def test_model_interpolates_across_alltoall_split_shapes():
    topology = Topology.full(2, bandwidth_gbps=900, latency_us=1.0)
    plan = CommunicationPlan("mscclpp", "native")
    observations = []
    for size in (1 << 10, 1 << 20):
        movement = Movement(
            "all_to_all",
            size,
            "bfloat16",
            2,
            split_bytes=(size // 2, size // 2),
        )
        observations.append(Observation(topology, movement, plan, 20e-6 + size / 100e9))
    model = CommunicationModel.fit(observations)
    target = Movement(
        "all_to_all",
        4 << 10,
        "bfloat16",
        2,
        split_bytes=(2 << 10, 2 << 10),
    )
    assert model.predict(topology, target, plan) == pytest.approx(
        20e-6 + (4 << 10) / 100e9
    )
    topology = Topology.full(2, bandwidth_gbps=900)
    calibrated = CommunicationPlan("mscclpp", "memory")
    missing = CommunicationPlan("mscclpp", "unknown")
    observations = []
    for size in (1 << 10, 1 << 20):
        observations.append(
            Observation(
                topology,
                Movement("all_reduce", size, "float32", 2),
                calibrated,
                10e-6 + size / 100e9,
            )
        )
    model = CommunicationModel(observations)
    with pytest.raises(ValueError, match="no calibrated"):
        model.rank(
            topology,
            Movement("all_reduce", 4 << 10, "float32", 2),
            (missing,),
        )
    with pytest.raises(ValueError, match="at least two sizes"):
        CommunicationModel(
            [
                Observation(
                    topology,
                    Movement("all_reduce", 1 << 10, "float32", 2),
                    calibrated,
                    10e-6,
                )
            ]
        )
