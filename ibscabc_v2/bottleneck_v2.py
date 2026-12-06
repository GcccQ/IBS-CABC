"""Bottleneck diagnosis and soft contextual routing for IBS-CABC v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from cssd_ibscabc.core.entities import ProblemInstance, Schedule

FORMATION_OPERATORS = (
    "split",
    "merge",
    "move",
    "ejection_chain",
    "partial_reconstruction",
)
SEQUENCING_OPERATORS = (
    "critical_batch_insert",
    "wspt_conflict_swap",
    "cross_stage_critical_pull",
    "coupled_global_rerank",
)


@dataclass(frozen=True, slots=True)
class BottleneckStateV2:
    stage: int
    stage_confidence: float
    utilization: float
    waiting: float
    waiting_ratio: float
    mean_fill: float
    avoidable_idle: float
    critical_signature: str
    critical_family: int
    critical_contribution: float
    critical_job_count: int
    critical_fill: float
    stagnation: int
    pressure: float
    waiting_stage1: float
    waiting_stage2: float
    delayed_count_stage1: int
    delayed_count_stage2: int


def diagnose_v2(
    instance: ProblemInstance, schedule: Schedule, stagnation: int = 0
) -> BottleneckStateV2:
    stage_records = []
    delayed_counts = {
        1: sum(1 for b in schedule.batches_stage1 if b.start > b.release_time),
        2: sum(1 for b in schedule.batches_stage2 if b.start > b.release_time),
    }
    for stage, batches, utilization, waiting, fill, machines, capacity in (
        (
            1,
            schedule.batches_stage1,
            schedule.metrics.utilization_stage1,
            schedule.metrics.waiting_stage1,
            schedule.metrics.mean_fill_stage1,
            instance.machines_stage1,
            instance.capacity_stage1,
        ),
        (
            2,
            schedule.batches_stage2,
            schedule.metrics.utilization_stage2,
            schedule.metrics.waiting_stage2,
            schedule.metrics.mean_fill_stage2,
            instance.machines_stage2,
            instance.capacity_stage2,
        ),
    ):
        busy = sum(batch.processing_time for batch in batches)
        first_release = min((batch.release_time for batch in batches), default=0)
        horizon = max((batch.end for batch in batches), default=0) - first_release
        avoidable_idle = max(
            0.0,
            (machines * horizon - busy) / max(1, machines * horizon),
        )
        waiting_ratio = waiting / max(1, horizon)
        critical = max(
            batches,
            key=lambda batch: (
                len(batch.job_ids) * max(1, batch.end - batch.release_time),
                batch.processing_time,
            ),
        )
        contributions = [
            len(batch.job_ids) * max(1, batch.end - batch.release_time)
            for batch in batches
        ]
        critical_contribution = max(contributions) / max(1, sum(contributions))
        wait_signal = min(1.0, 4.0 * waiting_ratio)
        # Preserve exact Eq. (3-8) stage-pressure definition
        pressure = 0.50 * utilization + 0.30 * wait_signal + 0.20 * critical_contribution
        stage_records.append(
            (
                pressure,
                stage,
                utilization,
                waiting,
                fill,
                avoidable_idle,
                critical,
                critical_contribution,
                waiting_ratio,
                len(critical.job_ids),
                critical.load / max(1, capacity),
            )
        )
    stage_records.sort(reverse=True)
    (
        pressure,
        stage,
        utilization,
        waiting,
        fill,
        idle,
        critical,
        contribution,
        waiting_ratio,
        critical_job_count,
        critical_fill,
    ) = stage_records[0]
    runner_up = stage_records[1][0] if len(stage_records) > 1 else 0.0
    confidence = max(0.0, min(1.0, (pressure - runner_up) / max(pressure, 1e-12)))
    return BottleneckStateV2(
        stage=stage,
        stage_confidence=confidence,
        utilization=utilization,
        waiting=waiting,
        waiting_ratio=waiting_ratio,
        mean_fill=fill,
        avoidable_idle=idle,
        critical_signature=critical.signature,
        critical_family=critical.family,
        critical_contribution=contribution,
        critical_job_count=critical_job_count,
        critical_fill=critical_fill,
        stagnation=stagnation,
        pressure=pressure,
        waiting_stage1=schedule.metrics.waiting_stage1,
        waiting_stage2=schedule.metrics.waiting_stage2,
        delayed_count_stage1=delayed_counts[1],
        delayed_count_stage2=delayed_counts[2],
    )


def operator_weights_v2(
    state: BottleneckStateV2, role: str
) -> Mapping[str, float]:
    """Soft contextual routing distribution over legal role operators."""
    wait = min(1.0, 4.0 * state.waiting_ratio)
    idle = max(0.0, min(1.0, state.avoidable_idle))
    critical = min(1.0, 4.0 * state.critical_contribution)
    fill_deficit = max(0.0, min(1.0, 1.0 - state.mean_fill))
    stagnation = min(1.0, state.stagnation / 10.0)

    if role == "formation":
        weights = {name: 1.0 for name in FORMATION_OPERATORS}
        if state.critical_job_count > 1:
            weights["split"] += 0.90 * critical + 0.60 * wait + 0.25 * state.critical_fill
        weights["merge"] += 0.40 * fill_deficit * idle
        weights["move"] += 0.55 * wait + 0.35 * idle
        weights["ejection_chain"] += 0.45 * wait + 0.35 * idle
        weights["partial_reconstruction"] += 0.50 * idle + 2.50 * stagnation
        return weights

    if role == "sequencing":
        cross_pressure = (
            1.0
            if state.waiting_stage2 > state.waiting_stage1
            and state.delayed_count_stage1 > 0
            else 0.35
        )
        return {
            "critical_batch_insert": 1.0 + 0.95 * critical + 0.75 * wait,
            "wspt_conflict_swap": 1.0 + 0.85 * wait + 0.65 * idle + 0.45 * stagnation,
            "cross_stage_critical_pull": 0.75 + 1.10 * cross_pressure + 0.40 * critical,
            "coupled_global_rerank": 1.10 + 0.90 * wait + 0.60 * cross_pressure + 0.50 * stagnation,
        }
    raise ValueError("role must be 'formation' or 'sequencing'")
