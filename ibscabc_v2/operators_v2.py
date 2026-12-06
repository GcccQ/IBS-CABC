"""Problem-structured BFC, Downstream-Coupled Contention-Aware BSC, and
Archive-Guided Cross-Source Recombination operators for IBS-CABC v2.

Structural properties embedded directly into the neighborhood operators:
1. Active Contention Necessity (BSC): Only promote batches with positive dispatch
   waiting (S_bk > R_bk) directly ahead of a real competing blocker b' whose start
   lies in [R_bk, S_bk). Eliminates phenotypic no-ops of blind swaps/inserts.
2. Downstream-Coupled Multiplicity Weighting (Stage-1 BSC): For any stage-1 batch
   b1 that limits the release time R_{b2,2} = max_{j in J_b2} C_{j1} of one or more
   stage-2 batches b2, delaying b1 delays all |J_b2| downstream jobs. Its coupled
   urgency weight is w_eff(b1) = |J_b1| + sum_{b2: b1 in U(b2)} |J_b2|, giving
   Coupled-WSPT ratio theta(b1) = P_{b1,1} / w_eff(b1).
3. Limiting Upstream Cluster Pull (Cross-Stage BSC): Promotes the entire active
   delayed limiting upstream batch cluster U_del(b2) ahead of its earliest stage-1
   blocker in one move.
4. Discrete Cross-Food-Source Recombination (ABC Eq. 2-23 analog): Transfers a
   bottleneck family's batch partition (BFC) or priority projection (BSC) from a
   distinct elite partner X_k in the Diverse Elite Archive into X_i while strictly
   preserving all two-stage batch feasibility constraints by construction.
"""

from __future__ import annotations

from collections import defaultdict
from random import Random
from typing import Callable, Mapping, Sequence

from cssd_ibscabc.core.entities import Batch, ProblemInstance, Schedule
from cssd_ibscabc.representation.batch_structure import (
    BatchStructureSolution,
    batch_signature,
    make_solution,
    stage_batches,
    with_stage_batches,
)

from bottleneck_v2 import BottleneckStateV2

OperatorV2 = Callable[
    [ProblemInstance, BatchStructureSolution, Schedule, BottleneckStateV2, Random, int, bool],
    BatchStructureSolution,
]


def _copy_batches(solution: BatchStructureSolution, stage: int) -> dict[int, list[list[int]]]:
    return {
        family: [list(group) for group in groups]
        for family, groups in stage_batches(solution, stage).items()
    }


def _size(instance: ProblemInstance, stage: int, job_id: int) -> int:
    job = instance.jobs_by_id[job_id]
    return job.size_stage1 if stage == 1 else job.size_stage2


def _duration(instance: ProblemInstance, stage: int, job_id: int) -> int:
    job = instance.jobs_by_id[job_id]
    return job.duration_stage1 if stage == 1 else job.duration_stage2


def _ready(instance: ProblemInstance, schedule: Schedule, stage: int, job_id: int) -> int:
    return (
        instance.jobs_by_id[job_id].release
        if stage == 1
        else schedule.completion_stage1[job_id - 1]
    )


def _load(instance: ProblemInstance, stage: int, group: Sequence[int]) -> int:
    return sum(_size(instance, stage, job_id) for job_id in group)


def _capacity(instance: ProblemInstance, stage: int) -> int:
    return instance.capacity_stage1 if stage == 1 else instance.capacity_stage2


def _stage(state: BottleneckStateV2, rng: Random, bottleneck_aware: bool) -> int:
    if not bottleneck_aware:
        return 1 if rng.random() < 0.5 else 2
    focus_probability = 0.50 + 0.45 * state.stage_confidence
    return state.stage if rng.random() < focus_probability else 3 - state.stage


def _pick_family(
    families: list[int],
    schedule: Schedule,
    stage: int,
    state: BottleneckStateV2,
    rng: Random,
    bottleneck_aware: bool,
) -> int:
    if not bottleneck_aware or len(families) == 1:
        return rng.choice(families)
    if state.critical_family in families and rng.random() < 0.45:
        return state.critical_family
    batches = schedule.batches_stage1 if stage == 1 else schedule.batches_stage2
    fam_pressure = {f: 1.0 for f in families}
    for b in batches:
        if b.family in fam_pressure:
            fam_pressure[b.family] += len(b.job_ids) * max(1, b.end - b.release_time)
    total = sum(fam_pressure.values())
    target = rng.random() * total
    acc = 0.0
    for f in families:
        acc += fam_pressure[f]
        if acc >= target:
            return f
    return families[-1]


# ========================= BFC OPERATORS =========================


def split_batch_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    stage = _stage(state, rng, bottleneck_aware)
    batches = _copy_batches(solution, stage)
    decoded = {
        batch.signature: batch
        for batch in (schedule.batches_stage1 if stage == 1 else schedule.batches_stage2)
    }
    candidates = []
    for family, groups in batches.items():
        for index, group in enumerate(groups):
            if len(group) <= 1:
                continue
            readys = [_ready(instance, schedule, stage, jid) for jid in group]
            durations = [_duration(instance, stage, jid) for jid in group]
            batch = decoded[batch_signature(stage, family, group)]
            if bottleneck_aware:
                release_spread = max(readys) - min(readys)
                score = (
                    len(group) * (release_spread + (batch.start - batch.release_time))
                    + max(durations)
                    - min(durations)
                )
            else:
                score = rng.random()
            candidates.append((score, family, index))
    if not candidates:
        return solution
    candidates.sort(reverse=True)
    pool = candidates[: max(1, (len(candidates) + 3) // 4)] if bottleneck_aware else candidates
    _, family, index = rng.choice(pool)
    group = batches[family][index]
    if bottleneck_aware and rng.random() < 0.65:
        ordered = sorted(
            group,
            key=lambda jid: (_ready(instance, schedule, stage, jid), _duration(instance, stage, jid), jid),
        )
        gaps = [
            (
                _ready(instance, schedule, stage, ordered[cut])
                - _ready(instance, schedule, stage, ordered[cut - 1]),
                -abs(_load(instance, stage, ordered[:cut]) - _load(instance, stage, ordered[cut:])),
                cut,
            )
            for cut in range(1, len(ordered))
        ]
        _, _, best_cut = max(gaps)
        batches[family][index : index + 1] = [ordered[:best_cut], ordered[best_cut:]]
    else:
        best_cut = min(
            range(1, len(group)),
            key=lambda cut: abs(
                _load(instance, stage, group[:cut]) - _load(instance, stage, group[cut:])
            ),
        )
        batches[family][index : index + 1] = [group[:best_cut], group[best_cut:]]
    return with_stage_batches(instance, solution, stage, batches)


def merge_batch_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    stage = _stage(state, rng, bottleneck_aware)
    batches = _copy_batches(solution, stage)
    capacity = _capacity(instance, stage)
    decoded = {
        batch.signature: batch
        for batch in (schedule.batches_stage1 if stage == 1 else schedule.batches_stage2)
    }
    candidates = []
    for family, groups in batches.items():
        loads = [_load(instance, stage, group) for group in groups]
        for left in range(len(groups) - 1):
            if loads[left] + loads[left + 1] <= capacity:
                if bottleneck_aware:
                    b1 = decoded[batch_signature(stage, family, groups[left])]
                    b2 = decoded[batch_signature(stage, family, groups[left + 1])]
                    rel_gap = abs(b1.release_time - b2.release_time)
                    dur_gap = abs(b1.processing_time - b2.processing_time)
                    score = -(rel_gap + 0.5 * dur_gap)
                else:
                    score = rng.random()
                candidates.append((score, family, left, left + 1))
    if not candidates:
        return solution
    if bottleneck_aware:
        candidates.sort(reverse=True)
        pool = candidates[: max(1, (len(candidates) + 2) // 3)]
        _, family, left, right = rng.choice(pool)
    else:
        _, family, left, right = rng.choice(candidates)
    batches[family][left].extend(batches[family][right])
    batches[family].pop(right)
    return with_stage_batches(instance, solution, stage, batches)


def move_job_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    stage = _stage(state, rng, bottleneck_aware)
    batches = _copy_batches(solution, stage)
    capacity = _capacity(instance, stage)
    families = [family for family, groups in batches.items() if len(groups) >= 2]
    if not families:
        return solution
    decoded = {
        batch.signature: batch
        for batch in (schedule.batches_stage1 if stage == 1 else schedule.batches_stage2)
    }
    for _ in range(32):
        family = _pick_family(families, schedule, stage, state, rng, bottleneck_aware)
        groups = batches[family]
        if bottleneck_aware and rng.random() < 0.70:
            scored_sources = []
            for idx, grp in enumerate(groups):
                b = decoded[batch_signature(stage, family, grp)]
                scored_sources.append((len(grp) * (b.end - b.release_time), idx))
            scored_sources.sort(reverse=True)
            _, source = rng.choice(scored_sources[: max(1, len(scored_sources) // 2)])
            job_id = min(
                groups[source],
                key=lambda jid: (_ready(instance, schedule, stage, jid), _size(instance, stage, jid)),
            )
            jsize = _size(instance, stage, job_id)
            jready = _ready(instance, schedule, stage, job_id)
            targets = [
                (abs(decoded[batch_signature(stage, family, groups[idx])].release_time - jready), idx)
                for idx in range(len(groups))
                if idx != source and _load(instance, stage, groups[idx]) + jsize <= capacity
            ]
            if not targets:
                continue
            targets.sort()
            _, target = rng.choice(targets[: max(1, min(3, len(targets)))])
        else:
            target = rng.randrange(len(groups))
            slack = capacity - _load(instance, stage, groups[target])
            sources = [
                index
                for index, group in enumerate(groups)
                if index != target
                and any(_size(instance, stage, jid) <= slack for jid in group)
            ]
            if not sources:
                continue
            source = rng.choice(sources)
            movable = [jid for jid in groups[source] if _size(instance, stage, jid) <= slack]
            job_id = rng.choice(movable)
        groups[source].remove(job_id)
        groups[target].append(job_id)
        if not groups[source]:
            groups.pop(source)
        return with_stage_batches(instance, solution, stage, batches)
    return solution


def ejection_chain_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    stage = _stage(state, rng, bottleneck_aware)
    batches = _copy_batches(solution, stage)
    capacity = _capacity(instance, stage)
    families = [family for family, groups in batches.items() if len(groups) >= 2]
    if not families:
        return solution
    family = _pick_family(families, schedule, stage, state, rng, bottleneck_aware)
    groups = batches[family]
    source = rng.randrange(len(groups))
    if not groups[source]:
        return solution
    carried = rng.choice(groups[source])
    current = source
    changed = False
    for _ in range(max(2, depth)):
        targets = []
        for index, target_group in enumerate(groups):
            if index == current:
                continue
            projected = _load(instance, stage, target_group) + _size(instance, stage, carried)
            if projected <= capacity:
                targets.append(index)
                continue
            overflow = projected - capacity
            if any(
                job_id != carried and _size(instance, stage, job_id) >= overflow
                for job_id in target_group
            ):
                targets.append(index)
        if not targets:
            break
        target = rng.choice(targets)
        groups[current].remove(carried)
        groups[target].append(carried)
        changed = True
        if _load(instance, stage, groups[target]) <= capacity:
            carried = -1
            break
        overflow = _load(instance, stage, groups[target]) - capacity
        ejectable = [
            item
            for item in groups[target]
            if item != carried and _size(instance, stage, item) >= overflow
        ]
        carried = min(ejectable, key=lambda item: _size(instance, stage, item))
        current = target
    if carried != -1:
        groups[current].remove(carried)
        groups.append([carried])
    groups[:] = [group for group in groups if group]
    if not changed:
        return solution
    return with_stage_batches(instance, solution, stage, batches)


def partial_reconstruction_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    stage = _stage(state, rng, bottleneck_aware)
    batches = _copy_batches(solution, stage)
    families = list(instance.active_families)
    family = _pick_family(families, schedule, stage, state, rng, bottleneck_aware)
    jobs = [job_id for group in batches[family] for job_id in group]
    rule = rng.choice(("ERD", "SPT", "DOWNSTREAM", "SIZE_ASC", "RANDOM"))
    if rule != "RANDOM":
        def reconstruction_key(job_id: int) -> tuple[int, int, int]:
            rdy = _ready(instance, schedule, stage, job_id)
            dur = _duration(instance, stage, job_id)
            if rule == "SPT":
                return (dur, rdy, job_id)
            if rule == "DOWNSTREAM":
                return (instance.jobs_by_id[job_id].duration_stage2, rdy, job_id)
            if rule == "SIZE_ASC":
                return (_size(instance, stage, job_id), rdy, job_id)
            return (rdy, _size(instance, stage, job_id), job_id)

        jobs.sort(key=reconstruction_key)
    else:
        rng.shuffle(jobs)
    capacity = _capacity(instance, stage)
    threshold = capacity * rng.choice((0.70, 0.85, 1.00))
    rebuilt: list[list[int]] = []
    current: list[int] = []
    load = 0
    for job_id in jobs:
        size = _size(instance, stage, job_id)
        if current and (load >= threshold or load + size > capacity):
            rebuilt.append(current)
            current, load = [], 0
        current.append(job_id)
        load += size
    if current:
        rebuilt.append(current)
    batches[family] = rebuilt
    return with_stage_batches(instance, solution, stage, batches)


# ========================= DOWNSTREAM-COUPLED BSC OPERATORS =========================


def _stage_decoded_batches(schedule: Schedule, stage: int) -> tuple[Batch, ...]:
    return schedule.batches_stage1 if stage == 1 else schedule.batches_stage2


def _stage_priority(solution: BatchStructureSolution, stage: int) -> list[str]:
    return list(
        solution.stage1_batch_priority if stage == 1 else solution.stage2_batch_priority
    )


def _competing_blockers(target: Batch, all_batches: Sequence[Batch]) -> list[Batch]:
    """Batches that started while target was already ready (Active Contention Set)."""
    return [
        other
        for other in all_batches
        if other.signature != target.signature
        and target.release_time <= other.start < target.start
    ]


def _effective_weights(schedule: Schedule, stage: int) -> dict[str, float]:
    """Compute Downstream-Coupled Multiplicity Weight w_eff(b).

    Stage 2: w_eff(b2) = |J_b2|.
    Stage 1: w_eff(b1) = |J_b1| + sum_{b2: b1 limits R_{b2,2}} |J_b2|
             (plus 0.5 * |J_b2| for near-limiting upstream batches within tight slack).
    """
    if stage == 2:
        return {b.signature: float(len(b.job_ids)) for b in schedule.batches_stage2}

    weights: dict[str, float] = {b.signature: float(len(b.job_ids)) for b in schedule.batches_stage1}
    job_to_s1: dict[int, Batch] = {}
    for b1 in schedule.batches_stage1:
        for jid in b1.job_ids:
            job_to_s1[jid] = b1

    for b2 in schedule.batches_stage2:
        b2_card = float(len(b2.job_ids))
        r2 = b2.release_time
        seen_s1: set[str] = set()
        for jid in b2.job_ids:
            b1 = job_to_s1[jid]
            if b1.signature in seen_s1:
                continue
            seen_s1.add(b1.signature)
            slack = r2 - b1.end
            if slack == 0:
                weights[b1.signature] += b2_card
            elif slack <= max(10, b1.processing_time // 4):
                weights[b1.signature] += 0.5 * b2_card
    return weights


def _promote_ahead(
    instance: ProblemInstance,
    solution: BatchStructureSolution,
    stage: int,
    target_sig: str,
    blocker_sig: str,
    swap: bool = False,
) -> BatchStructureSolution:
    priority = _stage_priority(solution, stage)
    if len(priority) < 2:
        return solution
    try:
        old_pos = priority.index(target_sig)
        blk_pos = priority.index(blocker_sig)
    except ValueError:
        return solution
    if blk_pos >= old_pos:
        return solution
    if swap:
        priority[blk_pos], priority[old_pos] = priority[old_pos], priority[blk_pos]
    else:
        priority.insert(blk_pos, priority.pop(old_pos))
    return with_stage_batches(
        instance, solution, stage, stage_batches(solution, stage), priority
    )


def _promote_cluster_ahead(
    instance: ProblemInstance,
    solution: BatchStructureSolution,
    stage: int,
    cluster_sigs: Sequence[str],
    blocker_sig: str,
) -> BatchStructureSolution:
    """Promote an entire limiting batch cluster immediately ahead of a competing blocker."""
    priority = _stage_priority(solution, stage)
    if len(priority) < 2 or not cluster_sigs:
        return solution
    rank = {sig: idx for idx, sig in enumerate(priority)}
    if blocker_sig not in rank:
        return solution
    blk_pos = rank[blocker_sig]
    movable = sorted(
        (sig for sig in set(cluster_sigs) if sig in rank and rank[sig] > blk_pos),
        key=rank.__getitem__,
    )
    if not movable:
        return solution
    movable_set = set(movable)
    retained = [sig for sig in priority if sig not in movable_set]
    ins = retained.index(blocker_sig)
    new_priority = retained[:ins] + movable + retained[ins:]
    return with_stage_batches(
        instance, solution, stage, stage_batches(solution, stage), new_priority
    )


def critical_batch_insert_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    """Contention-window critical insert weighted by Downstream-Coupled Multiplicity."""
    primary_stage = state.stage if bottleneck_aware else (1 if rng.random() < 0.5 else 2)
    for stage in (primary_stage, 3 - primary_stage):
        all_batches = _stage_decoded_batches(schedule, stage)
        delayed = [b for b in all_batches if b.start > b.release_time]
        if not delayed:
            continue
        w_eff = _effective_weights(schedule, stage)
        if bottleneck_aware:
            delayed.sort(
                key=lambda b: (
                    w_eff[b.signature] * (b.start - b.release_time),
                    w_eff[b.signature] / max(1, b.processing_time),
                ),
                reverse=True,
            )
            pool = delayed[: max(1, (len(delayed) + 2) // 3)]
            target = rng.choice(pool)
        else:
            target = rng.choice(delayed)
        blockers = _competing_blockers(target, all_batches)
        if not blockers:
            continue
        if bottleneck_aware:
            blockers.sort(
                key=lambda b: (b.processing_time / max(1.0, w_eff[b.signature]), -b.start),
                reverse=True,
            )
            blocker = rng.choice(blockers[: max(1, min(3, len(blockers)))])
        else:
            blocker = rng.choice(blockers)
        candidate = _promote_ahead(
            instance, solution, stage, target.signature, blocker.signature, swap=False
        )
        if candidate.canonical_signature != solution.canonical_signature:
            return candidate
    return solution


def wspt_conflict_swap_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    """Resolve active ready-queue Coupled-WSPT inversions or polish a contention window."""
    primary_stage = _stage(state, rng, bottleneck_aware)
    for stage in (primary_stage, 3 - primary_stage):
        all_batches = _stage_decoded_batches(schedule, stage)
        delayed = [b for b in all_batches if b.start > b.release_time]
        if not delayed:
            continue
        w_eff = _effective_weights(schedule, stage)
        if bottleneck_aware:
            delayed.sort(
                key=lambda b: (w_eff[b.signature] * (b.start - b.release_time), b.end),
                reverse=True,
            )
            sample_delayed = delayed[: min(16, len(delayed))]
        else:
            sample_delayed = (
                rng.sample(delayed, min(12, len(delayed)))
                if len(delayed) > 12
                else list(delayed)
            )

        # 50% of bottleneck-aware calls: Coupled-WSPT contention-window local polish
        if bottleneck_aware and rng.random() < 0.50:
            anchor = rng.choice(sample_delayed[: max(1, min(6, len(sample_delayed)))])
            window_batches = [anchor] + _competing_blockers(anchor, all_batches)
            if len(window_batches) >= 2:
                priority = _stage_priority(solution, stage)
                sig_set = {b.signature for b in window_batches}
                positions = [i for i, sig in enumerate(priority) if sig in sig_set]
                mode = rng.choice(("coupled_wspt", "release_coupled_wspt", "coupled_mult"))
                if mode == "coupled_wspt":
                    ordered_sigs = [
                        b.signature
                        for b in sorted(
                            window_batches,
                            key=lambda b: (
                                b.processing_time / max(1.0, w_eff[b.signature]),
                                b.release_time,
                                b.signature,
                            ),
                        )
                    ]
                elif mode == "release_coupled_wspt":
                    ordered_sigs = [
                        b.signature
                        for b in sorted(
                            window_batches,
                            key=lambda b: (
                                b.release_time + b.processing_time / max(1.0, w_eff[b.signature]),
                                b.processing_time / max(1.0, w_eff[b.signature]),
                                b.signature,
                            ),
                        )
                    ]
                else:
                    ordered_sigs = [
                        b.signature
                        for b in sorted(
                            window_batches,
                            key=lambda b: (
                                -w_eff[b.signature],
                                b.processing_time,
                                b.release_time,
                                b.signature,
                            ),
                        )
                    ]
                for pos, sig in zip(positions, ordered_sigs):
                    priority[pos] = sig
                candidate = with_stage_batches(
                    instance, solution, stage, stage_batches(solution, stage), priority
                )
                if candidate.canonical_signature != solution.canonical_signature:
                    return candidate

        inversions: list[tuple[float, Batch, Batch]] = []
        general_conflicts: list[tuple[Batch, Batch]] = []
        for target in sample_delayed:
            tw = w_eff[target.signature]
            t_ratio = target.processing_time / max(1.0, tw)
            for blocker in _competing_blockers(target, all_batches):
                bw = w_eff[blocker.signature]
                b_ratio = blocker.processing_time / max(1.0, bw)
                if b_ratio > t_ratio + 1e-9:
                    score = (b_ratio - t_ratio) * tw * bw
                    inversions.append((score, target, blocker))
                else:
                    general_conflicts.append((target, blocker))
        if inversions and bottleneck_aware:
            inversions.sort(key=lambda item: item[0], reverse=True)
            _, target, blocker = rng.choice(inversions[: max(1, min(5, len(inversions)))])
            candidate = _promote_ahead(
                instance, solution, stage, target.signature, blocker.signature, swap=(rng.random() < 0.5)
            )
            if candidate.canonical_signature != solution.canonical_signature:
                return candidate
        pairs = [(t, b) for _, t, b in inversions] + general_conflicts
        if pairs:
            target, blocker = rng.choice(pairs)
            candidate = _promote_ahead(
                instance, solution, stage, target.signature, blocker.signature, swap=(rng.random() < 0.5)
            )
            if candidate.canonical_signature != solution.canonical_signature:
                return candidate
    return solution


def cross_stage_critical_pull_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    """Cross-stage BSC operator: promote the limiting stage-1 batch cluster gating a critical stage-2 batch."""
    stage1_batches = schedule.batches_stage1
    stage2_batches = schedule.batches_stage2
    w_eff1 = _effective_weights(schedule, 1)
    job_to_s1: dict[int, Batch] = {}
    for b1 in stage1_batches:
        for jid in b1.job_ids:
            job_to_s1[jid] = b1

    ranked_s2 = sorted(
        stage2_batches,
        key=lambda b2: (
            len(b2.job_ids)
            * (
                b2.end
                + max(schedule.completion_stage1[j - 1] for j in b2.job_ids)
                - min(schedule.completion_stage1[j - 1] for j in b2.job_ids)
            ),
            b2.release_time,
        ),
        reverse=True,
    )
    pool_s2 = ranked_s2[: max(1, min(14, len(ranked_s2)))] if bottleneck_aware else list(stage2_batches)
    rng.shuffle(pool_s2)

    for b2 in pool_s2:
        upstream_set = {job_to_s1[jid] for jid in b2.job_ids}
        # Collect all delayed upstream stage-1 batches near the limiting release boundary
        limiting_s1 = [
            b1
            for b1 in upstream_set
            if b1.start > b1.release_time
            and (b2.release_time - b1.end) <= max(15, b1.processing_time // 3)
        ]
        if limiting_s1:
            # Find competing blockers for the tightest limiting batch
            anchor_s1 = max(limiting_s1, key=lambda b: (b.end, w_eff1[b.signature]))
            blockers1 = _competing_blockers(anchor_s1, stage1_batches)
            if blockers1:
                if bottleneck_aware:
                    blockers1.sort(
                        key=lambda b: (b.processing_time / max(1.0, w_eff1[b.signature]), -b.start),
                        reverse=True,
                    )
                    blk = rng.choice(blockers1[: max(1, min(3, len(blockers1)))])
                else:
                    blk = rng.choice(blockers1)
                if len(limiting_s1) >= 2 and bottleneck_aware:
                    candidate = _promote_cluster_ahead(
                        instance,
                        solution,
                        1,
                        [b.signature for b in limiting_s1],
                        blk.signature,
                    )
                else:
                    candidate = _promote_ahead(
                        instance, solution, 1, anchor_s1.signature, blk.signature, swap=False
                    )
                if candidate.canonical_signature != solution.canonical_signature:
                    return candidate
        if b2.start > b2.release_time:
            blockers2 = _competing_blockers(b2, stage2_batches)
            if blockers2:
                blk2 = (
                    max(blockers2, key=lambda b: b.processing_time / max(1, len(b.job_ids)))
                    if bottleneck_aware
                    else rng.choice(blockers2)
                )
                candidate = _promote_ahead(
                    instance, solution, 2, b2.signature, blk2.signature, swap=False
                )
                if candidate.canonical_signature != solution.canonical_signature:
                    return candidate
    return solution


def coupled_global_rerank_v2(instance, solution, schedule, state, rng, depth, bottleneck_aware):
    """Global stage priority re-ranking using Downstream-Coupled Multiplicity & Backward Critical-Path."""
    primary_stage = _stage(state, rng, bottleneck_aware)
    for stage in (primary_stage, 3 - primary_stage):
        all_batches = _stage_decoded_batches(schedule, stage)
        if len(all_batches) < 2:
            continue
        batches_dict = stage_batches(solution, stage)
        w_eff = _effective_weights(schedule, stage)
        if stage == 1:
            job_to_s2_start: dict[int, int] = {}
            for b2 in schedule.batches_stage2:
                for jid in b2.job_ids:
                    job_to_s2_start[jid] = b2.start
            s1_due = {
                b1.signature: min(job_to_s2_start[jid] for jid in b1.job_ids) - b1.processing_time
                for b1 in all_batches
            }
            if bottleneck_aware:
                mode = rng.choice(("coupled_wspt", "rel_coupled_wspt", "backward_due", "noisy_coupled"))
            else:
                mode = rng.choice(("wspt_plain", "rel_plain", "card_plain"))
            if mode == "coupled_wspt":
                key_fn = lambda b: (b.processing_time / max(1.0, w_eff[b.signature]), b.release_time, b.signature)
            elif mode == "rel_coupled_wspt":
                alpha = rng.choice((0.5, 1.0, 2.0))
                key_fn = lambda b: (b.release_time + alpha * b.processing_time / max(1.0, w_eff[b.signature]), b.signature)
            elif mode == "backward_due":
                key_fn = lambda b: (s1_due[b.signature], b.processing_time / max(1.0, w_eff[b.signature]), b.signature)
            elif mode == "noisy_coupled":
                jitter = {b.signature: rng.uniform(0.85, 1.15) for b in all_batches}
                key_fn = lambda b: (jitter[b.signature] * b.processing_time / max(1.0, w_eff[b.signature]), b.release_time, b.signature)
            elif mode == "wspt_plain":
                key_fn = lambda b: (b.processing_time / max(1, len(b.job_ids)), b.release_time, b.signature)
            elif mode == "rel_plain":
                key_fn = lambda b: (b.release_time, b.processing_time, b.signature)
            else:
                key_fn = lambda b: (-len(b.job_ids), b.processing_time, b.signature)
        else:
            if bottleneck_aware:
                mode = rng.choice(("wspt", "rel_wspt", "noisy_wspt", "card_wspt"))
            else:
                mode = rng.choice(("rel_plain", "dur_plain", "card_plain"))
            if mode == "wspt":
                key_fn = lambda b: (b.processing_time / max(1, len(b.job_ids)), b.release_time, b.signature)
            elif mode == "rel_wspt":
                alpha = rng.choice((0.5, 1.0, 1.5, 2.5))
                key_fn = lambda b: (b.release_time + alpha * b.processing_time / max(1, len(b.job_ids)), b.signature)
            elif mode == "noisy_wspt":
                jitter = {b.signature: rng.uniform(0.85, 1.15) for b in all_batches}
                key_fn = lambda b: (jitter[b.signature] * b.processing_time / max(1, len(b.job_ids)), b.release_time, b.signature)
            elif mode == "card_wspt":
                key_fn = lambda b: (-len(b.job_ids), b.processing_time, b.release_time, b.signature)
            elif mode == "rel_plain":
                key_fn = lambda b: (b.release_time, b.processing_time, b.signature)
            elif mode == "dur_plain":
                key_fn = lambda b: (b.processing_time, b.release_time, b.signature)
            else:
                key_fn = lambda b: (-len(b.job_ids), b.release_time, b.signature)

        new_prio = [b.signature for b in sorted(all_batches, key=key_fn)]
        candidate = with_stage_batches(instance, solution, stage, batches_dict, new_prio)
        if candidate.canonical_signature != solution.canonical_signature:
            return candidate
    return solution


# ========================= ARCHIVE CROSS-SOURCE RECOMBINATION (ABC EQ. 2-23) =========================


def archive_structural_recombine(
    instance: ProblemInstance,
    current: BatchStructureSolution,
    partner: BatchStructureSolution,
    schedule: Schedule,
    state: BottleneckStateV2,
    rng: Random,
    role: str,
    bottleneck_aware: bool,
) -> BatchStructureSolution:
    """Discrete cross-food-source recombination X_i (+) X_k from the Diverse Elite Archive.

    Preserves 100% two-stage partition and priority feasibility by construction:
    - Under BFC: imports 1-2 families' batch partitions (or an entire stage partition)
      from elite partner X_k into X_i.
    - Under BSC: projects elite partner X_k's batch priority ranks onto X_i's current
      batches via shared job membership (partial rank inheritance on the routed stage).
    """
    stage = _stage(state, rng, bottleneck_aware)

    if role == "formation":
        cur_s1 = _copy_batches(current, 1)
        cur_s2 = _copy_batches(current, 2)
        par_s1 = _copy_batches(partner, 1)
        par_s2 = _copy_batches(partner, 2)
        if rng.random() < 0.30:
            # Whole-stage cross-pollination (Stage 1 from one elite, Stage 2 from the other)
            if stage == 1:
                return make_solution(
                    instance,
                    par_s1,
                    cur_s2,
                    partner.stage1_batch_priority,
                    current.stage2_batch_priority,
                )
            return make_solution(
                instance,
                cur_s1,
                par_s2,
                current.stage1_batch_priority,
                partner.stage2_batch_priority,
            )
        # Family-level batch partition transfer on the routed stage
        cur_stage = cur_s1 if stage == 1 else cur_s2
        par_stage = par_s1 if stage == 1 else par_s2
        diff_fams = [f for f in instance.active_families if cur_stage[f] != par_stage[f]]
        if not diff_fams:
            # Try the other stage
            stage = 3 - stage
            cur_stage = cur_s1 if stage == 1 else cur_s2
            par_stage = par_s1 if stage == 1 else par_s2
            diff_fams = [f for f in instance.active_families if cur_stage[f] != par_stage[f]]
        if not diff_fams:
            return current
        f_pick = _pick_family(diff_fams, schedule, stage, state, rng, bottleneck_aware)
        cur_stage[f_pick] = [list(g) for g in par_stage[f_pick]]
        if len(diff_fams) >= 2 and rng.random() < 0.35:
            f2 = rng.choice([f for f in diff_fams if f != f_pick])
            cur_stage[f2] = [list(g) for g in par_stage[f2]]
        return with_stage_batches(instance, current, stage, cur_stage)

    # role == "sequencing": project partner's priority ordering onto current's batches via job membership
    par_batches = stage_batches(partner, stage)
    par_prio = partner.stage1_batch_priority if stage == 1 else partner.stage2_batch_priority
    par_rank = {sig: idx / max(1, len(par_prio) - 1) for idx, sig in enumerate(par_prio)}
    job_par_rank: dict[int, float] = {}
    for fam, groups in par_batches.items():
        for grp in groups:
            rk = par_rank[batch_signature(stage, fam, grp)]
            for jid in grp:
                job_par_rank[jid] = rk

    cur_batches = stage_batches(current, stage)
    cur_prio = current.stage1_batch_priority if stage == 1 else current.stage2_batch_priority
    cur_rank = {sig: idx / max(1, len(cur_prio) - 1) for idx, sig in enumerate(cur_prio)}
    alpha = rng.choice((0.35, 0.50, 0.70, 1.00))
    scored: list[tuple[float, str]] = []
    for fam, groups in cur_batches.items():
        for grp in groups:
            sig = batch_signature(stage, fam, grp)
            proj = min(job_par_rank[jid] for jid in grp)
            blended = (1.0 - alpha) * cur_rank[sig] + alpha * proj
            scored.append((blended, sig))
    scored.sort()
    new_prio = [sig for _, sig in scored]
    return with_stage_batches(instance, current, stage, cur_batches, new_prio)


OPERATORS_V2: Mapping[str, OperatorV2] = {
    "split": split_batch_v2,
    "merge": merge_batch_v2,
    "move": move_job_v2,
    "ejection_chain": ejection_chain_v2,
    "partial_reconstruction": partial_reconstruction_v2,
    "critical_batch_insert": critical_batch_insert_v2,
    "wspt_conflict_swap": wspt_conflict_swap_v2,
    "cross_stage_critical_pull": cross_stage_critical_pull_v2,
    "coupled_global_rerank": coupled_global_rerank_v2,
}


def apply_operator_v2(
    name: str,
    instance: ProblemInstance,
    solution: BatchStructureSolution,
    schedule: Schedule,
    state: BottleneckStateV2,
    rng: Random,
    depth: int,
    bottleneck_aware: bool,
) -> BatchStructureSolution:
    return OPERATORS_V2[name](
        instance, solution, schedule, state, rng, depth, bottleneck_aware
    )
