"""Fast First-Improvement Critical-Batch Intensification & Cross-Stage Synchronization (v2.3).

Replaces slow exhaustive best-improvement passes that often time out mid-pass under
bounded time slices with principled, high-yield first-improvement moves grounded in
parallel-batch scheduling structure:
1. Coupled Analytical Priority Descent: tests both single-stage WSPT and
   Downstream-Coupled Multiplicity WSPT / Backward Critical-Path Stage-1 rankings.
2. Critical Straggler Extraction & Same-Family 1-1 Job Swap Descent: removes
   the single latest-ready / longest-duration straggler delaying a multi-job batch,
   and swaps out-of-order jobs between adjacent same-family batches.
3. First-Improvement Critical Window Reconstruction & Batch Elimination.
4. Enhanced Cross-Stage Synchronization Alignment: detects stage-2 batches with
   large upstream completion spread (max C_{j1} - min C_{j1}), aligning their
   upstream stage-1 priorities/partitions AND trimming late stage-1 stragglers
   from prematurely coupled stage-2 batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

from cssd_ibscabc.algorithms.common import EvaluationBudget, FoodSource
from cssd_ibscabc.algorithms.intensification import (
    _batch_elimination_candidates,
    _critical_formation_candidates,
    _critical_window_reconstruction_candidates,
    _cross_stage_alignment_candidates,
)
from cssd_ibscabc.core.entities import ProblemInstance
from cssd_ibscabc.representation.batch_structure import (
    BatchStructureSolution,
    batch_signature,
    stage_batches,
    with_stage_batches,
)

from operators_v2 import _effective_weights


@dataclass(frozen=True, slots=True)
class IntensificationV2Result:
    source: FoodSource
    evaluations: int
    accepted_moves: int
    objective_gain: int


def _size(instance: ProblemInstance, stage: int, job_id: int) -> int:
    j = instance.jobs_by_id[job_id]
    return j.size_stage1 if stage == 1 else j.size_stage2


def _duration(instance: ProblemInstance, stage: int, job_id: int) -> int:
    j = instance.jobs_by_id[job_id]
    return j.duration_stage1 if stage == 1 else j.duration_stage2


def _ready(instance: ProblemInstance, source: FoodSource, stage: int, job_id: int) -> int:
    return (
        instance.jobs_by_id[job_id].release
        if stage == 1
        else source.schedule.completion_stage1[job_id - 1]
    )


def _first_improvement_descent(
    instance: ProblemInstance,
    source: FoodSource,
    budget: EvaluationBudget,
    max_evaluations: int,
    candidate_factory: Callable[
        [ProblemInstance, FoodSource, int], Iterator[tuple[int, BatchStructureSolution]]
    ],
    label: str,
    *,
    critical_batch_count: int = 8,
    max_passes: int = 6,
) -> IntensificationV2Result:
    """First-improvement descent: accepts strictly better neighbors immediately."""
    if max_evaluations <= 0 or budget.exhausted:
        return IntensificationV2Result(source, 0, 0, 0)

    init_obj = source.objective
    current = source
    evals = 0
    accepted = 0

    for _ in range(max_passes):
        if evals >= max_evaluations or budget.exhausted:
            break
        improved = False
        seen: set[str] = {current.solution.canonical_signature}
        for stage, cand in candidate_factory(instance, current, critical_batch_count):
            if evals >= max_evaluations or budget.exhausted:
                break
            sig = cand.canonical_signature
            if sig in seen:
                continue
            seen.add(sig)
            sched = budget.evaluate(cand)
            if sched is None:
                break
            evals += 1
            if sched.objective < current.objective:
                current = FoodSource(cand, sched, 0, f"{label}_s{stage}")
                accepted += 1
                improved = True
                break  # Immediately restart from the improved incumbent!
        if not improved:
            break

    return IntensificationV2Result(
        current, evals, accepted, max(0, init_obj - current.objective)
    )


def _coupled_analytical_candidates(
    instance: ProblemInstance, source: FoodSource, critical_batch_count: int
) -> Iterator[tuple[int, BatchStructureSolution]]:
    """Full-list priority rules incorporating Downstream-Coupled Multiplicity & Backward Urgency."""
    del critical_batch_count
    # Stage 2 rules first (direct objective weights |J_b2|)
    s2_batches = source.schedule.batches_stage2
    s2_dict = stage_batches(source.solution, 2)
    s2_rules = (
        lambda b: (b.processing_time / max(1, len(b.job_ids)), b.release_time, b.signature),
        lambda b: (
            b.release_time + b.processing_time / max(1, len(b.job_ids)),
            b.processing_time / max(1, len(b.job_ids)),
            b.signature,
        ),
        lambda b: (
            b.release_time + 2.0 * b.processing_time / max(1, len(b.job_ids)),
            b.signature,
        ),
        lambda b: (-len(b.job_ids), b.processing_time, b.release_time, b.signature),
    )
    for rule in s2_rules:
        prio = tuple(b.signature for b in sorted(s2_batches, key=rule))
        yield (2, with_stage_batches(instance, source.solution, 2, s2_dict, prio))

    # Stage 1 rules using Downstream-Coupled Multiplicity w_eff(b1) and Backward Urgency
    s1_batches = source.schedule.batches_stage1
    s1_dict = stage_batches(source.solution, 1)
    w_eff1 = _effective_weights(source.schedule, 1)
    job_to_s2_start: dict[int, int] = {}
    for b2 in s2_batches:
        for jid in b2.job_ids:
            job_to_s2_start[jid] = b2.start
    s1_due = {
        b1.signature: min(job_to_s2_start[jid] for jid in b1.job_ids) - b1.processing_time
        for b1 in s1_batches
    }
    s1_rules = (
        lambda b: (b.processing_time / max(1.0, w_eff1[b.signature]), b.release_time, b.signature),
        lambda b: (
            b.release_time + b.processing_time / max(1.0, w_eff1[b.signature]),
            b.processing_time / max(1.0, w_eff1[b.signature]),
            b.signature,
        ),
        lambda b: (s1_due[b.signature], b.processing_time / max(1.0, w_eff1[b.signature]), b.signature),
        lambda b: (b.processing_time / max(1, len(b.job_ids)), b.release_time, b.signature),
    )
    for rule in s1_rules:
        prio = tuple(b.signature for b in sorted(s1_batches, key=rule))
        yield (1, with_stage_batches(instance, source.solution, 1, s1_dict, prio))


def _straggler_and_swap_candidates(
    instance: ProblemInstance, source: FoodSource, critical_batch_count: int
) -> Iterator[tuple[int, BatchStructureSolution]]:
    """Deterministic Straggler Extraction + Same-Family 1-1 Job Swap around critical batches.

    In parallel-batch scheduling (R_b = max r_j, P_b = max p_j), a single late-ready
    or long-duration straggler delays every other job in its batch. Extracting that
    straggler (or swapping an out-of-order pair between adjacent same-family batches)
    directly eliminates internal batch waiting.
    """
    for stage, decoded_batches in (
        (2, source.schedule.batches_stage2),
        (1, source.schedule.batches_stage1),
    ):
        base = stage_batches(source.solution, stage)
        capacity = instance.capacity_stage1 if stage == 1 else instance.capacity_stage2
        locations = {
            batch_signature(stage, fam, grp): (fam, idx)
            for fam, groups in base.items()
            for idx, grp in enumerate(groups)
        }
        # Rank batches by internal delay cost: |J_b| * (release_spread + duration_spread + wait)
        scored = []
        for b in decoded_batches:
            if len(b.job_ids) < 2:
                continue
            readys = [_ready(instance, source, stage, jid) for jid in b.job_ids]
            durs = [_duration(instance, stage, jid) for jid in b.job_ids]
            spread = (max(readys) - min(readys)) + (max(durs) - min(durs))
            score = len(b.job_ids) * (spread + (b.start - b.release_time))
            scored.append((score, len(b.job_ids) * b.end, b))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        for _, _, batch in scored[:critical_batch_count]:
            fam, idx = locations[batch.signature]
            groups = [list(g) for g in base[fam]]
            grp = groups[idx]
            if len(grp) < 2:
                continue

            # 1) Identify bottleneck straggler job(s): latest ready time & longest duration
            latest_job = max(grp, key=lambda jid: (_ready(instance, source, stage, jid), _duration(instance, stage, jid)))
            longest_job = max(grp, key=lambda jid: (_duration(instance, stage, jid), _ready(instance, source, stage, jid)))
            stragglers = [latest_job] if latest_job == longest_job else [latest_job, longest_job]

            for straggler in stragglers:
                ssize = _size(instance, stage, straggler)
                # (a) Move straggler into an adjacent or later compatible batch
                candidate_targets = []
                for other_idx in range(len(groups)):
                    if other_idx == idx:
                        continue
                    oload = sum(_size(instance, stage, jid) for jid in groups[other_idx])
                    if oload + ssize <= capacity:
                        dist = abs(other_idx - idx)
                        if dist <= 3:
                            candidate_targets.append((dist, other_idx))
                candidate_targets.sort()
                for _, tgt_idx in candidate_targets[:3]:
                    cand_batches = {k: [list(g) for g in v] for k, v in base.items()}
                    cand_batches[fam][idx].remove(straggler)
                    cand_batches[fam][tgt_idx].append(straggler)
                    yield (stage, with_stage_batches(instance, source.solution, stage, cand_batches))

                # (b) Split straggler out into its own singleton batch (frees all early batchmates!)
                cand_batches = {k: [list(g) for g in v] for k, v in base.items()}
                cand_batches[fam][idx].remove(straggler)
                cand_batches[fam].insert(idx + 1, [straggler])
                yield (stage, with_stage_batches(instance, source.solution, stage, cand_batches))

            # 2) Same-family 1-1 ready-time-aligned job swap with adjacent batch (idx + 1)
            if idx + 1 < len(groups):
                left_grp = groups[idx]
                right_grp = groups[idx + 1]
                load_l = sum(_size(instance, stage, jid) for jid in left_grp)
                load_r = sum(_size(instance, stage, jid) for jid in right_grp)
                # Find late job in left batch & early job in right batch
                left_late = sorted(
                    left_grp,
                    key=lambda jid: (_ready(instance, source, stage, jid), _duration(instance, stage, jid)),
                    reverse=True,
                )[:2]
                right_early = sorted(
                    right_grp,
                    key=lambda jid: (_ready(instance, source, stage, jid), _duration(instance, stage, jid)),
                )[:2]
                for jl in left_late:
                    sl = _size(instance, stage, jl)
                    rl = _ready(instance, source, stage, jl)
                    for jr in right_early:
                        sr = _size(instance, stage, jr)
                        rr = _ready(instance, source, stage, jr)
                        if rr >= rl and _duration(instance, stage, jr) >= _duration(instance, stage, jl):
                            continue
                        if load_l - sl + sr <= capacity and load_r - sr + sl <= capacity:
                            cand_batches = {k: [list(g) for g in v] for k, v in base.items()}
                            cand_batches[fam][idx].remove(jl)
                            cand_batches[fam][idx].append(jr)
                            cand_batches[fam][idx + 1].remove(jr)
                            cand_batches[fam][idx + 1].append(jl)
                            yield (stage, with_stage_batches(instance, source.solution, stage, cand_batches))


def _enhanced_cross_stage_alignment_candidates(
    instance: ProblemInstance, source: FoodSource, critical_batch_count: int
) -> Iterator[tuple[int, BatchStructureSolution]]:
    """Cross-stage synchronization targeting stage-2 batches with high upstream completion spread.

    Combines:
    (a) Stage-2 straggler decoupling: extract the latest stage-1-completing job from
        a high-spread stage-2 batch (immediately lowers R_{b2,2} for all other members!).
    (b) Upstream stage-1 limiting batch cluster acceleration & co-batching (original alignment).
    """
    stage2 = stage_batches(source.solution, 2)
    cap2 = instance.capacity_stage2
    loc2 = {
        batch_signature(2, fam, grp): (fam, idx)
        for fam, groups in stage2.items()
        for idx, grp in enumerate(groups)
    }

    # Rank stage-2 batches by upstream completion spread * batch cardinality
    spread_ranked = []
    for b2 in source.schedule.batches_stage2:
        if len(b2.job_ids) < 2:
            continue
        c1s = [source.schedule.completion_stage1[jid - 1] for jid in b2.job_ids]
        spread = max(c1s) - min(c1s)
        if spread > 0:
            spread_ranked.append((len(b2.job_ids) * spread, len(b2.job_ids) * b2.end, b2))
    spread_ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

    # (a) Stage-2 straggler decoupling driven by upstream C_{j1} mismatch
    for _, _, b2 in spread_ranked[:critical_batch_count]:
        fam, idx = loc2[b2.signature]
        groups2 = [list(g) for g in stage2[fam]]
        grp = groups2[idx]
        if len(grp) < 2:
            continue
        # Job with maximal stage-1 completion time gating the entire stage-2 batch
        gating_job = max(grp, key=lambda jid: (source.schedule.completion_stage1[jid - 1], _size(instance, 2, jid)))
        gsize = _size(instance, 2, gating_job)
        g_c1 = source.schedule.completion_stage1[gating_job - 1]

        # Try relocating gating_job into a later stage-2 batch whose release >= g_c1 (or closest)
        targets = []
        for other_idx, ogrp in enumerate(groups2):
            if other_idx == idx:
                continue
            oload = sum(_size(instance, 2, jid) for jid in ogrp)
            if oload + gsize <= cap2:
                o_rel = max(source.schedule.completion_stage1[jid - 1] for jid in ogrp)
                # Strongly prefer a batch that is already released at or after g_c1
                penalty = abs(o_rel - g_c1) + (0 if o_rel >= g_c1 else 50)
                targets.append((penalty, other_idx))
        targets.sort()
        for _, tgt in targets[:2]:
            cand2 = {k: [list(g) for g in v] for k, v in stage2.items()}
            cand2[fam][idx].remove(gating_job)
            cand2[fam][tgt].append(gating_job)
            yield (2, with_stage_batches(instance, source.solution, 2, cand2))

        # Or split gating_job out if its upstream gap is large
        cand2 = {k: [list(g) for g in v] for k, v in stage2.items()}
        cand2[fam][idx].remove(gating_job)
        cand2[fam].insert(idx + 1, [gating_job])
        yield (2, with_stage_batches(instance, source.solution, 2, cand2))

    # (b) Original upstream stage-1 priority pull & co-batching alignment
    yield from _cross_stage_alignment_candidates(instance, source, critical_batch_count)


def _dp_optimal_partition(
    order: list[int],
    readys: dict[int, int],
    durs: dict[int, int],
    sizes: dict[int, int],
    capacity: int,
    open_penalty: float,
) -> list[list[int]]:
    """Exact O(k * max_batch_len) 1D DP minimizing sum_b (|b|*(max r + max p) + lam*max p)."""
    k = len(order)
    if k <= 1:
        return [list(order)] if k == 1 else []
    inf = 1e30
    dp = [inf] * (k + 1)
    prev = [0] * (k + 1)
    dp[0] = 0.0
    for j in range(1, k + 1):
        load = 0
        max_r = 0
        max_p = 0
        best_val = inf
        best_i = j - 1
        for i in range(j - 1, -1, -1):
            jid = order[i]
            load += sizes[jid]
            if load > capacity:
                break
            r = readys[jid]
            p = durs[jid]
            if r > max_r:
                max_r = r
            if p > max_p:
                max_p = p
            cost = dp[i] + (j - i) * (max_r + max_p) + open_penalty * max_p
            if cost < best_val:
                best_val = cost
                best_i = i
        dp[j] = best_val
        prev[j] = best_i
    groups: list[list[int]] = []
    cur = k
    while cur > 0:
        p_idx = prev[cur]
        groups.append(order[p_idx:cur])
        cur = p_idx
    groups.reverse()
    return groups


def dp_repartition_v2(
    instance: ProblemInstance,
    source: FoodSource,
    budget: EvaluationBudget,
    max_evals: int,
    critical_batch_count: int = 6,
) -> IntensificationV2Result:
    """Exact 1D Dynamic-Programming family & critical-window batch repartitioning.

    Explores globally optimal cut boundaries along both the evolved incumbent family order
    and ready-time order (plus local 3-batch critical windows) under parameterized batch-opening
    penalties, capturing batch-count and boundary jumps unreachable by single-job moves or
    fixed-slot CP-SAT assignment repair.
    """
    if max_evals <= 0 or budget.exhausted:
        return IntensificationV2Result(source, 0, 0, 0)

    init_obj = source.objective
    current = source
    evals = 0
    accepted = 0

    sizes_by_stage = {
        1: {j.job_id: j.size_stage1 for j in instance.jobs},
        2: {j.job_id: j.size_stage2 for j in instance.jobs},
    }
    durs_by_stage = {
        1: {j.job_id: j.duration_stage1 for j in instance.jobs},
        2: {j.job_id: j.duration_stage2 for j in instance.jobs},
    }
    caps = {1: instance.capacity_stage1, 2: instance.capacity_stage2}
    seen_by_sf: dict[tuple[int, int], set[tuple[tuple[int, ...], ...]]] = {}

    # (a) Breadth-first full-family exact 1D DP across ALL families & BOTH stages first
    #     so tight time caps on J1000 never starve later families or Stage 1.
    lam_schedule = (0.8, 3.0, 0.0, 10.0) if instance.job_count >= 500 else (0.8, 0.0, 2.5, 5.0)
    passes: list[tuple[str, float, tuple[int, ...]]] = []
    for lam in lam_schedule:
        passes.append(("ready", lam, (2, 1)))
    for lam in lam_schedule[:3]:
        passes.append(("inc", lam, (2, 1)))
    passes.append(("ready", 0.8, (2,)))

    for order_kind, lam, stages in passes:
        if evals >= max_evals or budget.exhausted:
            break
        for stage in stages:
            if evals >= max_evals or budget.exhausted:
                break
            cap = caps[stage]
            sizes = sizes_by_stage[stage]
            durs = durs_by_stage[stage]
            for fam in instance.active_families:
                if evals >= max_evals or budget.exhausted:
                    break
                base = stage_batches(current.solution, stage)
                inc_order = [jid for grp in base[fam] for jid in grp]
                if len(inc_order) < 2:
                    continue
                sf_key = (stage, fam)
                seen_part = seen_by_sf.setdefault(sf_key, {tuple(tuple(g) for g in base[fam])})
                readys = {
                    jid: (
                        instance.jobs_by_id[jid].release
                        if stage == 1
                        else current.schedule.completion_stage1[jid - 1]
                    )
                    for jid in inc_order
                }
                avg_b = max(1.0, len(inc_order) / max(1, len(base[fam])))
                order = (
                    inc_order
                    if order_kind == "inc"
                    else sorted(inc_order, key=lambda jid: (readys[jid], durs[jid], sizes[jid], jid))
                )
                part = _dp_optimal_partition(order, readys, durs, sizes, cap, lam * avg_b)
                key = tuple(tuple(g) for g in part)
                if key in seen_part:
                    continue
                seen_part.add(key)
                cand_b = {k: [list(g) for g in v] for k, v in base.items()}
                cand_b[fam] = part
                cand_sol = with_stage_batches(instance, current.solution, stage, cand_b)
                sched = budget.evaluate(cand_sol)
                if sched is None:
                    break
                evals += 1
                if sched.objective < current.objective:
                    current = FoodSource(cand_sol, sched, 0, f"dp_fam_s{stage}")
                    accepted += 1

    # (b) Local 3-batch critical-window exact 1D DP around highest-spread batches
    for stage in (2, 1):
        if evals >= max_evals or budget.exhausted:
            break
        cap = caps[stage]
        sizes = sizes_by_stage[stage]
        durs = durs_by_stage[stage]
        decoded = current.schedule.batches_stage1 if stage == 1 else current.schedule.batches_stage2
        scored = []
        for b in decoded:
            readys_b = [
                instance.jobs_by_id[jid].release
                if stage == 1
                else current.schedule.completion_stage1[jid - 1]
                for jid in b.job_ids
            ]
            durs_b = [durs[jid] for jid in b.job_ids]
            spread = (max(readys_b) - min(readys_b)) + (max(durs_b) - min(durs_b))
            scored.append((len(b.job_ids) * (spread + b.start - b.release_time), len(b.job_ids) * b.end, b))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        tried_wins: set[tuple[int, int, int, int]] = set()
        for _, _, b in scored[:critical_batch_count]:
            if evals >= max_evals or budget.exhausted:
                break
            base = stage_batches(current.solution, stage)
            fam = b.family
            groups = base[fam]
            bset = set(b.job_ids)
            idx = next((i for i, g in enumerate(groups) if set(g) == bset), None)
            if idx is None or len(groups) < 2:
                continue
            left = max(0, idx - 1)
            right = min(len(groups), idx + 2)
            if (stage, fam, left, right) in tried_wins or right - left < 2:
                continue
            tried_wins.add((stage, fam, left, right))
            pool = [jid for g in groups[left:right] for jid in g]
            readys = {
                jid: (
                    instance.jobs_by_id[jid].release
                    if stage == 1
                    else current.schedule.completion_stage1[jid - 1]
                )
                for jid in pool
            }
            avg_b = max(1.0, len(pool) / (right - left))
            order_r = sorted(pool, key=lambda jid: (readys[jid], durs[jid], sizes[jid], jid))
            seen_w = {tuple(tuple(g) for g in groups[left:right])}
            for lam in (0.0, 0.8, 3.0):
                if evals >= max_evals or budget.exhausted:
                    break
                rebuilt = _dp_optimal_partition(order_r, readys, durs, sizes, cap, lam * avg_b)
                key = tuple(tuple(g) for g in rebuilt)
                if key in seen_w:
                    continue
                seen_w.add(key)
                cand_b = {k: [list(g) for g in v] for k, v in base.items()}
                cand_b[fam][left:right] = rebuilt
                cand_sol = with_stage_batches(instance, current.solution, stage, cand_b)
                sched = budget.evaluate(cand_sol)
                if sched is None:
                    break
                evals += 1
                if sched.objective < current.objective:
                    current = FoodSource(cand_sol, sched, 0, f"dp_win_s{stage}")
                    accepted += 1
                    break

    return IntensificationV2Result(
        current, evals, accepted, max(0, init_obj - current.objective)
    )


def coupled_analytical_descent_v2(
    instance: ProblemInstance, source: FoodSource, budget: EvaluationBudget, max_evals: int
) -> IntensificationV2Result:
    return _first_improvement_descent(
        instance, source, budget, max_evals, _coupled_analytical_candidates, "coupled_anal", critical_batch_count=1, max_passes=3
    )


def straggler_swap_descent_v2(
    instance: ProblemInstance, source: FoodSource, budget: EvaluationBudget, max_evals: int, critical_batch_count: int = 8
) -> IntensificationV2Result:
    return _first_improvement_descent(
        instance, source, budget, max_evals, _straggler_and_swap_candidates, "straggler_swap", critical_batch_count=critical_batch_count, max_passes=8
    )


def batch_elimination_v2(
    instance: ProblemInstance, source: FoodSource, budget: EvaluationBudget, max_evals: int, critical_batch_count: int = 8
) -> IntensificationV2Result:
    return _first_improvement_descent(
        instance, source, budget, max_evals, _batch_elimination_candidates, "batch_elim", critical_batch_count=critical_batch_count, max_passes=4
    )


def window_reconstruction_v2(
    instance: ProblemInstance, source: FoodSource, budget: EvaluationBudget, max_evals: int, critical_batch_count: int = 8
) -> IntensificationV2Result:
    return _first_improvement_descent(
        instance, source, budget, max_evals, _critical_window_reconstruction_candidates, "window_recon", critical_batch_count=critical_batch_count, max_passes=5
    )


def cross_stage_alignment_v2(
    instance: ProblemInstance, source: FoodSource, budget: EvaluationBudget, max_evals: int, critical_batch_count: int = 8
) -> IntensificationV2Result:
    return _first_improvement_descent(
        instance, source, budget, max_evals, _enhanced_cross_stage_alignment_candidates, "cs_align", critical_batch_count=critical_batch_count, max_passes=6
    )


def critical_formation_v2(
    instance: ProblemInstance, source: FoodSource, budget: EvaluationBudget, max_evals: int, critical_batch_count: int = 8
) -> IntensificationV2Result:
    return _first_improvement_descent(
        instance, source, budget, max_evals, _critical_formation_candidates, "crit_form", critical_batch_count=critical_batch_count, max_passes=4
    )
