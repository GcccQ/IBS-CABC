"""IBS-CABC v2 (Revision Edition) with clean ablation switches, contention-aware BSC,
archive-guided diverse scout recovery, early adaptive-seed integration, and
time-balanced intensification with unstarved cross-stage alignment."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from random import Random
from typing import Literal

import numpy as np

from cssd_ibscabc.algorithms.assignment_repair import family_decomposed_assignment_repair
from cssd_ibscabc.algorithms.common import (
    DiverseArchive,
    EvaluationBudget,
    FoodSource,
    SearchConfig,
    weighted_choice,
)
from cssd_ibscabc.algorithms.seeding import adaptive_stage2_seeds, random_seed, seed_portfolio
from cssd_ibscabc.core.entities import ProblemInstance, RunResult
from cssd_ibscabc.core.feasibility import validate_schedule
from cssd_ibscabc.core.signatures import batch_signature
from cssd_ibscabc.decoder.integrated import decode_structure
from cssd_ibscabc.representation.batch_structure import (
    BatchStructureSolution,
    stage_batches,
)

from bottleneck_v2 import (
    FORMATION_OPERATORS,
    SEQUENCING_OPERATORS,
    BottleneckStateV2,
    diagnose_v2,
    operator_weights_v2,
)
from intensification_v2 import (
    batch_elimination_v2,
    coupled_analytical_descent_v2,
    critical_formation_v2,
    cross_stage_alignment_v2,
    dp_repartition_v2,
    straggler_swap_descent_v2,
    window_reconstruction_v2,
)
from operators_v2 import apply_operator_v2, archive_structural_recombine


class FastDiverseArchive(DiverseArchive):
    """Exact Eq. (3-16) DiverseArchive with NumPy-vectorized distance & bounded LRU cache."""

    def __init__(self, instance: ProblemInstance, capacity: int):
        super().__init__(instance, capacity)
        self._sig_to_int: dict[str, int] = {}
        self._vec_desc: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._vec_dist: dict[tuple[str, str], float] = {}
        self._n4 = max(1, 4 * instance.job_count)

    def _encode_sig(self, s: str) -> int:
        val = self._sig_to_int.get(s)
        if val is None:
            val = len(self._sig_to_int)
            self._sig_to_int[s] = val
        return val

    def _get_vec(
        self, solution: BatchStructureSolution
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sig = solution.canonical_signature
        v = self._vec_desc.get(sig)
        if v is not None:
            return v
        if len(self._vec_desc) > self.capacity * 6:
            active = {e.solution.canonical_signature for e in self.entries}
            self._vec_desc = {k: val for k, val in self._vec_desc.items() if k in active}
            self._vec_dist = {
                k: val for k, val in self._vec_dist.items() if k[0] in active and k[1] in active
            }
        n = self.instance.job_count
        out = []
        for stage in (1, 2):
            batches = stage_batches(solution, stage)
            prio = (
                solution.stage1_batch_priority
                if stage == 1
                else solution.stage2_batch_priority
            )
            denom = max(1, len(prio) - 1)
            rank = {s: pos / denom for pos, s in enumerate(prio)}
            g = np.empty(n, dtype=np.int64)
            z = np.empty(n, dtype=np.float64)
            for fam, groups in batches.items():
                for grp in groups:
                    bsig = batch_signature(stage, fam, grp)
                    bid = self._encode_sig(bsig)
                    rk = rank[bsig]
                    for jid in grp:
                        idx = jid - 1
                        g[idx] = bid
                        z[idx] = rk
            out.append(g)
            out.append(z)
        vec = (out[0], out[1], out[2], out[3])
        self._vec_desc[sig] = vec
        return vec

    def _pair_dist(self, left: BatchStructureSolution, right: BatchStructureSolution) -> float:
        ls = left.canonical_signature
        rs = right.canonical_signature
        if ls == rs:
            return 0.0
        key = (ls, rs) if ls < rs else (rs, ls)
        d = self._vec_dist.get(key)
        if d is not None:
            return d
        g1a, z1a, g2a, z2a = self._get_vec(left)
        g1b, z1b, g2b, z2b = self._get_vec(right)
        diff = (
            float(np.count_nonzero(g1a != g1b))
            + float(np.abs(z1a - z1b).sum())
            + float(np.count_nonzero(g2a != g2b))
            + float(np.abs(z2a - z2b).sum())
        )
        d = diff / self._n4
        self._vec_dist[key] = d
        return d

    def offer(self, source: FoodSource) -> bool:
        sig = source.solution.canonical_signature
        for idx, present in enumerate(self.entries):
            if present.solution.canonical_signature == sig:
                if source.objective < present.objective:
                    self.entries[idx] = FoodSource(source.solution, source.schedule)
                    self.entries.sort(key=lambda item: item.objective)
                    return True
                return False
        # Fast reject if archive is full and candidate is worse than worst elite
        if len(self.entries) >= self.capacity and source.objective > self.entries[-1].objective:
            return False
        self.entries.append(FoodSource(source.solution, source.schedule))
        self.entries.sort(key=lambda item: item.objective)
        if len(self.entries) > self.capacity:
            count = len(self.entries)
            nearest = [1.0] * count
            for left in range(count):
                for right in range(left + 1, count):
                    dist = self._pair_dist(
                        self.entries[left].solution, self.entries[right].solution
                    )
                    if dist < nearest[left]:
                        nearest[left] = dist
                    if dist < nearest[right]:
                        nearest[right] = dist
            remove = max(
                range(1, count),
                key=lambda index: index / max(1, count - 1) - 0.25 * nearest[index],
            )
            self.entries.pop(remove)
        return any(e.solution.canonical_signature == sig for e in self.entries)

    def diversity(self, solution: BatchStructureSolution) -> float:
        if not self.entries:
            return 1.0
        sig = solution.canonical_signature
        others = [e for e in self.entries if e.solution.canonical_signature != sig]
        if not others:
            return 1.0
        return min(self._pair_dist(solution, e.solution) for e in others)


class SingleIncumbentArchive(DiverseArchive):
    """Archive ablated to single best-so-far incumbent (no diverse elite pool)."""

    def __init__(self, instance: ProblemInstance):
        super().__init__(instance, capacity=1)

    def offer(self, source: FoodSource) -> bool:
        if not self.entries or source.objective < self.entries[0].objective:
            self.entries = [FoodSource(source.solution, source.schedule)]
            return True
        return False

    def diversity(self, solution: BatchStructureSolution) -> float:
        return 0.0


@dataclass(frozen=True)
class AblationFlags:
    label: str = "Full"
    bottleneck_aware: bool = True
    neighborhood_mode: Literal["dual", "bfc_only", "bsc_only", "random_role"] = "dual"
    archive_enabled: bool = True
    intensification_enabled: bool = True
    cross_stage_alignment_enabled: bool = True
    adaptive_seed_enabled: bool = True
    strategic_idle_enabled: bool = True
    assignment_repair_enabled: bool = True


def _changed_stage(old: BatchStructureSolution, new: BatchStructureSolution) -> int:
    s1 = (
        old.stage1_family_orders != new.stage1_family_orders
        or old.stage1_cuts != new.stage1_cuts
        or old.stage1_batch_priority != new.stage1_batch_priority
    )
    s2 = (
        old.stage2_family_orders != new.stage2_family_orders
        or old.stage2_cuts != new.stage2_cuts
        or old.stage2_batch_priority != new.stage2_batch_priority
    )
    if s1 and not s2:
        return 1
    if s2 and not s1:
        return 2
    return 0


class IBSCABCV2:
    """Upgraded IBS-CABC with principled dual-neighborhood synergy and native ablation flags."""

    def __init__(
        self,
        instance: ProblemInstance,
        config: SearchConfig | None = None,
        flags: AblationFlags | None = None,
    ):
        self.instance = instance
        self.flags = flags or AblationFlags()
        base_cfg = config or SearchConfig()
        self.config = replace(
            base_cfg,
            assignment_repair_enabled=self.flags.assignment_repair_enabled,
        )
        self.schedule_algorithm = f"IBS-CABC-v2[{self.flags.label}]"
        self.rng = Random(self.config.seed)
        self.effective_colony_size = self.config.colony_size
        self.effective_archive_size = self.config.archive_size
        self.assignment_repair_applicable = (
            self.flags.assignment_repair_enabled
            and self.instance.job_count <= self.config.assignment_repair_max_jobs
        )

        # Reserve time for repair cleanly
        search_time_limit = self.config.time_limit_seconds
        if search_time_limit is not None and self.assignment_repair_applicable:
            search_time_limit *= 1.0 - self.config.assignment_repair_time_fraction

        cache_cap = max(64, 4 * self.effective_colony_size + 2 * self.effective_archive_size)
        self.budget = EvaluationBudget(
            instance,
            self.config.max_evaluations,
            search_time_limit,
            self.schedule_algorithm,
            cache_capacity=cache_cap,
        )
        self.archive: DiverseArchive = (
            FastDiverseArchive(instance, self.effective_archive_size)
            if self.flags.archive_enabled
            else SingleIncumbentArchive(instance)
        )

        # Diagnostics
        self.initial_best_objective = 0
        self.operator_calls: dict[str, int] = {}
        self.operator_improvements: dict[str, int] = {}
        self.operator_selections: dict[str, int] = {}
        self.operator_noops: dict[str, int] = {}
        self.role_calls = {"formation": 0, "sequencing": 0}
        self.role_improvements = {"formation": 0, "sequencing": 0}
        self.role_gains = {"formation": 0, "sequencing": 0}
        self.routing_stage_counts = {"stage1": 0, "stage2": 0}
        self.move_diag_match_calls = 0
        self.move_diag_match_imps = 0
        self.move_diag_match_gain = 0
        self.move_diag_other_calls = 0
        self.move_diag_other_imps = 0
        self.move_diag_other_gain = 0
        self.scout_attempts = 0
        self.scout_archive_restarts = 0
        self.scout_random_restarts = 0
        self.archive_recomb_calls = 0
        self.archive_recomb_imps = 0
        self.anytime_curve: list[tuple[float, int]] = []
        self.intensification_evaluations = 0
        self.intensification_objective_gain = 0
        self.intensification_recon_gain = 0
        self.intensification_cs_triggered = False
        self.intensification_cs_evals = 0
        self.intensification_cs_gain = 0
        self.intensification_form_gain = 0
        self.assignment_repair_model_calls = 0
        self.assignment_repair_objective_gain = 0
        self.assignment_repair_runtime_seconds = 0.0
        self.assignment_repair_solver_runtime_seconds = 0.0
        self.adaptive_seed_best_gain = 0
        self.adaptive_seed_injected = False

    def _initial_colony(self) -> list[FoodSource]:
        base_sources: list[FoodSource] = []
        seen: set[str] = set()
        for solution in seed_portfolio(
            self.instance,
            self.effective_colony_size,
            self.config.delta_seed_pairs,
            self.rng,
        ):
            schedule = self.budget.evaluate(solution)
            if schedule is None:
                break
            src = FoodSource(solution, schedule)
            base_sources.append(src)
            seen.add(solution.canonical_signature)
        if not base_sources:
            raise RuntimeError("budget ended before one initial solution was evaluated")
        base_best = min(s.objective for s in base_sources)
        self.initial_best_objective = base_best

        for src in base_sources:
            self.archive.offer(src)

        population = [
            FoodSource(s.solution, s.schedule, s.trials, s.last_operator)
            for s in base_sources
        ]

        # Early adaptive stage-2 seed integration: let all downstream phases build on top of it!
        if self.flags.adaptive_seed_enabled:
            adaptive_sources: list[FoodSource] = []
            adaptive_limit = 3 * 16
            if (
                self.config.max_evaluations is not None
                and self.config.max_evaluations < max(100, 10 * self.effective_colony_size)
            ):
                adaptive_limit = 0
            evaluated = 0
            for parent in sorted(base_sources, key=lambda s: s.objective)[:3]:
                for sol in adaptive_stage2_seeds(self.instance, parent.solution):
                    if self.budget.exhausted or evaluated >= adaptive_limit:
                        break
                    sig = sol.canonical_signature
                    if sig in seen:
                        continue
                    seen.add(sig)
                    sched = self.budget.evaluate(sol)
                    if sched is None:
                        break
                    evaluated += 1
                    adaptive_sources.append(FoodSource(sol, sched, 0, "adaptive_stage2_seed"))
            if adaptive_sources:
                adaptive_sources.sort(key=lambda s: s.objective)
                best_ad = adaptive_sources[0]
                self.adaptive_seed_best_gain = max(0, base_best - best_ad.objective)
                # Inject up to 3 best distinct adaptive seeds into archive and replace worst colony slots
                for ad in adaptive_sources[:3]:
                    if ad.objective < base_best:
                        self.archive.offer(ad)
                        worst_idx = max(
                            range(len(population)), key=lambda idx: population[idx].objective
                        )
                        if ad.objective < population[worst_idx].objective:
                            population[worst_idx] = FoodSource(
                                ad.solution, ad.schedule, 0, "adaptive_stage2_seed"
                            )
                            self.adaptive_seed_injected = True
        return population

    def _neutral_state(self, source: FoodSource) -> BottleneckStateV2:
        stage = 1 if self.rng.random() < 0.5 else 2
        batches = source.schedule.batches_stage1 if stage == 1 else source.schedule.batches_stage2
        picked = self.rng.choice(batches)
        return BottleneckStateV2(
            stage=stage,
            stage_confidence=0.0,
            utilization=0.5,
            waiting=0.0,
            waiting_ratio=0.0,
            mean_fill=0.5,
            avoidable_idle=0.5,
            critical_signature=picked.signature,
            critical_family=picked.family,
            critical_contribution=0.0,
            critical_job_count=len(picked.job_ids),
            critical_fill=0.5,
            stagnation=source.trials,
            pressure=0.5,
            waiting_stage1=0.0,
            waiting_stage2=0.0,
            delayed_count_stage1=1,
            delayed_count_stage2=1,
        )

    def _neighbor(
        self, source: FoodSource, role: Literal["formation", "sequencing"]
    ) -> tuple[str, BatchStructureSolution, int]:
        if self.flags.bottleneck_aware:
            state = diagnose_v2(self.instance, source.schedule, source.trials)
            diag_stage = state.stage
            self.routing_stage_counts[f"stage{state.stage}"] += 1
            contextual = dict(operator_weights_v2(state, role))
            names = tuple(contextual)
            success = {
                name: (self.operator_improvements.get(name, 0) + 1.0)
                / (self.operator_selections.get(name, 0) + 10.0)
                for name in names
            }
            strongest = max(success.values(), default=1.0)
            weights = [
                contextual[name] * (0.80 + 0.40 * success[name] / max(strongest, 1e-12))
                for name in names
            ]
        else:
            state = self._neutral_state(source)
            diag_stage = 0
            self.routing_stage_counts[f"stage{state.stage}"] += 1
            names = FORMATION_OPERATORS if role == "formation" else SEQUENCING_OPERATORS
            weights = [1.0] * len(names)

        # Discrete ABC cross-food-source interaction X_i (+) X_k from Diverse Elite Archive
        if (
            self.flags.archive_enabled
            and len(self.archive.entries) >= 2
            and self.rng.random() < 0.20
        ):
            partner = self.archive.sample(self.rng)
            if partner.solution.canonical_signature != source.solution.canonical_signature:
                recomb = archive_structural_recombine(
                    self.instance,
                    source.solution,
                    partner.solution,
                    source.schedule,
                    state,
                    self.rng,
                    role,
                    self.flags.bottleneck_aware,
                )
                if recomb.canonical_signature != source.solution.canonical_signature:
                    return f"archive_recombine_{role}", recomb, diag_stage

        available_names = list(names)
        available_weights = list(weights)
        last_name = names[0]
        for _ in range(min(self.config.operator_attempts, len(available_names))):
            selected = weighted_choice(self.rng, available_weights)
            name = available_names.pop(selected)
            available_weights.pop(selected)
            last_name = name
            self.operator_selections[name] = self.operator_selections.get(name, 0) + 1
            candidate = apply_operator_v2(
                name,
                self.instance,
                source.solution,
                source.schedule,
                state,
                self.rng,
                self.config.ejection_depth,
                self.flags.bottleneck_aware,
            )
            if candidate.canonical_signature != source.solution.canonical_signature:
                return name, candidate, diag_stage
            self.operator_noops[name] = self.operator_noops.get(name, 0) + 1
        return last_name, source.solution, diag_stage

    def _try_update(
        self,
        population: list[FoodSource],
        index: int,
        role: Literal["formation", "sequencing"],
    ) -> None:
        source = population[index]
        name, candidate, diag_stage = self._neighbor(source, role)
        if candidate.canonical_signature == source.solution.canonical_signature:
            source.trials += 1
            return
        self.operator_calls[name] = self.operator_calls.get(name, 0) + 1
        self.role_calls[role] += 1
        schedule = self.budget.evaluate(candidate)
        if schedule is None:
            return
        mod_stage = _changed_stage(source.solution, candidate) if diag_stage else 0
        if diag_stage and mod_stage:
            if mod_stage == diag_stage:
                self.move_diag_match_calls += 1
            else:
                self.move_diag_other_calls += 1
        if name.startswith("archive_recombine_"):
            self.archive_recomb_calls += 1
        if schedule.objective < source.objective:
            if name.startswith("archive_recombine_"):
                self.archive_recomb_imps += 1
            gain = source.objective - schedule.objective
            if diag_stage and mod_stage:
                if mod_stage == diag_stage:
                    self.move_diag_match_imps += 1
                    self.move_diag_match_gain += gain
                else:
                    self.move_diag_other_imps += 1
                    self.move_diag_other_gain += gain
            prev_best = self.archive.best.objective
            population[index] = FoodSource(candidate, schedule, 0, name)
            self.operator_improvements[name] = self.operator_improvements.get(name, 0) + 1
            self.role_improvements[role] += 1
            self.role_gains[role] += gain
            self.archive.offer(population[index])
            # True Dual-Neighborhood Cooperation (R6-1): whenever BFC discovers a new
            # global elite batch partition, immediately invoke a budget-charged BSC
            # micro-polish to repair priority inversions induced by the new batch boundaries.
            if (
                self.flags.neighborhood_mode == "dual"
                and role == "formation"
                and schedule.objective < prev_best
                and not self.budget.exhausted
            ):
                self._cooperative_bsc_polish(population, index)
        else:
            source.trials += 1

    def _active_congestion(self) -> tuple[int, float]:
        """Count and fraction of scheduled batches across both stages with positive queue waiting."""
        sched = self.archive.best.schedule
        total = len(sched.batches_stage1) + len(sched.batches_stage2)
        if total == 0:
            return 0, 0.0
        delayed = sum(1 for b in sched.batches_stage1 if b.start > b.release_time) + sum(
            1 for b in sched.batches_stage2 if b.start > b.release_time
        )
        return delayed, delayed / total

    def _cooperative_bsc_polish(self, population: list[FoodSource], index: int) -> None:
        """Congestion-aware Coupled-WSPT & Cross-Stage BSC micro-polish after a BFC breakthrough."""
        cur = population[index]
        d1 = sum(1 for b in cur.schedule.batches_stage1 if b.start > b.release_time)
        d2 = sum(1 for b in cur.schedule.batches_stage2 if b.start > b.release_time)
        if d1 + d2 == 0:
            return  # Provable zero sequencing headroom when no batch waits!
        ops = (
            ("wspt_conflict_swap", "cross_stage_critical_pull", "coupled_global_rerank")
            if (d1 + d2) >= 6
            else ("wspt_conflict_swap", "cross_stage_critical_pull")
        )
        for op_name in ops:
            if self.budget.exhausted:
                return
            state = (
                diagnose_v2(self.instance, cur.schedule, 0)
                if self.flags.bottleneck_aware
                else self._neutral_state(cur)
            )
            cand = apply_operator_v2(
                op_name,
                self.instance,
                cur.solution,
                cur.schedule,
                state,
                self.rng,
                self.config.ejection_depth,
                self.flags.bottleneck_aware,
            )
            if cand.canonical_signature == cur.solution.canonical_signature:
                continue
            self.operator_selections[op_name] = self.operator_selections.get(op_name, 0) + 1
            self.operator_calls[op_name] = self.operator_calls.get(op_name, 0) + 1
            self.role_calls["sequencing"] += 1
            sched = self.budget.evaluate(cand)
            if sched is None:
                return
            if sched.objective < cur.objective:
                gain = cur.objective - sched.objective
                cur = FoodSource(cand, sched, 0, f"coop_{op_name}")
                population[index] = cur
                self.operator_improvements[op_name] = self.operator_improvements.get(op_name, 0) + 1
                self.role_improvements["sequencing"] += 1
                self.role_gains["sequencing"] += gain
                self.archive.offer(cur)

    def _onlooker_scores(self, population: list[FoodSource]) -> list[float]:
        objectives = [source.objective for source in population]
        low, high = min(objectives), max(objectives)
        wq = self.config.onlooker_quality_weight
        wd = self.config.onlooker_diversity_weight if self.flags.archive_enabled else 0.0
        wb = self.config.onlooker_bottleneck_weight if self.flags.bottleneck_aware else 0.0
        wsum = max(1e-12, wq + wd + wb)
        wq, wd, wb = wq / wsum, wd / wsum, wb / wsum

        # Sharp rank-augmented quality so onlookers truly focus on competitive basins
        ranks = sorted(range(len(population)), key=lambda i: population[i].objective)
        rank_pos = {idx: pos for pos, idx in enumerate(ranks)}
        n = max(1, len(population) - 1)
        scores = []
        for i, source in enumerate(population):
            norm_q = 1.0 if high == low else (high - source.objective) / (high - low)
            rank_q = (1.0 - rank_pos[i] / n) ** 2
            quality = 0.5 * norm_q + 0.5 * rank_q
            raw_div = self.archive.diversity(source.solution) if wd > 0 else 0.0
            # Quality-gated diversity rewards competitive distinct basins without
            # diverting onlooker effort to poor random outliers.
            diversity = (0.20 + 0.80 * quality) * raw_div
            pressure = (
                diagnose_v2(self.instance, source.schedule, source.trials).pressure
                if wb > 0
                else 0.0
            )
            scores.append(wq * quality + wd * diversity + wb * pressure + 1e-12)
        return scores

    def _scout_candidate(
        self, source: FoodSource, role: Literal["formation", "sequencing"]
    ) -> tuple[BatchStructureSolution, str]:
        """Archive-guided diverse basin restart when archive is enabled; pure random when ablated."""
        if self.flags.archive_enabled and len(self.archive.entries) >= 2 and self.rng.random() < 0.70:
            elite = self.archive.sample(self.rng)
            cur_sol = elite.solution
            cur_sched = elite.schedule
            state = (
                diagnose_v2(self.instance, cur_sched, 0)
                if self.flags.bottleneck_aware
                else self._neutral_state(elite)
            )
            # Combine two distinct archive elites when available, else perturb sampled elite
            if len(self.archive.entries) >= 3 and self.rng.random() < 0.50:
                partner = self.archive.sample(self.rng)
                if partner.solution.canonical_signature != cur_sol.canonical_signature:
                    nxt = archive_structural_recombine(
                        self.instance,
                        cur_sol,
                        partner.solution,
                        cur_sched,
                        state,
                        self.rng,
                        "sequencing" if self.flags.neighborhood_mode == "bsc_only" else "formation",
                        self.flags.bottleneck_aware,
                    )
                    if nxt.canonical_signature != source.solution.canonical_signature:
                        self.scout_archive_restarts += 1
                        return nxt, "scout_archive_recombine"
            op_pool = (
                ("partial_reconstruction", "ejection_chain", "split", "move")
                if self.flags.neighborhood_mode != "bsc_only"
                else SEQUENCING_OPERATORS
            )
            op = self.rng.choice(op_pool)
            nxt = apply_operator_v2(
                op,
                self.instance,
                cur_sol,
                cur_sched,
                state,
                self.rng,
                self.config.ejection_depth,
                self.flags.bottleneck_aware,
            )
            if nxt.canonical_signature != source.solution.canonical_signature:
                self.scout_archive_restarts += 1
                return nxt, "scout_archive_perturb"

        self.scout_random_restarts += 1
        for _ in range(self.config.operator_attempts + 2):
            candidate = random_seed(self.instance, self.config.delta_seed_pairs, self.rng)
            if candidate.canonical_signature != source.solution.canonical_signature:
                return candidate, "scout_random"
        return source.solution, "scout_noop"

    def _phase(self, population: list[FoodSource], role: Literal["formation", "sequencing"]) -> None:
        for index in range(len(population)):
            if self.budget.exhausted:
                return
            self._try_update(population, index, role)

        scores = self._onlooker_scores(population)
        for _ in range(len(population)):
            if self.budget.exhausted:
                return
            self._try_update(population, weighted_choice(self.rng, scores), role)

        for index, source in enumerate(list(population)):
            if self.budget.exhausted:
                return
            if source.trials < self.config.abandonment_limit:
                continue
            self.scout_attempts += 1
            candidate, tag = self._scout_candidate(source, role)
            if candidate.canonical_signature == source.solution.canonical_signature:
                source.trials = 0
                continue
            schedule = self.budget.evaluate(candidate)
            if schedule is not None:
                population[index] = FoodSource(candidate, schedule, 0, tag)
                self.archive.offer(population[index])

    def _run_timed_subphase(self, sub_budget_seconds: float, fn):
        """Temporarily bound self.budget.time_limit_seconds for one intensification sub-phase."""
        orig_limit = self.budget.time_limit_seconds
        if orig_limit is not None:
            sub_deadline = min(orig_limit, self.budget.elapsed + max(0.05, sub_budget_seconds))
            self.budget.time_limit_seconds = sub_deadline
        try:
            return fn()
        finally:
            self.budget.time_limit_seconds = orig_limit

    def _intensify(self, population: list[FoodSource], time_cap_seconds: float) -> None:
        if not self.flags.intensification_enabled or self.budget.exhausted:
            return
        incumbent = self.archive.best
        crit_k = self.config.intensification_critical_batches
        allowance = self.config.intensification_max_evaluations

        # Regime-aware intensification:
        # - On light-load small instances (n < 250), focus tightly on Exact 1D DP Family
        #   Repartitioning + Coupled Analytical Priority (preserving global ABC budget,
        #   with post-CP-SAT DP/Straggler micro-polish after mathematical repair).
        # - On medium/large instances (n >= 250), run the full time-sliced suite including
        #   Exact 1D DP Repartitioning, Straggler/Swap, Window Recon, and Cross-Stage Alignment.
        if self.instance.job_count < 250:
            t_anal1 = 0.10 * time_cap_seconds
            t_dp = 0.65 * time_cap_seconds
            t_strag = 0.20 * time_cap_seconds
            t_anal2 = 0.05 * time_cap_seconds
            analytical = self._run_timed_subphase(
                t_anal1,
                lambda: coupled_analytical_descent_v2(self.instance, incumbent, self.budget, min(32, allowance)),
            )
            cur = analytical.source
            dp_res = self._run_timed_subphase(
                t_dp,
                lambda: dp_repartition_v2(
                    self.instance, cur, self.budget, min(140, allowance), critical_batch_count=min(6, crit_k)
                ),
            )
            cur = dp_res.source
            strag = self._run_timed_subphase(
                t_strag,
                lambda: straggler_swap_descent_v2(
                    self.instance, cur, self.budget, min(120, allowance // 3), critical_batch_count=min(6, crit_k)
                ),
            )
            cur = strag.source
            anal2 = self._run_timed_subphase(
                t_anal2,
                lambda: coupled_analytical_descent_v2(self.instance, cur, self.budget, 32),
            )
            cur = anal2.source
            self.intensification_evaluations += (
                analytical.evaluations + dp_res.evaluations + strag.evaluations + anal2.evaluations
            )
            self.intensification_objective_gain += max(0, incumbent.objective - cur.objective)
            if cur.objective < incumbent.objective:
                self.archive.offer(cur)
                worst_idx = max(range(len(population)), key=lambda idx: population[idx].objective)
                population[worst_idx] = cur
            return

        t_anal1 = 0.05 * time_cap_seconds
        t_dp = 0.22 * time_cap_seconds
        t_strag = 0.16 * time_cap_seconds if self.instance.job_count >= 800 else 0.22 * time_cap_seconds
        t_elim = 0.12 * time_cap_seconds if self.instance.job_count >= 800 else 0.0
        t_recon = 0.15 * time_cap_seconds
        t_cs = 0.22 * time_cap_seconds
        t_form = 0.05 * time_cap_seconds
        t_anal2 = 0.03 * time_cap_seconds

        analytical = self._run_timed_subphase(
            t_anal1,
            lambda: coupled_analytical_descent_v2(self.instance, incumbent, self.budget, min(32, allowance)),
        )
        cur = analytical.source

        dp_res = self._run_timed_subphase(
            t_dp,
            lambda: dp_repartition_v2(
                self.instance, cur, self.budget, min(180, allowance // 4), critical_batch_count=min(6, crit_k)
            ),
        )
        cur = dp_res.source

        strag = self._run_timed_subphase(
            t_strag,
            lambda: straggler_swap_descent_v2(
                self.instance, cur, self.budget, max(200, allowance // 3), critical_batch_count=crit_k
            ),
        )
        cur = strag.source

        elim_evals = 0
        if t_elim > 0 and not self.budget.exhausted:
            elimination = self._run_timed_subphase(
                t_elim,
                lambda: batch_elimination_v2(
                    self.instance, cur, self.budget, 300, critical_batch_count=crit_k
                ),
            )
            cur = elimination.source
            elim_evals = elimination.evaluations

        recon = self._run_timed_subphase(
            t_recon,
            lambda: window_reconstruction_v2(
                self.instance, cur, self.budget, max(200, allowance // 3), critical_batch_count=crit_k
            ),
        )
        cur = recon.source
        self.intensification_recon_gain += recon.objective_gain

        # Cross-stage synchronization: active whenever downstream waiting or upstream spread exists
        cs_evals = 0
        if self.flags.cross_stage_alignment_enabled and not self.budget.exhausted:
            self.intensification_cs_triggered = True
            cs_res = self._run_timed_subphase(
                t_cs,
                lambda: cross_stage_alignment_v2(
                    self.instance, cur, self.budget, 900, critical_batch_count=crit_k
                ),
            )
            cur = cs_res.source
            cs_evals = cs_res.evaluations
            self.intensification_cs_evals += cs_res.evaluations
            self.intensification_cs_gain += cs_res.objective_gain

        form_evals = 0
        if not self.budget.exhausted:
            form_res = self._run_timed_subphase(
                t_form,
                lambda: critical_formation_v2(
                    self.instance, cur, self.budget, 600, critical_batch_count=crit_k
                ),
            )
            cur = form_res.source
            form_evals = form_res.evaluations
            self.intensification_form_gain += form_res.objective_gain

        anal2_evals = 0
        if not self.budget.exhausted:
            anal2 = self._run_timed_subphase(
                t_anal2,
                lambda: coupled_analytical_descent_v2(self.instance, cur, self.budget, 32),
            )
            cur = anal2.source
            anal2_evals = anal2.evaluations

        self.intensification_evaluations += (
            analytical.evaluations
            + dp_res.evaluations
            + strag.evaluations
            + elim_evals
            + recon.evaluations
            + cs_evals
            + form_evals
            + anal2_evals
        )
        self.intensification_objective_gain += max(0, incumbent.objective - cur.objective)
        if cur.objective < incumbent.objective:
            self.archive.offer(cur)
            worst_idx = max(range(len(population)), key=lambda idx: population[idx].objective)
            population[worst_idx] = cur

    def _post_repair_polish(self, population: list[FoodSource], time_cap_seconds: float) -> bool:
        """Compact post-CP-SAT intensification micro-polish on the repaired incumbent.

        CP-SAT reassigns jobs strictly within fixed batch time windows; this final polish
        re-optimizes batch boundaries (Exact 1D DP), extracts newly created stragglers,
        re-aligns cross-stage spreads (n >= 250), and repairs analytical priorities.
        """
        if not self.flags.intensification_enabled or self.budget.exhausted or time_cap_seconds < 0.03:
            return False
        incumbent = self.archive.best
        crit_k = min(6, self.config.intensification_critical_batches)
        cur = incumbent
        evals = 0

        dp_res = self._run_timed_subphase(
            0.50 * time_cap_seconds,
            lambda: dp_repartition_v2(self.instance, cur, self.budget, 120, critical_batch_count=crit_k),
        )
        cur = dp_res.source
        evals += dp_res.evaluations

        if not self.budget.exhausted:
            strag = self._run_timed_subphase(
                0.22 * time_cap_seconds,
                lambda: straggler_swap_descent_v2(
                    self.instance, cur, self.budget, 120, critical_batch_count=crit_k
                ),
            )
            cur = strag.source
            evals += strag.evaluations

        if (
            self.instance.job_count >= 250
            and self.flags.cross_stage_alignment_enabled
            and not self.budget.exhausted
        ):
            self.intensification_cs_triggered = True
            cs_res = self._run_timed_subphase(
                0.20 * time_cap_seconds,
                lambda: cross_stage_alignment_v2(
                    self.instance, cur, self.budget, 200, critical_batch_count=crit_k
                ),
            )
            cur = cs_res.source
            evals += cs_res.evaluations
            self.intensification_cs_evals += cs_res.evaluations
            self.intensification_cs_gain += cs_res.objective_gain

        if not self.budget.exhausted:
            anal = self._run_timed_subphase(
                0.08 * time_cap_seconds,
                lambda: coupled_analytical_descent_v2(self.instance, cur, self.budget, 24),
            )
            cur = anal.source
            evals += anal.evaluations

        self.intensification_evaluations += evals
        gain = max(0, incumbent.objective - cur.objective)
        self.intensification_objective_gain += gain
        if cur.objective < incumbent.objective:
            self.archive.offer(cur)
            worst_idx = max(range(len(population)), key=lambda idx: population[idx].objective)
            population[worst_idx] = cur
            return True
        return False

    def _mathematical_repair(
        self, population: list[FoodSource], max_seconds_override: float | None = None
    ) -> bool:
        if not self.assignment_repair_applicable:
            return False
        objective_before = self.archive.best.objective
        repair_time_limit = self.config.mathematical_repair_seconds
        if self.config.time_limit_seconds is not None:
            repair_time_limit = min(
                repair_time_limit,
                max(0.0, self.config.time_limit_seconds - self.budget.elapsed),
            )
        if max_seconds_override is not None:
            repair_time_limit = min(repair_time_limit, max(0.0, max_seconds_override))
        if repair_time_limit < 0.01:
            return False
        repair = family_decomposed_assignment_repair(
            self.instance,
            self.archive.best,
            seconds_per_family=self.config.assignment_repair_seconds_per_family,
            workers=self.config.assignment_repair_workers,
            iterations=self.config.assignment_repair_iterations,
            joint_max_jobs=self.config.assignment_repair_joint_max_jobs,
            seed=self.config.seed,
            allow_empty_batches=self.config.assignment_repair_allow_empty_batches,
            max_total_seconds=repair_time_limit,
        )
        self.assignment_repair_model_calls += repair.model_calls
        self.assignment_repair_objective_gain += repair.objective_gain
        self.assignment_repair_runtime_seconds += repair.runtime_seconds
        self.assignment_repair_solver_runtime_seconds += repair.solver_runtime_seconds
        if repair.source.objective < self.archive.best.objective:
            self.archive.offer(repair.source)
            worst_idx = max(range(len(population)), key=lambda idx: population[idx].objective)
            population[worst_idx] = repair.source
        return self.archive.best.objective < objective_before

    def _select_role(self, iterations: int) -> Literal["formation", "sequencing"]:
        mode = self.flags.neighborhood_mode
        if mode == "dual":
            # Congestion-driven dual-neighborhood cadence grounded in active queue waiting:
            # - Heavy multi-stage congestion (delta_wait >= 0.35, delayed >= 8; e.g. J500/J1000):
            #   full 1:1 BFC/BSC alternation + cooperative elite BSC polish.
            # - Moderate congestion (delta_wait >= 0.22, delayed >= 6): 3:1 BFC:BSC cycle.
            # - Light load (zero/near-zero queue waiting; e.g. J25/J100/J250): formation-driven
            #   search with zero wasted standalone BSC sweeps, paired with event-triggered
            #   cooperative BSC micro-polish whenever a new global elite has delayed batches.
            delayed, wait_ratio = self._active_congestion()
            if wait_ratio >= 0.35 and delayed >= 8:
                return "formation" if iterations % 2 else "sequencing"
            if wait_ratio >= 0.22 and delayed >= 6:
                return "sequencing" if iterations % 4 == 0 else "formation"
            return "formation"
        if mode == "bfc_only":
            return "formation"
        if mode == "bsc_only":
            return "sequencing"
        return "formation" if self.rng.random() < 0.5 else "sequencing"

    def run(self) -> RunResult:
        population = self._initial_colony()
        history = [self.archive.best.objective]
        history_evals = [self.budget.evaluations]
        self.anytime_curve = [(round(self.budget.elapsed, 3), int(self.archive.best.objective))]
        iterations = 0
        no_eval_iters = 0
        termination_reason = "budget_exhausted"

        def record_anytime() -> None:
            cur_best = int(self.archive.best.objective)
            if not self.anytime_curve or cur_best < self.anytime_curve[-1][1]:
                self.anytime_curve.append((round(self.budget.elapsed, 3), cur_best))

        def search_step() -> bool:
            nonlocal iterations, no_eval_iters, termination_reason
            iterations += 1
            ev0 = self.budget.evaluations
            role = self._select_role(iterations)
            self._phase(population, role)
            record_anytime()
            if self.budget.evaluations == ev0:
                no_eval_iters += 1
            else:
                no_eval_iters = 0
                history.append(self.archive.best.objective)
                history_evals.append(self.budget.evaluations)
            if no_eval_iters >= max(10, self.config.abandonment_limit):
                termination_reason = "no_evaluable_candidate"
                return False
            return True

        search_tlim = self.budget.time_limit_seconds
        intens_share = 0.06 if self.instance.job_count < 250 else 0.16
        phase1_share = 0.90 if self.instance.job_count < 250 else 0.78
        if self.flags.intensification_enabled and search_tlim is not None:
            phase1_horizon = phase1_share * search_tlim
            while not self.budget.exhausted and self.budget.elapsed < phase1_horizon:
                if not search_step():
                    break
            if not self.budget.exhausted and termination_reason != "no_evaluable_candidate":
                obj0 = self.archive.best.objective
                self._intensify(population, time_cap_seconds=intens_share * search_tlim)
                record_anytime()
                if self.archive.best.objective < obj0:
                    history.append(self.archive.best.objective)
                    history_evals.append(self.budget.evaluations)
                    no_eval_iters = 0

        # Phase 3: Remaining search budget up to initial CP-SAT boundary
        while not self.budget.exhausted and termination_reason != "no_evaluable_candidate":
            if not search_step():
                break

        # Phase 4: Initial CP-SAT repair + return unused budget to main search + post-repair polish
        if self.assignment_repair_applicable:
            post_polish_reserve = (
                min(
                    3.0,
                    (0.05 if self.instance.job_count < 250 else 0.04) * self.config.time_limit_seconds,
                )
                if (self.flags.intensification_enabled and self.config.time_limit_seconds is not None)
                else 0.0
            )
            first_cp_cap = (
                max(0.0, self.config.time_limit_seconds - self.budget.elapsed - post_polish_reserve)
                if self.config.time_limit_seconds is not None
                else None
            )
            if self._mathematical_repair(population, max_seconds_override=first_cp_cap):
                record_anytime()
                history.append(self.archive.best.objective)
                history_evals.append(self.budget.evaluations)
            if self.config.time_limit_seconds is not None:
                self.budget.time_limit_seconds = self.config.time_limit_seconds
            final_reserve = (
                min(self.config.mathematical_repair_seconds, 0.10 * self.config.time_limit_seconds)
                if self.config.time_limit_seconds is not None
                else 0.0
            )
            no_eval_iters = 0
            termination_reason = "budget_exhausted"
            while not self.budget.exhausted and (
                self.config.time_limit_seconds is None
                or self.budget.elapsed < self.config.time_limit_seconds - final_reserve - post_polish_reserve
            ):
                if not search_step():
                    break
            if final_reserve >= 0.01 and not self.budget.exhausted:
                second_cp_cap = (
                    min(
                        final_reserve,
                        max(0.0, self.config.time_limit_seconds - self.budget.elapsed - post_polish_reserve),
                    )
                    if self.config.time_limit_seconds is not None
                    else final_reserve
                )
                if second_cp_cap >= 0.05 and self._mathematical_repair(
                    population, max_seconds_override=second_cp_cap
                ):
                    record_anytime()
                    history.append(self.archive.best.objective)
                    history_evals.append(self.budget.evaluations)
            if post_polish_reserve >= 0.03 and not self.budget.exhausted:
                if self._post_repair_polish(population, time_cap_seconds=post_polish_reserve):
                    record_anytime()
                    history.append(self.archive.best.objective)
                    history_evals.append(self.budget.evaluations)
            no_eval_iters = 0
            while not self.budget.exhausted:
                if not search_step():
                    break

        best = self.archive.best
        obj_before_idle = best.schedule.objective
        if self.flags.strategic_idle_enabled:
            final_dispatch = decode_structure(
                self.instance,
                best.solution,
                algorithm=self.schedule_algorithm,
                strategic_idle_best_response=True,
            )
            final_schedule = (
                final_dispatch
                if final_dispatch.objective < best.schedule.objective
                else best.schedule
            )
        else:
            final_schedule = best.schedule

        if not self.anytime_curve or int(final_schedule.objective) < self.anytime_curve[-1][1]:
            self.anytime_curve.append((round(self.budget.elapsed, 3), int(final_schedule.objective)))
        else:
            self.anytime_curve.append((round(self.budget.elapsed, 3), self.anytime_curve[-1][1]))

        validate_schedule(self.instance, final_schedule)
        return RunResult(
            final_schedule,
            self.budget.evaluations,
            self.budget.elapsed,
            iterations,
            tuple(history),
            {
                "variant": self.flags.label,
                "initial_best_objective": self.initial_best_objective,
                "objective_before_strategic_idle": obj_before_idle,
                "strategic_idle_gain": max(0, obj_before_idle - final_schedule.objective),
                "operator_selections": self.operator_selections,
                "operator_calls": self.operator_calls,
                "operator_improvements": self.operator_improvements,
                "operator_noops": self.operator_noops,
                "role_calls": self.role_calls,
                "role_improvements": self.role_improvements,
                "role_gains": self.role_gains,
                "routing_stage_counts": self.routing_stage_counts,
                "move_diag_match_calls": self.move_diag_match_calls,
                "move_diag_match_imps": self.move_diag_match_imps,
                "move_diag_match_gain": self.move_diag_match_gain,
                "move_diag_other_calls": self.move_diag_other_calls,
                "move_diag_other_imps": self.move_diag_other_imps,
                "move_diag_other_gain": self.move_diag_other_gain,
                "scout_attempts": self.scout_attempts,
                "scout_archive_restarts": self.scout_archive_restarts,
                "scout_random_restarts": self.scout_random_restarts,
                "archive_recomb_calls": self.archive_recomb_calls,
                "archive_recomb_imps": self.archive_recomb_imps,
                "anytime_curve": self.anytime_curve,
                "intensification_evaluations": self.intensification_evaluations,
                "intensification_objective_gain": self.intensification_objective_gain,
                "intensification_recon_gain": self.intensification_recon_gain,
                "intensification_cs_triggered": self.intensification_cs_triggered,
                "intensification_cs_evals": self.intensification_cs_evals,
                "intensification_cs_gain": self.intensification_cs_gain,
                "intensification_form_gain": self.intensification_form_gain,
                "assignment_repair_model_calls": self.assignment_repair_model_calls,
                "assignment_repair_objective_gain": self.assignment_repair_objective_gain,
                "assignment_repair_runtime_seconds": self.assignment_repair_runtime_seconds,
                "assignment_repair_solver_runtime_seconds": self.assignment_repair_solver_runtime_seconds,
                "adaptive_seed_best_gain": self.adaptive_seed_best_gain,
                "adaptive_seed_injected": self.adaptive_seed_injected,
                "stage2_dispatch_best_response": final_schedule.metadata.get(
                    "stage2_dispatch_best_response", "explicit_matheuristic"
                ),
                "cpu_runtime_seconds": self.budget.process_elapsed,
                "wall_runtime_seconds": self.budget.wall_elapsed,
                "termination_reason": termination_reason,
            },
            tuple(history_evals),
        )
