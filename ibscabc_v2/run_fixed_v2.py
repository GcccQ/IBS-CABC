"""Fixed-scale (J100/J250/J500/J1000) main benchmark runner & Tables 4-8 builder for IBS-CABC v2.5.

Designed for Linux servers (default --workers 32, single internal thread per task,
worker pool recycling, atomic JSONL checkpointing with auto-resume).

Usage examples:
  # 1) Dry-run IBS-CABC v2.5 only (2,000 runs, ~15.76h on 32 workers)
  python run_fixed_v2.py --algorithms ibscabc --workers 32 --out ./fixed_v25 --dry-run

  # 2) Dry-run all 4 algorithms at clean workers=32 (8,000 runs, ~63.05h, 100% hardware/CPU parity)
  python run_fixed_v2.py --algorithms all --workers 32 --out ./fixed_v25_all --dry-run

  # 3) Run IBS-CABC v2.5 and automatically merge with archived ALNS/TS/Kraul-GA for Tables 4-8
  python run_fixed_v2.py --algorithms ibscabc --workers 32 --repo-root /path/to/IBS-CABC-public --out ./fixed_v25
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from path_utils import bootstrap_sys_path, resolve_data_root, resolve_repo_root  # noqa: E402

bootstrap_sys_path()

import numpy as np  # noqa: E402
from scipy.stats import rankdata, wilcoxon  # noqa: E402

from cssd_ibscabc.algorithms.common import SearchConfig  # noqa: E402
from cssd_ibscabc.bounds import published_jobwise_lower_bound  # noqa: E402
from cssd_ibscabc.core.feasibility import validate_schedule  # noqa: E402
from cssd_ibscabc.experiments.protocols import published_time_limit  # noqa: E402
from cssd_ibscabc.io.loader import load_instance  # noqa: E402

from ibscabc_v2 import AblationFlags, IBSCABCV2  # noqa: E402

SCALES = (100, 250, 500, 1000)
SEEDS_BY_SCALE = {
    100: list(range(1, 31)),
    250: list(range(1, 31)),
    500: list(range(1, 21)),
    1000: list(range(1, 21)),
}
ALGO_ORDER = ("alns", "ts", "kraul_ga", "ibscabc")
ALGO_LABELS = {"alns": "ALNS", "ts": "TS", "kraul_ga": "Kraul-GA", "ibscabc": "IBS-CABC"}
DELTA_SEED_PAIRS = (
    (1.00, 1.00),
    (0.93, 1.00),
    (1.00, 0.95),
    (0.67, 0.78),
    (0.40, 0.52),
    (0.85, 0.85),
    (0.70, 0.70),
)
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260831

ARCHIVED_FIXED_REL = (
    "cssd-fixed-multiseed-server32-w72-final/"
    "fixed_30_20_server32_w72_report_bundle/outputs/"
    "fixed_30_20_server32_w72/report/all_repetitions.csv"
)


def _holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist()


def _bootstrap_ci(values: np.ndarray, stat_fn, rng: np.random.Generator) -> tuple[float, float]:
    n = len(values)
    idx = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    stats = stat_fn(values[idx], axis=1)
    lo, hi = np.quantile(stats, (0.025, 0.975))
    return float(lo), float(hi)


def _rank_biserial(diffs: np.ndarray) -> float:
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz), method="average")
    pos = float(ranks[nz > 0.0].sum())
    neg = float(ranks[nz < 0.0].sum())
    return (pos - neg) / (pos + neg)


def _load_done(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["task_id"])
            except Exception:
                pass
    return done


def _run_fixed_task(task: dict[str, Any]) -> dict[str, Any]:
    if task.get("repo_root"):
        bootstrap_sys_path(task["repo_root"])
    inst_path = Path(task["instance_path"])
    inst = load_instance(inst_path)
    algo = task["algorithm"]
    seed = int(task["seed"])
    tlim = float(task["time_limit_seconds"])
    lb = int(published_jobwise_lower_bound(inst))

    t0 = time.perf_counter()
    c0 = time.process_time()

    if algo == "ibscabc":
        cfg = SearchConfig(
            max_evaluations=None,
            time_limit_seconds=tlim,
            assignment_repair_enabled=True,
            assignment_repair_workers=1,
            seed=seed,
        )
        res = IBSCABCV2(inst, cfg, AblationFlags("Full")).run()
        wall = time.perf_counter() - t0
        cpu = time.process_time() - c0
        validate_schedule(inst, res.schedule)
        m = res.schedule.metrics
        d = res.diagnostics
        obj = int(m.total_completion_time)
        return {
            "task_id": task["task_id"],
            "jobs": int(inst.job_count),
            "instance": inst.name,
            "instance_sha256": inst.source_sha256,
            "algorithm": "ibscabc",
            "algorithm_version": "v2.5",
            "seed": seed,
            "time_limit_seconds": tlim,
            "solver_reported_runtime_seconds": float(res.runtime_seconds),
            "process_cpu_seconds": float(cpu),
            "runtime_seconds": float(wall),
            "runtime_overrun_seconds": max(0.0, wall - tlim),
            "runtime_underrun_seconds": max(0.0, tlim - wall),
            "termination_reason": str(d.get("termination_reason", "")),
            "lower_bound": lb,
            "objective": obj,
            "average_time_in_system": float(m.average_time_in_system),
            "makespan": int(m.makespan),
            "utilization_stage1_percent": float(100.0 * m.utilization_stage1),
            "utilization_stage2_percent": float(100.0 * m.utilization_stage2),
            "waiting_stage1": float(m.waiting_stage1),
            "waiting_stage2": float(m.waiting_stage2),
            "gap_lb_percent": float(100.0 * (obj - lb) / obj),
            "evaluations": int(res.evaluations),
            "iterations": int(res.iterations),
            "assignment_repair_applicable": bool(inst.job_count <= cfg.assignment_repair_max_jobs),
            "assignment_repair_model_calls": int(d["assignment_repair_model_calls"]),
            "assignment_repair_objective_gain": int(d["assignment_repair_objective_gain"]),
            "assignment_repair_runtime_seconds": float(d["assignment_repair_runtime_seconds"]),
            "assignment_repair_solver_runtime_seconds": float(d["assignment_repair_solver_runtime_seconds"]),
            "assignment_repair_time_share_percent": float(
                100.0 * d["assignment_repair_runtime_seconds"] / wall if wall > 0 else 0.0
            ),
            "intensification_objective_gain": int(d["intensification_objective_gain"]),
            "intensification_cs_gain": int(d["intensification_cs_gain"]),
            "strategic_idle_gain": int(d["strategic_idle_gain"]),
            "feasible": True,
        }

    if algo in ("alns", "ts"):
        from cssd_baselines.alns import solve_alns
        from cssd_baselines.common import BaselineConfig
        from cssd_baselines.tabu_search import solve_tabu_search

        if algo == "alns":
            cfg = BaselineConfig(
                population_size=20,
                stagnation_limit=10,
                candidate_attempts=2,
                cache_capacity=120,
                delta_seed_pairs=DELTA_SEED_PAIRS,
                reaction_factor=0.20,
                initial_temperature_ratio=0.01,
                final_temperature_ratio=0.00001,
                seed=seed,
                max_evaluations=None,
                time_limit_seconds=tlim,
            )
            res = solve_alns(inst, cfg)
        else:
            cfg = BaselineConfig(
                population_size=20,
                stagnation_limit=10,
                candidate_attempts=2,
                cache_capacity=120,
                delta_seed_pairs=DELTA_SEED_PAIRS,
                neighborhood_size=20,
                tabu_tenure=10,
                seed=seed,
                max_evaluations=None,
                time_limit_seconds=tlim,
            )
            res = solve_tabu_search(inst, cfg)
        wall = time.perf_counter() - t0
        cpu = time.process_time() - c0
        validate_schedule(inst, res.schedule)
        m = res.schedule.metrics
        obj = int(m.total_completion_time)
        return {
            "task_id": task["task_id"],
            "jobs": int(inst.job_count),
            "instance": inst.name,
            "instance_sha256": inst.source_sha256,
            "algorithm": algo,
            "algorithm_version": "baseline_v1",
            "seed": seed,
            "time_limit_seconds": tlim,
            "solver_reported_runtime_seconds": float(res.runtime_seconds),
            "process_cpu_seconds": float(cpu),
            "runtime_seconds": float(wall),
            "runtime_overrun_seconds": max(0.0, wall - tlim),
            "runtime_underrun_seconds": max(0.0, tlim - wall),
            "termination_reason": str(res.diagnostics.get("termination_reason", "")),
            "lower_bound": lb,
            "objective": obj,
            "average_time_in_system": float(m.average_time_in_system),
            "makespan": int(m.makespan),
            "utilization_stage1_percent": float(100.0 * m.utilization_stage1),
            "utilization_stage2_percent": float(100.0 * m.utilization_stage2),
            "waiting_stage1": float(m.waiting_stage1),
            "waiting_stage2": float(m.waiting_stage2),
            "gap_lb_percent": float(100.0 * (obj - lb) / obj),
            "evaluations": int(res.evaluations),
            "iterations": int(res.iterations),
            "feasible": True,
        }

    if algo == "kraul_ga":
        from kraul_dbd_reproduction.model import load_instance as load_author
        from kraul_dbd_reproduction.solvers import solve_kraul_ga

        author = load_author(inst_path)
        raw = solve_kraul_ga(
            author,
            seed=seed,
            time_limit_seconds=tlim,
            max_evaluations=None,
            profile="paper_final",
            overrides={},
        )
        wall = time.perf_counter() - t0
        cpu = time.process_time() - c0
        obj = int(raw["objective"])
        return {
            "task_id": task["task_id"],
            "jobs": int(inst.job_count),
            "instance": inst.name,
            "instance_sha256": inst.source_sha256,
            "algorithm": "kraul_ga",
            "algorithm_version": "baseline_v1",
            "seed": seed,
            "time_limit_seconds": tlim,
            "solver_reported_runtime_seconds": float(raw["runtime_seconds"]),
            "process_cpu_seconds": float(cpu),
            "runtime_seconds": float(wall),
            "runtime_overrun_seconds": max(0.0, wall - tlim),
            "runtime_underrun_seconds": max(0.0, tlim - wall),
            "termination_reason": str(raw.get("algorithm_diagnostics", {}).get("termination_reason", "")),
            "lower_bound": lb,
            "objective": obj,
            "average_time_in_system": float(raw["average_time_in_system"]),
            "makespan": int(max(raw["schedule"]["completion_stage2"])),
            "utilization_stage1_percent": float(100.0 * raw["utilization_stage1"]),
            "utilization_stage2_percent": float(100.0 * raw["utilization_stage2"]),
            "waiting_stage1": float(raw["average_waiting_stage1"]),
            "waiting_stage2": float(raw["average_waiting_stage2"]),
            "gap_lb_percent": float(100.0 * (obj - lb) / obj),
            "feasible": True,
        }

    raise ValueError(f"Unsupported algorithm: {algo}")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def analyze_fixed(
    jsonl_path: Path,
    out_dir: Path,
    repo_root: Path | None = None,
    archived_csv: Path | None = None,
) -> None:
    """Merge fresh v2.5 records with archived baselines (when needed) and rebuild Tables 4-8."""
    fresh_by_key: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                key = (int(r["jobs"]), r["instance"], r["algorithm"], int(r["seed"]))
                fresh_by_key[key] = r

    merged: dict[tuple[int, str, str, int], dict[str, Any]] = dict(fresh_by_key)
    fresh_algos = {k[2] for k in fresh_by_key}

    # If baselines were not freshly rerun, load them from archived all_repetitions.csv
    if archived_csv is None and repo_root is not None:
        cand = repo_root / ARCHIVED_FIXED_REL
        if cand.is_file():
            archived_csv = cand
    if archived_csv is not None and archived_csv.is_file():
        with archived_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                algo = row["algorithm"]
                if algo in fresh_algos:
                    continue
                key = (int(row["jobs"]), row["instance"], algo, int(row["seed"]))
                if key in merged:
                    continue
                merged[key] = {
                    "task_id": row["task_id"],
                    "jobs": int(row["jobs"]),
                    "instance": row["instance"],
                    "instance_sha256": row.get("instance_sha256", ""),
                    "algorithm": algo,
                    "algorithm_version": "archived_v1",
                    "seed": int(row["seed"]),
                    "time_limit_seconds": float(row["time_limit_seconds"]),
                    "process_cpu_seconds": float(row["process_cpu_seconds"]),
                    "runtime_seconds": float(row["runtime_seconds"]),
                    "lower_bound": int(row["lower_bound"]),
                    "objective": int(row["objective"]),
                    "average_time_in_system": float(row["average_time_in_system"]),
                    "makespan": int(row["makespan"]),
                    "utilization_stage1_percent": float(row["utilization_stage1_percent"]),
                    "utilization_stage2_percent": float(row["utilization_stage2_percent"]),
                    "waiting_stage1": float(row["waiting_stage1"]),
                    "waiting_stage2": float(row["waiting_stage2"]),
                    "gap_lb_percent": float(row["gap_lb_percent"]),
                    "feasible": True,
                }

    all_rows = sorted(merged.values(), key=lambda r: (r["jobs"], r["instance"], r["algorithm"], r["seed"]))
    _write_csv(out_dir / "all_repetitions_v2.csv", all_rows)

    # Group by (jobs, instance, algorithm)
    by_jia: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_jia[(r["jobs"], r["instance"], r["algorithm"])].append(r)

    scales_present = sorted({r["jobs"] for r in all_rows})
    algos_present = [a for a in ALGO_ORDER if any(r["algorithm"] == a for r in all_rows)]

    # Tables 4-7 summary per scale
    summary_rows = []
    for sc in scales_present:
        insts = sorted({k[1] for k in by_jia if k[0] == sc and k[2] == "ibscabc"})
        if not insts:
            insts = sorted({k[1] for k in by_jia if k[0] == sc})
        # Best per-instance mean objective across algorithms for RPR
        best_inst_obj: dict[str, float] = {}
        for inst in insts:
            means = [
                statistics.fmean(x["objective"] for x in by_jia[(sc, inst, a)])
                for a in algos_present
                if (sc, inst, a) in by_jia
            ]
            if means:
                best_inst_obj[inst] = min(means)

        for a in algos_present:
            inst_means = [
                statistics.fmean(x["objective"] for x in by_jia[(sc, inst, a)])
                for inst in insts
                if (sc, inst, a) in by_jia
            ]
            if not inst_means:
                continue
            flat = [x for inst in insts for x in by_jia.get((sc, inst, a), [])]
            rprs = [
                100.0 * (statistics.fmean(x["objective"] for x in by_jia[(sc, inst, a)]) - best_inst_obj[inst]) / best_inst_obj[inst]
                for inst in insts
                if (sc, inst, a) in by_jia and inst in best_inst_obj
            ]
            avg_wall = statistics.fmean(x["runtime_seconds"] for x in flat)
            avg_cpu = statistics.fmean(x["process_cpu_seconds"] for x in flat)
            summary_rows.append(
                {
                    "scale": f"J{sc}",
                    "algorithm": ALGO_LABELS.get(a, a),
                    "source": flat[0].get("algorithm_version", ""),
                    "instances": len(inst_means),
                    "runs": len(flat),
                    "mean_tc": round(float(np.mean(inst_means)), 2),
                    "inter_inst_sd_tc": round(float(np.std(inst_means, ddof=1)) if len(inst_means) > 1 else 0.0, 2),
                    "mean_gap_lb_pct": round(statistics.fmean(x["gap_lb_percent"] for x in flat), 3),
                    "mean_rpr_pct": round(float(np.mean(rprs)), 4),
                    "mean_tis": round(statistics.fmean(x["average_time_in_system"] for x in flat), 2),
                    "mean_makespan": round(statistics.fmean(x["makespan"] for x in flat), 2),
                    "mean_util1_pct": round(statistics.fmean(x["utilization_stage1_percent"] for x in flat), 2),
                    "mean_util2_pct": round(statistics.fmean(x["utilization_stage2_percent"] for x in flat), 2),
                    "mean_wait1": round(statistics.fmean(x["waiting_stage1"] for x in flat), 2),
                    "mean_wait2": round(statistics.fmean(x["waiting_stage2"] for x in flat), 2),
                    "avg_wall_s": round(avg_wall, 2),
                    "avg_cpu_s": round(avg_cpu, 2),
                    "cpu_to_wall_ratio": round(avg_cpu / max(avg_wall, 1e-9), 3),
                }
            )
    _write_csv(out_dir / "table4_7_summary_v2.csv", summary_rows)

    # Table 8 paired statistics: IBS-CABC v2.5 vs each baseline per scale + overall
    paired_rows = []
    baselines = [a for a in ("alns", "ts", "kraul_ga") if a in algos_present]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    if "ibscabc" in algos_present and baselines:
        raw_ps = []
        for base in baselines:
            all_ibs: list[float] = []
            all_oth: list[float] = []
            for sc in scales_present:
                insts = sorted(
                    {k[1] for k in by_jia if k[0] == sc and k[2] == "ibscabc"}
                    & {k[1] for k in by_jia if k[0] == sc and k[2] == base}
                )
                if not insts:
                    continue
                ibs_v = np.asarray([statistics.fmean(x["objective"] for x in by_jia[(sc, i, "ibscabc")]) for i in insts])
                oth_v = np.asarray([statistics.fmean(x["objective"] for x in by_jia[(sc, i, base)]) for i in insts])
                all_ibs.extend(ibs_v.tolist())
                all_oth.extend(oth_v.tolist())
                rel = 100.0 * (oth_v - ibs_v) / oth_v  # positive => IBS-CABC beats baseline
                lo, hi = _bootstrap_ci(rel, np.mean, rng)
                med_lo, med_hi = _bootstrap_ci(rel, np.median, rng)
                nz = rel[rel != 0.0]
                pv = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
                raw_ps.append(pv)
                paired_rows.append(
                    {
                        "scope": f"J{sc}",
                        "baseline": ALGO_LABELS[base],
                        "instances": len(insts),
                        "ibs_mean_tc": round(float(ibs_v.mean()), 2),
                        "baseline_mean_tc": round(float(oth_v.mean()), 2),
                        "mean_reduction_pct": round(float(rel.mean()), 4),
                        "mean_ci95_low_pct": round(lo, 4),
                        "mean_ci95_high_pct": round(hi, 4),
                        "median_reduction_pct": round(float(np.median(rel)), 4),
                        "median_ci95_low_pct": round(med_lo, 4),
                        "median_ci95_high_pct": round(med_hi, 4),
                        "wilcoxon_p": pv,
                        "holm_p": 0.0,
                        "rank_biserial": round(_rank_biserial(rel), 4),
                        "W_T_L": f"{int((rel > 0).sum())}/{int((rel == 0).sum())}/{int((rel < 0).sum())}",
                    }
                )
            if all_ibs:
                ibs_all = np.asarray(all_ibs)
                oth_all = np.asarray(all_oth)
                rel = 100.0 * (oth_all - ibs_all) / oth_all
                lo, hi = _bootstrap_ci(rel, np.mean, rng)
                med_lo, med_hi = _bootstrap_ci(rel, np.median, rng)
                nz = rel[rel != 0.0]
                pv = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
                raw_ps.append(pv)
                paired_rows.append(
                    {
                        "scope": "Overall",
                        "baseline": ALGO_LABELS[base],
                        "instances": len(ibs_all),
                        "ibs_mean_tc": round(float(ibs_all.mean()), 2),
                        "baseline_mean_tc": round(float(oth_all.mean()), 2),
                        "mean_reduction_pct": round(float(rel.mean()), 4),
                        "mean_ci95_low_pct": round(lo, 4),
                        "mean_ci95_high_pct": round(hi, 4),
                        "median_reduction_pct": round(float(np.median(rel)), 4),
                        "median_ci95_low_pct": round(med_lo, 4),
                        "median_ci95_high_pct": round(med_hi, 4),
                        "wilcoxon_p": pv,
                        "holm_p": 0.0,
                        "rank_biserial": round(_rank_biserial(rel), 4),
                        "W_T_L": f"{int((rel > 0).sum())}/{int((rel == 0).sum())}/{int((rel < 0).sum())}",
                    }
                )
        for row, hp in zip(paired_rows, _holm_adjust(raw_ps)):
            row["holm_p"] = hp
    _write_csv(out_dir / "table8_paired_v2.csv", paired_rows)

    print(f"\n=== Fixed-Scale Tables Written to {out_dir} ===")
    for r in summary_rows:
        print(
            f"  {r['scale']:5s} {r['algorithm']:9s} ({r['source']:11s}) | "
            f"TC={r['mean_tc']:10.2f} | GapLB={r['mean_gap_lb_pct']:5.2f}% | "
            f"RPR={r['mean_rpr_pct']:6.3f}% | wall={r['avg_wall_s']:6.1f}s cpu={r['avg_cpu_s']:6.1f}s (ratio={r['cpu_to_wall_ratio']:.2f})"
        )
    if paired_rows:
        print("\n=== Table 8: IBS-CABC v2.5 vs Baselines ===")
        for r in paired_rows:
            print(
                f"  {r['scope']:7s} vs {r['baseline']:8s} | red={r['mean_reduction_pct']:+7.3f}% "
                f"(med {r['median_reduction_pct']:+7.3f}%) | W/T/L={r['W_T_L']:7s} | "
                f"p={r['wilcoxon_p']:.3e} | holm={r['holm_p']:.3e}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fixed-scale J100-J1000 main benchmark for IBS-CABC v2.5.")
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["ibscabc"],
        help="Algorithms to run: ibscabc, alns, ts, kraul_ga, or 'all'",
    )
    parser.add_argument("--scales", nargs="+", type=int, default=list(SCALES))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--recycle-tasks", type=int, default=8, help="Tasks per worker before pool recycle")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--smoke", action="store_true", help="Quick 4-instance 3s smoke test")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    algos = list(ALGO_ORDER) if "all" in args.algorithms else list(args.algorithms)
    for a in algos:
        if a not in ALGO_ORDER:
            raise ValueError(f"Unknown algorithm: {a}. Choose from {ALGO_ORDER} or 'all'.")

    repo_root = resolve_repo_root(args.repo_root)
    if repo_root is not None:
        bootstrap_sys_path(repo_root)
    data_root = resolve_data_root(args.data_root, repo_root)
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "fixed_v2_results.jsonl"

    if args.analyze_only:
        analyze_fixed(jsonl_path, out_dir, repo_root=repo_root)
        return 0

    tasks: list[dict[str, Any]] = []
    total_ws = 0.0
    print(f"=== Fixed-Scale v2.5 Benchmark | Algorithms: {algos} | Workers: {args.workers} ===")
    print(f"    repo_root={repo_root} | data_root={data_root}")
    for sc in args.scales:
        inst_paths = sorted((data_root / "Instances100-1000" / f"J_{sc}").glob("*.txt"))
        if not inst_paths:
            raise FileNotFoundError(f"No instances found under {data_root / 'Instances100-1000' / f'J_{sc}'}")
        seeds = [1] if args.smoke else SEEDS_BY_SCALE[sc]
        if args.smoke:
            inst_paths = inst_paths[:1]
        sample_inst = load_instance(inst_paths[0])
        tlim = 3.0 if args.smoke else published_time_limit(sample_inst, tau=1.0)
        sc_tasks = 0
        for p in inst_paths:
            for a in algos:
                for sd in seeds:
                    tid = f"J{sc}__{p.stem}__{a}__s{sd:02d}"
                    tasks.append(
                        {
                            "task_id": tid,
                            "jobs": sc,
                            "instance_path": str(p),
                            "algorithm": a,
                            "seed": sd,
                            "time_limit_seconds": tlim,
                            "repo_root": str(repo_root) if repo_root is not None else None,
                        }
                    )
                    sc_tasks += 1
                    total_ws += tlim
        print(
            f"  J{sc:<4d} | {len(inst_paths):2d} inst x {len(seeds):2d} seeds x {len(algos)} algos = "
            f"{sc_tasks:4d} runs @ {tlim:6.2f}s (~{sc_tasks * tlim / max(1, args.workers) / 3600:.2f} h)"
        )

    done = _load_done(jsonl_path)
    pending = [t for t in tasks if t["task_id"] not in done]
    print(
        f"TOTAL: {len(tasks)} tasks (done={len(done)}, pending={len(pending)}) | "
        f"Estimated wall time on {args.workers} workers: ~{total_ws / max(1, args.workers) / 3600:.2f} hours\n"
    )
    if args.dry_run:
        return 0

    if pending:
        t0 = time.perf_counter()
        done_cnt = 0
        gen_limit = max(args.workers, args.workers * max(1, args.recycle_tasks))
        with jsonl_path.open("a", encoding="utf-8") as fout:
            for offset in range(0, len(pending), gen_limit):
                batch = pending[offset : offset + gen_limit]
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futs = [pool.submit(_run_fixed_task, t) for t in batch]
                    for fut in concurrent.futures.as_completed(futs):
                        row = fut.result()
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_cnt += 1
                        if done_cnt % 10 == 0 or done_cnt == len(pending):
                            el = time.perf_counter() - t0
                            eta = (len(pending) - done_cnt) / max(done_cnt / max(el, 1e-6), 1e-6)
                            print(
                                f"  [fixed] {done_cnt}/{len(pending)} ({100*done_cnt/len(pending):.1f}%) "
                                f"elapsed={el/60:.1f}m eta={eta/60:.1f}m",
                                flush=True,
                            )

    analyze_fixed(jsonl_path, out_dir, repo_root=repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
