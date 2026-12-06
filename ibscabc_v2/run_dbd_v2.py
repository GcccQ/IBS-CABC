"""91-day Real-World DBD case-study runner & Paper Table 10 builder for IBS-CABC v2.5.

Matches the exact 91-day window (RealWorldInstances365 days seed 233..323, 22,927 jobs),
10 stochastic seeds (1..10), official per-day published_time_limit(tau=1.0), and Table 10
aggregation formulas from paper_artifacts/dbd_10seeds_20260831/rebuild_report.py.

Usage examples:
  # 1) Dry-run IBS-CABC v2.5 only (910 runs, ~5.03h on 32 workers)
  python run_dbd_v2.py --algorithms ibscabc --workers 32 --out ./dbd_v25 --dry-run

  # 2) Dry-run all 4 stochastic algorithms at workers=32 (3,640 runs, ~20.1h)
  python run_dbd_v2.py --algorithms all --workers 32 --out ./dbd_v25_all --dry-run

  # 3) Run IBS-CABC v2.5 and merge with archived FFCBSPT/ALNS/TS/Kraul-GA for Table 10
  python run_dbd_v2.py --algorithms ibscabc --workers 32 --repo-root /path/to/IBS-CABC-public --out ./dbd_v25
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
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
from scipy.stats import wilcoxon  # noqa: E402

from cssd_ibscabc.algorithms.common import SearchConfig  # noqa: E402
from cssd_ibscabc.core.feasibility import validate_schedule  # noqa: E402
from cssd_ibscabc.experiments.protocols import published_time_limit  # noqa: E402
from cssd_ibscabc.io.loader import load_instance  # noqa: E402

from ibscabc_v2 import AblationFlags, IBSCABCV2  # noqa: E402

STOCHASTIC_ALGOS = ("ibscabc", "alns", "ts", "kraul_ga")
ALL_SUPPORTED_ALGOS = ("ffcbspt", "ibscabc", "alns", "ts", "kraul_ga")
METHOD_ORDER = ("FFCBSPT", "ALNS", "TS", "Kraul-GA", "IBS-CABC")
ALGO_TO_METHOD = {
    "ffcbspt": "FFCBSPT",
    "alns": "ALNS",
    "ts": "TS",
    "kraul_ga": "Kraul-GA",
    "ibscabc": "IBS-CABC",
}
DELTA_SEED_PAIRS = (
    (1.00, 1.00),
    (0.93, 1.00),
    (1.00, 0.95),
    (0.67, 0.78),
    (0.40, 0.52),
    (0.85, 0.85),
    (0.70, 0.70),
)
FIRST_DAY_SEED = 233
LAST_DAY_SEED = 323
SEEDS = list(range(1, 11))
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260831

SPLIT_REL = "cssd-dbd-case-study/data/case_three_month_proxy91.txt"
ARCHIVED_DBD_BY_SEED_REL = "paper_artifacts/dbd_10seeds_20260831/table9_by_seed.csv"


def _resolve_dbd_days(data_root: Path, repo_root: Path | None) -> list[Path]:
    """Load the exact 91-day instance list (seed 233..323, 22,927 jobs)."""
    if repo_root is not None:
        split_file = repo_root / SPLIT_REL
        if split_file.is_file():
            days = []
            for raw in split_file.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                p = data_root / line
                if not p.is_file():
                    raise FileNotFoundError(f"Missing DBD day file: {p}")
                days.append(p)
            if len(days) == 91:
                return days

    rw_dir = data_root / "RealWorldInstances365"
    if not rw_dir.is_dir():
        raise FileNotFoundError(f"RealWorldInstances365 directory not found under {data_root}")
    by_seed: dict[int, Path] = {}
    pat = re.compile(r"seed_(\d+)\.txt$")
    for p in rw_dir.glob("*.txt"):
        m = pat.search(p.name)
        if m:
            sd = int(m.group(1))
            if FIRST_DAY_SEED <= sd <= LAST_DAY_SEED:
                by_seed[sd] = p
    days = [by_seed[sd] for sd in range(FIRST_DAY_SEED, LAST_DAY_SEED + 1) if sd in by_seed]
    if len(days) != 91:
        raise FileNotFoundError(f"Expected 91 DBD day files (seed 233..323), found {len(days)} under {rw_dir}")
    return days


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


def _run_dbd_task(task: dict[str, Any]) -> dict[str, Any]:
    if task.get("repo_root"):
        bootstrap_sys_path(task["repo_root"])
    inst_path = Path(task["instance_path"])
    inst = load_instance(inst_path)
    algo = task["algorithm"]
    seed = None if task["seed"] is None else int(task["seed"])
    tlim = float(task["time_limit_seconds"])
    release_sum = int(sum(j.release for j in inst.jobs))

    t0 = time.perf_counter()
    c0 = time.process_time()

    if algo == "ffcbspt":
        from kraul_dbd_reproduction.model import load_instance as load_author
        from kraul_dbd_reproduction.solvers import solve_ffcbspt

        author = load_author(inst_path)
        raw = solve_ffcbspt(author)
        wall = time.perf_counter() - t0
        cpu = time.process_time() - c0
        return {
            "task_id": task["task_id"],
            "day_index": int(task["day_index"]),
            "instance": inst.name,
            "jobs": int(inst.job_count),
            "release_sum": release_sum,
            "algorithm": "ffcbspt",
            "method": "FFCBSPT",
            "algorithm_version": "baseline_v1",
            "seed": None,
            "time_limit_seconds": 0.0,
            "runtime_seconds": float(wall),
            "process_cpu_seconds": float(cpu),
            "objective": int(raw["objective"]),
            "tis_sum": float(raw["average_time_in_system"] * inst.job_count),
            "wait1_sum": float(raw["average_waiting_stage1"] * inst.job_count),
            "wait2_sum": float(raw["average_waiting_stage2"] * inst.job_count),
            "utilization_stage1": float(raw["utilization_stage1"]),
            "utilization_stage2": float(raw["utilization_stage2"]),
            "makespan": int(max(raw["schedule"]["completion_stage2"])),
            "feasible": True,
        }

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
        return {
            "task_id": task["task_id"],
            "day_index": int(task["day_index"]),
            "instance": inst.name,
            "jobs": int(inst.job_count),
            "release_sum": release_sum,
            "algorithm": "ibscabc",
            "method": "IBS-CABC",
            "algorithm_version": "v2.5",
            "seed": seed,
            "time_limit_seconds": tlim,
            "runtime_seconds": float(wall),
            "process_cpu_seconds": float(cpu),
            "objective": int(m.total_completion_time),
            "tis_sum": float(m.average_time_in_system * inst.job_count),
            "wait1_sum": float(m.waiting_stage1 * inst.job_count),
            "wait2_sum": float(m.waiting_stage2 * inst.job_count),
            "utilization_stage1": float(m.utilization_stage1),
            "utilization_stage2": float(m.utilization_stage2),
            "makespan": int(m.makespan),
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
        return {
            "task_id": task["task_id"],
            "day_index": int(task["day_index"]),
            "instance": inst.name,
            "jobs": int(inst.job_count),
            "release_sum": release_sum,
            "algorithm": algo,
            "method": ALGO_TO_METHOD[algo],
            "algorithm_version": "baseline_v1",
            "seed": seed,
            "time_limit_seconds": tlim,
            "runtime_seconds": float(wall),
            "process_cpu_seconds": float(cpu),
            "objective": int(m.total_completion_time),
            "tis_sum": float(m.average_time_in_system * inst.job_count),
            "wait1_sum": float(m.waiting_stage1 * inst.job_count),
            "wait2_sum": float(m.waiting_stage2 * inst.job_count),
            "utilization_stage1": float(m.utilization_stage1),
            "utilization_stage2": float(m.utilization_stage2),
            "makespan": int(m.makespan),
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
        return {
            "task_id": task["task_id"],
            "day_index": int(task["day_index"]),
            "instance": inst.name,
            "jobs": int(inst.job_count),
            "release_sum": release_sum,
            "algorithm": "kraul_ga",
            "method": "Kraul-GA",
            "algorithm_version": "baseline_v1",
            "seed": seed,
            "time_limit_seconds": tlim,
            "runtime_seconds": float(wall),
            "process_cpu_seconds": float(cpu),
            "objective": int(raw["objective"]),
            "tis_sum": float(raw["average_time_in_system"] * inst.job_count),
            "wait1_sum": float(raw["average_waiting_stage1"] * inst.job_count),
            "wait2_sum": float(raw["average_waiting_stage2"] * inst.job_count),
            "utilization_stage1": float(raw["utilization_stage1"]),
            "utilization_stage2": float(raw["utilization_stage2"]),
            "makespan": int(max(raw["schedule"]["completion_stage2"])),
            "feasible": True,
        }

    raise ValueError(f"Unsupported DBD algorithm: {algo}")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    n = len(values)
    idx = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return float(lo), float(hi)


def analyze_dbd(
    jsonl_path: Path,
    out_dir: Path,
    expected_days: int = 91,
    repo_root: Path | None = None,
) -> None:
    """Aggregate 91-day daily runs per seed and build Paper Table 10 & paired reductions."""
    daily: dict[tuple[str, int | None, int], dict[str, Any]] = {}
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                sd = None if r["seed"] is None else int(r["seed"])
                daily[(r["method"], sd, int(r["day_index"]))] = r

    # Group fresh records by (method, seed)
    by_ms: dict[tuple[str, int | None], list[dict[str, Any]]] = defaultdict(list)
    for (method, seed, _), r in daily.items():
        by_ms[(method, seed)].append(r)

    seed_rows_map: dict[tuple[str, int | None], dict[str, Any]] = {}
    fresh_methods = set()
    for (method, seed), recs in sorted(by_ms.items()):
        if len(recs) != expected_days:
            continue
        fresh_methods.add(method)
        total_jobs = sum(r["jobs"] for r in recs)
        seed_rows_map[(method, seed)] = {
            "method": method,
            "source": recs[0].get("algorithm_version", "v2.5"),
            "seed": seed if seed is not None else "",
            "days": len(recs),
            "jobs": total_jobs,
            "time_in_system_mean_min": sum(r["objective"] - r["release_sum"] for r in recs) / total_jobs,
            "waiting_stage1_mean_min": sum(r["wait1_sum"] for r in recs) / total_jobs,
            "waiting_stage2_mean_min": sum(r["wait2_sum"] for r in recs) / total_jobs,
            "stage1_utilization_percent": float(np.mean([r["utilization_stage1"] for r in recs]) * 100.0),
            "stage2_utilization_percent": float(np.mean([r["utilization_stage2"] for r in recs]) * 100.0),
            "sum_Cj2_local": int(sum(r["objective"] for r in recs)),
            "runtime_seconds_sum_daily_runs": float(sum(r["runtime_seconds"] for r in recs)),
            "cpu_seconds_sum_daily_runs": float(sum(r["process_cpu_seconds"] for r in recs)),
        }

    # Merge archived baselines for methods not freshly rerun (only for full 91-day runs)
    if expected_days == 91 and repo_root is not None:
        arch = repo_root / ARCHIVED_DBD_BY_SEED_REL
        if arch.is_file():
            with arch.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    method = row["method"]
                    if method in fresh_methods:
                        continue
                    sd_raw = row["seed"].strip()
                    sd: int | None = int(sd_raw) if sd_raw else None
                    seed_rows_map[(method, sd)] = {
                        "method": method,
                        "source": "archived_v1",
                        "seed": sd if sd is not None else "",
                        "days": int(row["days"]),
                        "jobs": int(row["jobs"]),
                        "time_in_system_mean_min": float(row["time_in_system_mean_min"]),
                        "waiting_stage1_mean_min": float(row["waiting_stage1_mean_min"]),
                        "waiting_stage2_mean_min": float(row["waiting_stage2_mean_min"]),
                        "stage1_utilization_percent": float(row["stage1_utilization_percent"]),
                        "stage2_utilization_percent": float(row["stage2_utilization_percent"]),
                        "sum_Cj2_local": int(row["sum_Cj2_local"]),
                        "runtime_seconds_sum_daily_runs": float(row["runtime_seconds_sum_daily_runs"]),
                        "cpu_seconds_sum_daily_runs": "",
                    }

    seed_rows = sorted(
        seed_rows_map.values(),
        key=lambda r: (
            METHOD_ORDER.index(r["method"]) if r["method"] in METHOD_ORDER else 99,
            -1 if r["seed"] == "" else int(r["seed"]),
        ),
    )
    _write_csv(out_dir / "table10_dbd_by_seed_v2.csv", seed_rows)

    # Paper Table 10 summary (mean (SD))
    fields = (
        ("time_in_system_mean_min", "系统停留时间/min"),
        ("waiting_stage1_mean_min", "阶段1等待/min"),
        ("waiting_stage2_mean_min", "阶段2等待/min"),
        ("stage1_utilization_percent", "阶段1利用率/%"),
        ("stage2_utilization_percent", "阶段2利用率/%"),
    )
    paper_rows = []
    for method in METHOD_ORDER:
        sub = [r for r in seed_rows if r["method"] == method]
        if not sub:
            continue
        prow: dict[str, Any] = {"方法": f"{method} (DBD)", "来源": sub[0]["source"], "种子数": len(sub)}
        for col, label in fields:
            vals = np.asarray([float(r[col]) for r in sub], dtype=float)
            if len(vals) > 1:
                prow[label] = f"{vals.mean():.2f} ({vals.std(ddof=1):.2f})"
            else:
                prow[label] = f"{vals.mean():.2f} (—)"
        paper_rows.append(prow)
    _write_csv(out_dir / "table10_dbd_paper_v2.csv", paper_rows)

    # Paired seed reductions of IBS-CABC v2.5 vs each comparator
    ibs_by_seed = {int(r["seed"]): r for r in seed_rows if r["method"] == "IBS-CABC" and r["seed"] != ""}
    red_rows = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    if ibs_by_seed:
        for other in ("FFCBSPT", "ALNS", "TS", "Kraul-GA"):
            other_sub = [r for r in seed_rows if r["method"] == other]
            if not other_sub:
                continue
            for col, label in fields[:3]:  # TIS, wait1, wait2 (lower is better)
                if other == "FFCBSPT":
                    ref = float(other_sub[0][col])
                    reds = np.asarray([100.0 * (ref - float(ibs_by_seed[sd][col])) / ref for sd in sorted(ibs_by_seed)])
                else:
                    oth_map = {int(r["seed"]): r for r in other_sub if r["seed"] != ""}
                    common = sorted(set(ibs_by_seed) & set(oth_map))
                    if not common:
                        continue
                    reds = np.asarray(
                        [
                            100.0 * (float(oth_map[sd][col]) - float(ibs_by_seed[sd][col])) / float(oth_map[sd][col])
                            for sd in common
                        ]
                    )
                lo, hi = _bootstrap_ci(reds, rng)
                nz = reds[reds != 0.0]
                pv = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
                red_rows.append(
                    {
                        "comparator": other,
                        "metric": label,
                        "seeds": len(reds),
                        "mean_reduction_pct": round(float(reds.mean()), 4),
                        "ci95_low_pct": round(lo, 4),
                        "ci95_high_pct": round(hi, 4),
                        "wilcoxon_p": pv,
                    }
                )
    _write_csv(out_dir / "table10_paired_reductions_v2.csv", red_rows)

    print(f"\n=== DBD Table 10 Written to {out_dir} ===")
    for r in paper_rows:
        print(
            f"  {r['方法']:16s} ({r['来源']:11s}, n={r['种子数']:2d}) | "
            f"TIS={r['系统停留时间/min']:13s} | W1={r['阶段1等待/min']:12s} | W2={r['阶段2等待/min']:12s} | "
            f"U1={r['阶段1利用率/%']:12s} | U2={r['阶段2利用率/%']:12s}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 91-day Real-World DBD case study for IBS-CABC v2.5.")
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["ibscabc"],
        help="Algorithms to run: ibscabc, alns, ts, kraul_ga, or 'all'",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--recycle-tasks", type=int, default=8)
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--smoke", action="store_true", help="Quick 4-day x 1-seed 3s smoke test")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    algos = list(ALL_SUPPORTED_ALGOS) if "all" in args.algorithms else list(args.algorithms)
    for a in algos:
        if a not in ALL_SUPPORTED_ALGOS:
            raise ValueError(f"Unknown algorithm: {a}. Choose from {ALL_SUPPORTED_ALGOS} or 'all'.")

    repo_root = resolve_repo_root(args.repo_root)
    if repo_root is not None:
        bootstrap_sys_path(repo_root)
    data_root = resolve_data_root(args.data_root, repo_root)
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "dbd_v2_results.jsonl"

    days = _resolve_dbd_days(data_root, repo_root)
    if args.smoke:
        days = days[:4]
        seeds = [1]
    else:
        seeds = list(args.seeds)

    if args.analyze_only:
        analyze_dbd(jsonl_path, out_dir, expected_days=len(days), repo_root=repo_root)
        return 0

    tasks: list[dict[str, Any]] = []
    total_ws = 0.0
    total_jobs = 0
    for day_idx, p in enumerate(days):
        inst = load_instance(p)
        total_jobs += inst.job_count
        tlim = 3.0 if args.smoke else published_time_limit(inst, tau=1.0)
        for a in algos:
            algo_seeds: list[int | None] = [None] if a == "ffcbspt" else list(seeds)
            for sd in algo_seeds:
                sd_tag = "det" if sd is None else f"s{sd:02d}"
                tid = f"DBD__d{day_idx:02d}__{p.stem}__{a}__{sd_tag}"
                tasks.append(
                    {
                        "task_id": tid,
                        "day_index": day_idx,
                        "instance_path": str(p),
                        "algorithm": a,
                        "seed": sd,
                        "time_limit_seconds": 0.0 if a == "ffcbspt" else tlim,
                        "repo_root": str(repo_root) if repo_root is not None else None,
                    }
                )
                if a != "ffcbspt":
                    total_ws += tlim

    done = _load_done(jsonl_path)
    pending = [t for t in tasks if t["task_id"] not in done]
    print(f"=== DBD 91-Day Case Study v2.5 | Algorithms: {algos} | Workers: {args.workers} ===")
    print(f"    days={len(days)} (total_jobs={total_jobs}) x {len(seeds)} seeds x {len(algos)} algos = {len(tasks)} runs")
    print(
        f"    done={len(done)} pending={len(pending)} | "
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
                    futs = [pool.submit(_run_dbd_task, t) for t in batch]
                    for fut in concurrent.futures.as_completed(futs):
                        row = fut.result()
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_cnt += 1
                        if done_cnt % 20 == 0 or done_cnt == len(pending):
                            el = time.perf_counter() - t0
                            eta = (len(pending) - done_cnt) / max(done_cnt / max(el, 1e-6), 1e-6)
                            print(
                                f"  [dbd] {done_cnt}/{len(pending)} ({100*done_cnt/len(pending):.1f}%) "
                                f"elapsed={el/60:.1f}m eta={eta/60:.1f}m",
                                flush=True,
                            )

    analyze_dbd(jsonl_path, out_dir, expected_days=len(days), repo_root=repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
