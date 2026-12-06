"""Standalone, resumable ablation & v2-vs-v1 verification runner.

Supports both fast local verification (--mode small) and full-scale server
campaigns (--mode full-scale) with durable JSONL checkpointing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

from path_utils import bootstrap_sys_path, resolve_data_root  # noqa: E402

bootstrap_sys_path()

from cssd_ibscabc.algorithms.common import SearchConfig  # noqa: E402
from cssd_ibscabc.algorithms.ibscabc import IBSCABC  # noqa: E402
from cssd_ibscabc.io.loader import load_instance  # noqa: E402

from ibscabc_v2 import AblationFlags, IBSCABCV2  # noqa: E402

DEFAULT_DATA_ROOT = resolve_data_root()

V2_FULL_SPECS: dict[str, AblationFlags] = {
    "Full": AblationFlags("Full"),
    "wo_Bottleneck": AblationFlags("wo_Bottleneck", bottleneck_aware=False),
    "BFC_only": AblationFlags("BFC_only", neighborhood_mode="bfc_only"),
    "BSC_only": AblationFlags("BSC_only", neighborhood_mode="bsc_only"),
    "Random_Role": AblationFlags("Random_Role", neighborhood_mode="random_role"),
    "BFC_only_wo_BA": AblationFlags("BFC_only_wo_BA", bottleneck_aware=False, neighborhood_mode="bfc_only"),
    "BSC_only_wo_BA": AblationFlags("BSC_only_wo_BA", bottleneck_aware=False, neighborhood_mode="bsc_only"),
    "wo_Archive": AblationFlags("wo_Archive", archive_enabled=False),
    "wo_Intensification": AblationFlags("wo_Intensification", intensification_enabled=False),
    "wo_Alignment": AblationFlags("wo_Alignment", cross_stage_alignment_enabled=False),
    "wo_AdaptiveSeed": AblationFlags("wo_AdaptiveSeed", adaptive_seed_enabled=False),
    "wo_StrategicIdle": AblationFlags("wo_StrategicIdle", strategic_idle_enabled=False),
    "wo_CPSAT": AblationFlags("wo_CPSAT", assignment_repair_enabled=False),
}

V2_CORE_SPECS: dict[str, AblationFlags] = {
    "Core_BA_Dual": AblationFlags(
        "Core_BA_Dual", True, "dual", True, False, False, False, False, False
    ),
    "Core_NoBA_Dual": AblationFlags(
        "Core_NoBA_Dual", False, "dual", True, False, False, False, False, False
    ),
    "Core_BA_BFC": AblationFlags(
        "Core_BA_BFC", True, "bfc_only", True, False, False, False, False, False
    ),
    "Core_NoBA_BFC": AblationFlags(
        "Core_NoBA_BFC", False, "bfc_only", True, False, False, False, False, False
    ),
    "Core_BA_BSC": AblationFlags(
        "Core_BA_BSC", True, "bsc_only", True, False, False, False, False, False
    ),
    "Core_NoBA_BSC": AblationFlags(
        "Core_NoBA_BSC", False, "bsc_only", True, False, False, False, False, False
    ),
    "Core_BA_Dual_woArchive": AblationFlags(
        "Core_BA_Dual_woArchive", True, "dual", False, False, False, False, False, False
    ),
    "Core_BA_RandomRole": AblationFlags(
        "Core_BA_RandomRole", True, "random_role", True, False, False, False, False, False
    ),
}

ALL_V2_SPECS = {**V2_FULL_SPECS, **V2_CORE_SPECS}


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    if task.get("repo_root"):
        bootstrap_sys_path(task["repo_root"])
    inst = load_instance(Path(task["instance_path"]))
    variant = task["variant"]
    t0 = time.perf_counter()

    if variant == "V1_Original_Full":
        cfg = SearchConfig(
            max_evaluations=None,
            time_limit_seconds=task["time_limit_seconds"],
            assignment_repair_enabled=True,
            assignment_repair_workers=1,
            seed=task["seed"],
        )
        res = IBSCABC(inst, cfg).run()
        dt = time.perf_counter() - t0
        m = res.schedule.metrics
        d = res.diagnostics
        return {
            "task_id": task["task_id"],
            "suite": task["suite"],
            "scale": f"J{inst.job_count}",
            "jobs": inst.job_count,
            "instance": inst.name,
            "variant": variant,
            "seed": task["seed"],
            "time_limit_seconds": task["time_limit_seconds"],
            "objective": int(res.schedule.objective),
            "objective_before_strategic_idle": int(res.schedule.objective),
            "strategic_idle_gain": 0,
            "tis": float(m.average_time_in_system),
            "makespan": int(m.makespan),
            "waiting_stage1": float(m.waiting_stage1),
            "waiting_stage2": float(m.waiting_stage2),
            "evaluations": int(res.evaluations),
            "iterations": int(res.iterations),
            "wall_seconds": float(dt),
            "cpu_seconds": float(d["cpu_runtime_seconds"]),
            "bfc_calls": int(d["role_calls"]["formation"]),
            "bsc_calls": int(d["role_calls"]["sequencing"]),
            "bfc_imp": int(d["role_improvements"]["formation"]),
            "bsc_imp": int(d["role_improvements"]["sequencing"]),
            "intens_evals": int(d["intensification_evaluations"]),
            "intens_gain": int(d["intensification_objective_gain"]),
            "cs_triggered": bool(d["intensification_cross_stage_triggered"]),
            "cs_evals": int(d["intensification_cross_stage_evaluations"]),
            "cs_gain": int(d["intensification_cross_stage_gain"]),
            "cp_gain": int(d["assignment_repair_objective_gain"]),
            "cp_wall_seconds": float(d["assignment_repair_runtime_seconds"]),
            "cp_solver_seconds": float(d["assignment_repair_solver_runtime_seconds"]),
            "adap_gain": int(d["adaptive_seed_best_gain"]),
            "adap_injected": bool(d["adaptive_seed_injected"]),
            "stage2_dispatch": str(d["stage2_dispatch_best_response"]),
            "move_diag_match_calls": 0,
            "move_diag_match_imps": 0,
            "move_diag_match_gain": 0,
            "move_diag_other_calls": 0,
            "move_diag_other_imps": 0,
            "move_diag_other_gain": 0,
            "feasible": True,
        }

    flags = ALL_V2_SPECS[variant]
    cfg = SearchConfig(
        max_evaluations=None,
        time_limit_seconds=task["time_limit_seconds"],
        assignment_repair_enabled=flags.assignment_repair_enabled,
        assignment_repair_workers=1,
        seed=task["seed"],
    )
    res = IBSCABCV2(inst, cfg, flags).run()
    dt = time.perf_counter() - t0
    m = res.schedule.metrics
    d = res.diagnostics
    return {
        "task_id": task["task_id"],
        "suite": task["suite"],
        "scale": f"J{inst.job_count}",
        "jobs": inst.job_count,
        "instance": inst.name,
        "variant": variant,
        "seed": task["seed"],
        "time_limit_seconds": task["time_limit_seconds"],
        "initial_best_objective": int(d["initial_best_objective"]),
        "objective": int(res.schedule.objective),
        "objective_before_strategic_idle": int(d["objective_before_strategic_idle"]),
        "strategic_idle_gain": int(d["strategic_idle_gain"]),
        "tis": float(m.average_time_in_system),
        "makespan": int(m.makespan),
        "waiting_stage1": float(m.waiting_stage1),
        "waiting_stage2": float(m.waiting_stage2),
        "evaluations": int(res.evaluations),
        "iterations": int(res.iterations),
        "wall_seconds": float(dt),
        "cpu_seconds": float(d["cpu_runtime_seconds"]),
        "bfc_calls": int(d["role_calls"]["formation"]),
        "bsc_calls": int(d["role_calls"]["sequencing"]),
        "bfc_imp": int(d["role_improvements"]["formation"]),
        "bsc_imp": int(d["role_improvements"]["sequencing"]),
        "bfc_gain": int(d["role_gains"]["formation"]),
        "bsc_gain": int(d["role_gains"]["sequencing"]),
        "scout_archive_restarts": int(d["scout_archive_restarts"]),
        "scout_random_restarts": int(d["scout_random_restarts"]),
        "archive_recomb_calls": int(d.get("archive_recomb_calls", 0)),
        "archive_recomb_imps": int(d.get("archive_recomb_imps", 0)),
        "anytime_curve": d.get("anytime_curve", []),
        "intens_evals": int(d["intensification_evaluations"]),
        "intens_gain": int(d["intensification_objective_gain"]),
        "cs_triggered": bool(d["intensification_cs_triggered"]),
        "cs_evals": int(d["intensification_cs_evals"]),
        "cs_gain": int(d["intensification_cs_gain"]),
        "cp_gain": int(d["assignment_repair_objective_gain"]),
        "cp_wall_seconds": float(d["assignment_repair_runtime_seconds"]),
        "cp_solver_seconds": float(d["assignment_repair_solver_runtime_seconds"]),
        "adap_gain": int(d["adaptive_seed_best_gain"]),
        "adap_injected": bool(d["adaptive_seed_injected"]),
        "stage2_dispatch": str(d["stage2_dispatch_best_response"]),
        "move_diag_match_calls": int(d["move_diag_match_calls"]),
        "move_diag_match_imps": int(d["move_diag_match_imps"]),
        "move_diag_match_gain": int(d["move_diag_match_gain"]),
        "move_diag_other_calls": int(d["move_diag_other_calls"]),
        "move_diag_other_imps": int(d["move_diag_other_imps"]),
        "move_diag_other_gain": int(d["move_diag_other_gain"]),
        "feasible": True,
    }


def _instance_paths(jobs: int, data_root: Path = DEFAULT_DATA_ROOT) -> list[Path]:
    if jobs == 25:
        return sorted((data_root / "Instances 25").glob("*.txt"))
    return sorted((data_root / "Instances100-1000" / f"J_{jobs}").glob("*.txt"))


def _load_done(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["task_id"])
                except Exception:
                    pass
    return done


def run_suite(
    suite: str,
    scales: list[int],
    seeds: list[int],
    budgets: dict[int, float],
    variants: list[str],
    out_dir: Path,
    jsonl_name: str,
    workers: int,
    max_instances: int | None = None,
    data_root: Path | None = None,
    repo_root: Path | None = None,
    recycle_tasks_per_worker: int = 8,
) -> Path:
    if repo_root is not None:
        bootstrap_sys_path(repo_root)
    resolved_data_root = resolve_data_root(data_root, repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / jsonl_name
    tasks = []
    for jobs in scales:
        paths = _instance_paths(jobs, data_root=resolved_data_root)
        if not paths:
            raise FileNotFoundError(
                f"No benchmark instance files found for J{jobs} under {resolved_data_root}"
            )
        if max_instances is not None:
            paths = paths[:max_instances]
        tlim = budgets[jobs]
        for v in variants:
            if v == "wo_Alignment" and jobs < 250:
                continue
            if v == "wo_CPSAT" and jobs > 600:
                continue
            for p in paths:
                for sd in seeds:
                    tid = f"{suite}__J{jobs}__{p.stem}__{v}__s{sd:03d}"
                    tasks.append(
                        {
                            "task_id": tid,
                            "suite": suite,
                            "jobs": jobs,
                            "instance_path": str(p),
                            "variant": v,
                            "seed": sd,
                            "time_limit_seconds": tlim,
                            "repo_root": str(repo_root) if repo_root is not None else None,
                        }
                    )
    done = _load_done(jsonl_path)
    pending = [t for t in tasks if t["task_id"] not in done]
    print(f"[{suite}] total={len(tasks)} done={len(done)} pending={len(pending)} workers={workers}", flush=True)
    if not pending:
        return jsonl_path
    t0 = time.perf_counter()
    done_cnt = 0
    gen_limit = max(workers, workers * max(1, recycle_tasks_per_worker))
    with jsonl_path.open("a", encoding="utf-8") as fout:
        for offset in range(0, len(pending), gen_limit):
            batch = pending[offset : offset + gen_limit]
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_task, t) for t in batch]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_cnt += 1
                    if done_cnt % 25 == 0 or done_cnt == len(pending):
                        el = time.perf_counter() - t0
                        eta = (len(pending) - done_cnt) / max(done_cnt / max(el, 1e-6), 1e-6)
                        print(
                            f"  [{suite}] {done_cnt}/{len(pending)} ({100*done_cnt/len(pending):.1f}%) "
                            f"elapsed={el:.1f}s eta={eta:.1f}s",
                            flush=True,
                        )
    return jsonl_path


def print_summary(jsonl_path: Path, base_variant: str) -> None:
    rows = [json.loads(l) for l in jsonl_path.open(encoding="utf-8") if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[(r["scale"], r["instance"], r["variant"])].append(r)
    scales = sorted({r["scale"] for r in rows}, key=lambda s: int(s[1:]))
    print(f"\n================ SUMMARY: {jsonl_path.name} (n={len(rows)}) ================")
    for sc in scales:
        insts = sorted({k[1] for k in by if k[0] == sc and k[2] == base_variant})
        if not insts:
            continue
        vars_in = sorted({k[2] for k in by if k[0] == sc})
        b_vals = [statistics.fmean(x["objective"] for x in by[(sc, i, base_variant)]) for i in insts]
        b_mean = statistics.fmean(b_vals)
        print(f"\n--- {sc} (instances={len(insts)}, base={base_variant}, base_mean={b_mean:.2f}) ---")
        for v in vars_in:
            v_vals = [statistics.fmean(x["objective"] for x in by[(sc, i, v)]) for i in insts]
            v_mean = statistics.fmean(v_vals)
            deg = 100.0 * (v_mean - b_mean) / b_mean
            iw = sum(1 for bv, vv in zip(b_vals, v_vals) if vv > bv)
            it = sum(1 for bv, vv in zip(b_vals, v_vals) if vv == bv)
            il = sum(1 for bv, vv in zip(b_vals, v_vals) if vv < bv)
            sw = st = sl = 0
            for i in insts:
                bm = {x["seed"]: x["objective"] for x in by[(sc, i, base_variant)]}
                vm = {x["seed"]: x["objective"] for x in by[(sc, i, v)]}
                for sd in sorted(bm):
                    if vm[sd] > bm[sd]:
                        sw += 1
                    elif vm[sd] == bm[sd]:
                        st += 1
                    else:
                        sl += 1
            rs_v = [x for i in insts for x in by[(sc, i, v)]]
            evs = statistics.fmean(x["evaluations"] for x in rs_v)
            its = statistics.fmean(x["iterations"] for x in rs_v)
            bsc_i = statistics.fmean(x["bsc_imp"] for x in rs_v)
            bfc_i = statistics.fmean(x["bfc_imp"] for x in rs_v)
            cs_g = statistics.fmean(x["cs_gain"] for x in rs_v)
            print(
                f"  {v:24s} | mean={v_mean:10.2f} | deg={deg:+7.3f}% | "
                f"inst W/T/L={iw}/{it}/{il} | pair={sw}/{st}/{sl} | "
                f"evals={evs:6.0f} iters={its:4.1f} bfc_imp={bfc_i:5.1f} bsc_imp={bsc_i:5.1f} cs_g={cs_g:6.1f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["full", "core"], required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=[100, 250, 500, 1000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    parser.add_argument("--budgets", type=str, default="25:3,100:10,250:15,500:25,1000:40")
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--max-instances", type=int, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--jsonl-name", type=str, default=None)
    args = parser.parse_args()

    budgets = {int(k): float(v) for k, v in (item.split(":") for item in args.budgets.split(","))}
    out_dir = Path(args.out).expanduser().resolve()
    repo_root = Path(args.repo_root).expanduser().resolve() if args.repo_root else None
    data_root = resolve_data_root(args.data_root, repo_root)
    variants = args.variants or (
        list(V2_FULL_SPECS.keys()) if args.suite == "full" else list(V2_CORE_SPECS.keys())
    )
    jname = args.jsonl_name or f"v2_{args.suite}.jsonl"
    p = run_suite(
        args.suite,
        args.scales,
        args.seeds,
        budgets,
        variants,
        out_dir,
        jname,
        args.workers,
        max_instances=args.max_instances,
        data_root=data_root,
        repo_root=repo_root,
    )
    base = "Full" if args.suite == "full" else "Core_BA_Dual"
    print_summary(p, base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
