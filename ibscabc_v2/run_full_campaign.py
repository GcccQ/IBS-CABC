"""One-command full-scale resumable ablation campaign launcher for IBS-CABC v2.

Usage examples:
  # Fast full-100-instance campaign (~3.5h on 8 cores, ~50 min on 32 cores; 4,800 runs)
  python run_full_campaign.py --profile fast-full --workers 8 --out ./campaign_fast_full

  # Standard ESWA revision campaign (~12h on 32 cores; 9,200 runs)
  python run_full_campaign.py --profile standard --workers 32 --out ./campaign_standard

  # Paper official time budgets (90s / 536.25s / 1800s / 1800s; for multi-node/32+ core server)
  python run_full_campaign.py --profile paper-official --workers 32 --out ./campaign_official

  # Run only a single stage (resumable anytime after interruption)
  python run_full_campaign.py --profile standard --stage core --workers 8 --out ./campaign_standard
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from path_utils import bootstrap_sys_path, resolve_data_root  # noqa: E402

bootstrap_sys_path()

from run_ablation_v2 import (  # noqa: E402
    V2_CORE_SPECS,
    print_summary,
    run_suite,
)

CORE_VARIANTS = list(V2_CORE_SPECS.keys())

FULL_VARIANTS_ALL = [
    "V1_Original_Full",
    "Full",
    "wo_Bottleneck",
    "BFC_only",
    "BSC_only",
    "Random_Role",
    "wo_Archive",
    "wo_Intensification",
    "wo_Alignment",
    "wo_AdaptiveSeed",
    "wo_CPSAT",
]

PROFILES: dict[str, list[dict]] = {
    "fast-full": [
        {"stage": "core_j25", "suite": "core", "scales": [25], "seeds": [101, 102, 103, 104, 105], "budgets": {25: 2.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "core_j100", "suite": "core", "scales": [100], "seeds": [101, 102, 103, 104, 105], "budgets": {100: 8.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "core_j250", "suite": "core", "scales": [250], "seeds": [101, 102, 103], "budgets": {250: 12.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "full_j100", "suite": "full", "scales": [100], "seeds": [101, 102, 103, 104, 105], "budgets": {100: 15.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j250", "suite": "full", "scales": [250], "seeds": [101, 102, 103], "budgets": {250: 25.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j500", "suite": "full", "scales": [500], "seeds": [101, 102, 103], "budgets": {500: 45.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j1000", "suite": "full", "scales": [1000], "seeds": [101, 102], "budgets": {1000: 60.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
    ],
    "standard": [
        {"stage": "core_j25", "suite": "core", "scales": [25], "seeds": list(range(101, 111)), "budgets": {25: 3.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "core_j100", "suite": "core", "scales": [100], "seeds": list(range(101, 111)), "budgets": {100: 10.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "core_j250", "suite": "core", "scales": [250], "seeds": list(range(101, 106)), "budgets": {250: 20.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "core_j500", "suite": "core", "scales": [500], "seeds": list(range(101, 104)), "budgets": {500: 35.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "full_j100", "suite": "full", "scales": [100], "seeds": list(range(101, 111)), "budgets": {100: 30.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j250", "suite": "full", "scales": [250], "seeds": list(range(101, 106)), "budgets": {250: 60.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j500", "suite": "full", "scales": [500], "seeds": list(range(101, 106)), "budgets": {500: 120.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j1000", "suite": "full", "scales": [1000], "seeds": list(range(101, 106)), "budgets": {1000: 180.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
    ],
    "paper-official": [
        {"stage": "core_j25", "suite": "core", "scales": [25], "seeds": list(range(101, 111)), "budgets": {25: 6.5625}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "core_j100", "suite": "core", "scales": [100], "seeds": list(range(101, 111)), "budgets": {100: 90.0}, "variants": CORE_VARIANTS, "jsonl": "v2_core.jsonl"},
        {"stage": "full_j100", "suite": "full", "scales": [100], "seeds": list(range(101, 111)), "budgets": {100: 90.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j250", "suite": "full", "scales": [250], "seeds": list(range(101, 106)), "budgets": {250: 536.25}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j500", "suite": "full", "scales": [500], "seeds": list(range(101, 106)), "budgets": {500: 1800.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
        {"stage": "full_j1000", "suite": "full", "scales": [1000], "seeds": list(range(101, 106)), "budgets": {1000: 1800.0}, "variants": FULL_VARIANTS_ALL, "jsonl": "v2_full.jsonl"},
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full-scale resumable IBS-CABC v2.5 ablation study.")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="standard")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        help="all, core, full, or specific stage name (e.g. core_j25, full_j500)",
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--exclude-v1", action="store_true", help="Skip V1_Original_Full head-to-head variant")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    repo_root = Path(args.repo_root).expanduser().resolve() if args.repo_root else None
    if repo_root is not None:
        bootstrap_sys_path(repo_root)
    data_root = resolve_data_root(args.data_root, repo_root)
    steps = PROFILES[args.profile]
    selected = [
        s
        for s in steps
        if args.stage == "all"
        or (args.stage == "core" and s["suite"] == "core")
        or (args.stage == "full" and s["suite"] == "full")
        or args.stage == s["stage"]
    ]
    if not selected:
        raise ValueError(f"No stages matched --stage={args.stage}")

    total_runs = 0
    total_ws = 0.0
    print(f"=== Campaign Profile: {args.profile} | Stage: {args.stage} | Workers: {args.workers} ===")
    print(f"    data_root={data_root}")
    for s in selected:
        jobs = s["scales"][0]
        raw_vars = [v for v in s["variants"] if not (args.exclude_v1 and v == "V1_Original_Full")]
        applicable_vars = [
            v
            for v in raw_vars
            if not (v == "wo_Alignment" and jobs < 250)
            and not (v == "wo_CPSAT" and jobs > 600)
        ]
        n_runs = 20 * len(s["seeds"]) * len(applicable_vars)
        ws = n_runs * s["budgets"][jobs]
        total_runs += n_runs
        total_ws += ws
        print(
            f"  {s['stage']:12s} | J{jobs:<4d} | 20 inst x {len(s['seeds']):2d} seeds x "
            f"{len(applicable_vars):2d} variants = {n_runs:4d} runs @ {s['budgets'][jobs]}s "
            f"(~{ws / max(1, args.workers) / 60:.1f} min)"
        )
    print(f"TOTAL: {total_runs} runs | Estimated wall time on {args.workers} workers: ~{total_ws / max(1, args.workers) / 3600:.2f} hours\n")

    if args.dry_run:
        return 0

    for s in selected:
        raw_vars = [v for v in s["variants"] if not (args.exclude_v1 and v == "V1_Original_Full")]
        p = run_suite(
            suite=s["suite"],
            scales=s["scales"],
            seeds=s["seeds"],
            budgets=s["budgets"],
            variants=raw_vars,
            out_dir=out_dir,
            jsonl_name=s["jsonl"],
            workers=args.workers,
            data_root=data_root,
            repo_root=repo_root,
        )
        print_summary(p, "Full" if s["suite"] == "full" else "Core_BA_Dual")

    if not args.skip_analysis:
        subprocess.run(
            [sys.executable, str(THIS_DIR / "analyze_ablation_v2.py"), "--in-dir", str(out_dir)],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
