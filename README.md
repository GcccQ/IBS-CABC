# IBS-CABC: Bottleneck-Aware Dual-Neighborhood Cooperative Artificial Bee Colony for Two-Stage Parallel-Batch Scheduling

Official source code, baseline implementations, validation utilities, and complete experimental records (**21,411** single-thread-per-task runs) for the paper:

> **An improved artificial bee colony algorithm with bottleneck-aware dual-neighborhood cooperation for two-stage parallel-batch scheduling**

For Chinese documentation, see [README_zh.md](README_zh.md).

---

## 1. Overview

Cleaning-disinfection (Stage 1) and sterilization (Stage 2) in hospital central sterile supply departments (CSSDs) form a two-stage hybrid flow shop with parallel-batch processing machines (`p-batch`), incompatible job families, dynamic release dates, and stage-dependent machine capacities ($F2H \mid p\text{-batch, incompatible, } r_j \mid TC$).

**IBS-CABC** directly optimizes the complete two-stage batch structure $X = (\Pi_1, G_1, \Sigma_1, \Pi_2, G_2, \Sigma_2)$ to minimize total Stage-2 completion time ($TC = \sum_{j \in J} C_{j,2}$) through four integrated modules:
1. **Direct Two-Stage Representation & Hybrid Initialization** — 7-pair load-threshold seed portfolio ($\Delta$) combined with early-injected Stage-2 adaptive clustering seeds;
2. **Congestion- & Bottleneck-Guided Dual-Neighborhood ABC** — real-time congestion gating ($\delta_{\text{wait}}$) coordinating Batch-Formation Cooperative Search (**BFC**) and contention-aware Batch-Sequencing Cooperative Search (**BSC**) with downstream-coupled batch-multiplicity weights ($w^{\text{eff}}$), event-triggered BSC micro-polishing, discrete cross-source archive recombination ($X_i \oplus X_r$), online bottleneck soft routing ($\rho_{k^*} \in [0.50, 0.95]$), and bounded Laplace-smoothed operator memory ($f(s_o) \in [0.80, 1.20]$);
3. **Coupled Two-Stage Decoder & Quality-Diversity Elite Archive** — event-driven coupled two-stage decoding paired with an $M = 20$ diverse elite archive maintained via normalized structural distance $d(X, Y)$;
4. **Budget-Governed Hybrid Refinement & Output** — time-sliced critical-batch intensification (exact $O(n \cdot L_{\max})$ 1D dynamic-programming family repartitioning, straggler extraction/1-1 swap, and cross-stage synchronization alignment), size-restricted ($n \le 600$) family-decomposed OR-Tools CP-SAT slot repair, and restricted Stage-2 strategic-waiting evaluation, all audited for 100% physical feasibility.

---

## 2. Repository Structure

```text
IBS-CABC/
├── ibscabc_v2/                  # Main IBS-CABC solver, 32-core runners, ablation analyzer & figure builders
│   ├── ibscabc_v2.py            # Complete IBS-CABC algorithm & ablation switches
│   ├── bottleneck_v2.py         # Multi-attribute stage-pressure diagnosis & soft routing
│   ├── operators_v2.py          # BFC/BSC operators, coupled w^eff weights & archive recombination
│   ├── intensification_v2.py    # Time-sliced 1D DP repartitioning, straggler moves & stage alignment
│   ├── path_utils.py            # Cross-platform repository & dataset path discovery
│   ├── run_fixed_v2.py          # J100–J1000 fixed-scale benchmark runner & paired statistical tables
│   ├── run_ablation_v2.py       # Controlled factorial & leave-one-out ablation executor
│   ├── run_full_campaign.py     # Multi-scale ablation campaign orchestrator
│   ├── analyze_ablation_v2.py   # Nonparametric ablation tables & wall-clock anytime curve builder
│   ├── run_dbd_v2.py            # 91-day RealWorldInstances365 day-by-day (DBD) runner & tables
│   ├── run_all_server32.sh      # Master Linux 32-core single-thread-per-worker launcher
│   └── build_fig*.py            # Programmatic vector figure generators (Figs. 2–10)
├── outputs_clean32/             # Complete 21,411-run uncontended experimental records & summary CSVs
│   ├── fixed_j100_1000_all4_v25/# 8,000 fixed-scale runs (J100–J1000; IBS-CABC, ALNS, TS, Kraul-GA)
│   ├── ablation_standard_v25/   # 9,680 factorial & leave-one-out ablation runs + telemetry diagnostics
│   └── dbd_91days_all4_v25/     # 3,731 runs on the 91-day Real365 DBD proxy benchmark (22,927 jobs)
├── cssd-kg-edr/                 # Core problem entities, representation, coupled decoder, CP-SAT & audit
├── cssd-comparison-baselines/   # Direct-structure ALNS & Tabu Search (TS) baseline implementations
├── kraul-dbd-reproduction/      # Reproduction of Kraul-GA & FFCBSPT from Kraul (2025)
├── cssd-dbd-case-study/         # Day-by-day benchmark evaluation bridge & utilities
├── dataset/                     # Public CSSD benchmark instances (J25, J100–J1000, RealWorldInstances365)
└── tools/
    └── prepare_data.py          # Script to fetch and SHA-256 verify public benchmark archives
```

---

## 3. Mapping Between Paper Results and Archived Files (`outputs_clean32/`)

All **21,411** runs were executed under strict zero-oversubscription single-thread pinning (`workers = 32` on a 32-core AMD EPYC 9654 Linux server; `OMP/OPENBLAS/MKL/NUMEXPR = 1`, OR-Tools CP-SAT `num_search_workers = 1`; verified `CPU/Wall = 0.996–0.999`, 100% schedule-feasibility audit pass rate):

| Experiment Suite | Runs | Paper Tables / Figures | Archived Files in `outputs_clean32/` |
|---|---:|---|---|
| **Fixed-Scale Main Benchmark** (`J100, J250, J500, J1000`; 80 instances) | 8,000 | Tables 5–6, A1–A2, B1–B4; Figs. 5–6 | `fixed_j100_1000_all4_v25/all_repetitions_v2.csv`<br>`fixed_j100_1000_all4_v25/table4_7_summary_v2.csv`<br>`fixed_j100_1000_all4_v25/table8_paired_v2.csv`<br>`fixed_j100_1000_all4_v25/fixed_v2_results.jsonl` |
| **Core 2×3 Factorial & Full Leave-One-Out Ablation** (`J25–J1000`) | 9,680 | Tables 7–9; Figs. 7–9 | `ablation_standard_v25/table_core_ablation.csv`<br>`ablation_standard_v25/table_factorial_2x3_effects.csv`<br>`ablation_standard_v25/table_full_ablation.csv`<br>`ablation_standard_v25/table_bottleneck_stage_validation.csv`<br>`ablation_standard_v25/table_cpsat_multiseed.csv`<br>`ablation_standard_v25/table_strategic_idle_exact.csv`<br>`ablation_standard_v25/v2_core.jsonl` & `v2_full.jsonl` |
| **91-Day Day-by-Day (DBD) Proxy Benchmark** (`seeds 233–323`; 22,927 jobs) | 3,731 | Tables 10–11; Fig. 10 | `dbd_91days_all4_v25/table10_dbd_paper_v2.csv`<br>`dbd_91days_all4_v25/table10_dbd_by_seed_v2.csv`<br>`dbd_91days_all4_v25/table10_paired_reductions_v2.csv`<br>`dbd_91days_all4_v25/dbd_v2_results.jsonl` |

---

## 4. Environment Setup & Installation

Use 64-bit **Python 3.10 or 3.11**:

```bash
git clone https://github.com/GcccQ/IBS-CABC.git
cd IBS-CABC
python -m venv .venv
```

Activate the virtual environment (`source .venv/bin/activate` on Linux/macOS, or `.\.venv\Scripts\Activate.ps1` on Windows PowerShell) and install locked dependencies plus local packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt -c requirements-constraints.txt
python -m pip install -e ./cssd-kg-edr -e ./cssd-comparison-baselines -e ./cssd-dbd-case-study -e ./kraul-dbd-reproduction
```

*(Note: If `dataset/` is not yet populated or needs hash verification against the upstream archive, run `python tools/prepare_data.py`.)*

---

## 5. Quick Verification, Unit Tests & Smoke Runs

### 5.1 Run Unit Tests
```bash
python -m pytest -q cssd-kg-edr/tests cssd-comparison-baselines/tests cssd-dbd-case-study/tests kraul-dbd-reproduction/tests
```

### 5.2 Inspect Task Contracts (`--dry-run`, Zero Compute)
```bash
python ibscabc_v2/run_fixed_v2.py --dry-run --algorithms all --repo-root . --out reruns/check
python ibscabc_v2/run_dbd_v2.py --dry-run --algorithms all --repo-root . --out reruns/check
python ibscabc_v2/run_full_campaign.py --dry-run --exclude-v1 --repo-root . --out reruns/check
```

### 5.3 Fast End-to-End Smoke Test (`--smoke`, ~Seconds)
```bash
python ibscabc_v2/run_fixed_v2.py --smoke --algorithms all --workers 4 --repo-root . --out reruns/smoke_fixed
python ibscabc_v2/run_dbd_v2.py --smoke --algorithms all --workers 4 --repo-root . --out reruns/smoke_dbd
```

---

## 6. Reproducing the Full Experimental Campaign

All runners enforce single-thread execution per worker (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, CP-SAT `num_search_workers=1`) and support **atomic JSONL checkpointing with automatic resume**—re-running an interrupted command skips completed tasks automatically.

### Option A: Master Linux 32-Core Script
```bash
chmod +x ibscabc_v2/run_all_server32.sh

# Dry-run check across all stages
./ibscabc_v2/run_all_server32.sh --mode dry-run --workers 32 --repo-root . --out-root ./reproduced_outputs

# Full uncontended campaign (ablation + fixed-scale all 4 algorithms + 91-day DBD all algorithms)
nohup ./ibscabc_v2/run_all_server32.sh \
  --mode full-clean-32 \
  --exclude-v1 \
  --workers 32 \
  --repo-root . \
  --out-root ./reproduced_outputs > run_clean32.log 2>&1 &
```

### Option B: Running Each Suite Individually (Linux / Windows / macOS)
```bash
# 1. Fixed-scale main benchmark (J100–J1000, 8,000 runs)
python ibscabc_v2/run_fixed_v2.py --algorithms all --workers 32 --repo-root . --out reproduced_outputs/fixed_j100_1000

# 2. Controlled factorial & leave-one-out ablations + statistical analysis
python ibscabc_v2/run_full_campaign.py --profile standard --exclude-v1 --workers 32 --repo-root . --out reproduced_outputs/ablation

# 3. 91-day Real365 day-by-day proxy benchmark (3,731 runs)
python ibscabc_v2/run_dbd_v2.py --algorithms all --workers 32 --repo-root . --out reproduced_outputs/dbd_91days
```

To regenerate statistical summary tables directly from archived JSONL records without re-running optimization, pass `--analyze-only` to `run_fixed_v2.py` or `run_dbd_v2.py`, or run `ibscabc_v2/analyze_ablation_v2.py`.

---

## 7. Benchmark Attribution & License

- Public CSSD problem instances (`Instances 25`, `Instances100-1000`, `RealWorldInstances365`) and reference GA specification originate from:
  > Kraul, S. (2025). A two-stage hybrid flow-shop formulation for sterilization processes in hospitals. *Expert Systems with Applications*, 262, 125624. https://doi.org/10.1016/j.eswa.2024.125624
- Source code in this repository is released under the [MIT License](LICENSE); external benchmark inputs remain subject to their original terms as documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
