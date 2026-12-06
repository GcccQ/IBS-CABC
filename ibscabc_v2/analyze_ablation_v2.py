"""Publication-grade statistical analysis and figure generator for IBS-CABC v2 ablation study.

Produces:
- table_core_ablation.csv (Core 2x3 factorial + archive + random-role paired tests)
- table_factorial_2x3_effects.csv (Main effects, simple effects, BA x Cooperation interaction)
- table_full_ablation.csv (Full-framework leave-one-out across J100-J1000 + v2 vs v1)
- table_cpsat_multiseed.csv (Multi-seed CP-SAT ablation with gain & runtime shares)
- table_strategic_idle_exact.csv (Exact zero-jitter paired check of strategic waiting)
- table_bottleneck_stage_validation.csv (R1-M4 diagnosed bottleneck stage vs non-bottleneck stage)
- High-DPI figures in <out>/figures/
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, wilcoxon

BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260831


def holm_adjust(p_values: list[float]) -> list[float]:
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


def rank_biserial(diffs: np.ndarray) -> float:
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz), method="average")
    pos = float(ranks[nz > 0.0].sum())
    neg = float(ranks[nz < 0.0].sum())
    return (pos - neg) / (pos + neg)


def bootstrap_ci(values: np.ndarray, stat_fn, rng: np.random.Generator) -> tuple[float, float]:
    n = len(values)
    idx = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    stats = stat_fn(values[idx], axis=1)
    lo, hi = np.quantile(stats, (0.025, 0.975))
    return float(lo), float(hi)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    seen: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seen[row["task_id"]] = row
    return list(seen.values())


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def paired_summary(
    rows: list[dict],
    base_variant: str,
    compare_variants: list[str],
    scales: list[str],
    csv_out: Path,
) -> list[dict]:
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["scale"], r["instance"], r["variant"])].append(r)

    summary_rows: list[dict] = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    for scale in scales:
        insts = sorted({k[1] for k in by_key if k[0] == scale and k[2] == base_variant})
        if not insts:
            continue
        raw_ps = []
        scale_rows = []
        for var in compare_variants:
            paired_insts = [i for i in insts if (scale, i, var) in by_key]
            if not paired_insts:
                continue
            base_means, var_means, var_within_sds = [], [], []
            evals_var, iters_var, wall_var, cpu_var = [], [], [], []
            pair_w = pair_t = pair_l = 0
            for inst in paired_insts:
                b_list = by_key[(scale, inst, base_variant)]
                v_list = by_key[(scale, inst, var)]
                b_vals = [x["objective"] for x in b_list]
                v_vals = [x["objective"] for x in v_list]
                base_means.append(statistics.fmean(b_vals))
                var_means.append(statistics.fmean(v_vals))
                if len(v_vals) > 1:
                    var_within_sds.append(statistics.stdev(v_vals))
                b_by_s = {x["seed"]: x["objective"] for x in b_list}
                v_by_s = {x["seed"]: x["objective"] for x in v_list}
                for sd in sorted(set(b_by_s) & set(v_by_s)):
                    if v_by_s[sd] > b_by_s[sd]:
                        pair_w += 1
                    elif v_by_s[sd] == b_by_s[sd]:
                        pair_t += 1
                    else:
                        pair_l += 1
                evals_var.extend(x["evaluations"] for x in v_list)
                iters_var.extend(x["iterations"] for x in v_list)
                wall_var.extend(x["wall_seconds"] for x in v_list)
                cpu_var.extend(x["cpu_seconds"] for x in v_list)

            b_arr = np.asarray(base_means, dtype=float)
            v_arr = np.asarray(var_means, dtype=float)
            diffs = v_arr - b_arr
            rel_deg = 100.0 * diffs / b_arr
            mean_deg_ratio = 100.0 * (v_arr.mean() - b_arr.mean()) / b_arr.mean()
            med_deg = float(np.median(rel_deg))
            med_lo, med_hi = bootstrap_ci(rel_deg, np.median, rng)
            mean_lo, mean_hi = bootstrap_ci(rel_deg, np.mean, rng)

            nz = diffs[diffs != 0.0]
            pv = float(wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue) if len(nz) else 1.0
            rb = rank_biserial(diffs)
            w, t, l = int((diffs > 0).sum()), int((diffs == 0).sum()), int((diffs < 0).sum())
            seeds_per_inst = len(by_key[(scale, paired_insts[0], var)])

            raw_ps.append(pv)
            scale_rows.append(
                {
                    "scale": scale,
                    "base_variant": base_variant,
                    "variant": var,
                    "instances": len(paired_insts),
                    "seeds_per_instance": seeds_per_inst,
                    "base_mean_tc": round(float(b_arr.mean()), 2),
                    "variant_mean_tc": round(float(v_arr.mean()), 2),
                    "variant_inter_inst_sd": round(float(v_arr.std(ddof=1)) if len(v_arr) > 1 else 0.0, 2),
                    "variant_within_seed_sd": round(statistics.fmean(var_within_sds) if var_within_sds else 0.0, 2),
                    "mean_degradation_pct": round(float(mean_deg_ratio), 4),
                    "mean_inst_deg_pct": round(float(rel_deg.mean()), 4),
                    "mean_deg_ci_low": round(mean_lo, 4),
                    "mean_deg_ci_high": round(mean_hi, 4),
                    "median_deg_pct": round(med_deg, 4),
                    "median_deg_ci_low": round(med_lo, 4),
                    "median_deg_ci_high": round(med_hi, 4),
                    "wilcoxon_p": pv,
                    "holm_p": 0.0,
                    "rank_biserial": round(rb, 4),
                    "inst_W_T_L": f"{w}/{t}/{l}",
                    "seedpair_W_T_L": f"{pair_w}/{pair_t}/{pair_l}",
                    "avg_evals": round(statistics.fmean(evals_var), 1),
                    "avg_iters": round(statistics.fmean(iters_var), 1),
                    "avg_wall_s": round(statistics.fmean(wall_var), 2),
                    "avg_cpu_s": round(statistics.fmean(cpu_var), 2),
                }
            )
        for row, hp in zip(scale_rows, holm_adjust(raw_ps)):
            row["holm_p"] = hp
        summary_rows.extend(scale_rows)

    write_csv(csv_out, summary_rows)
    return summary_rows


def factorial_2x3_analysis(rows: list[dict], scales: list[str], csv_out: Path) -> list[dict]:
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["scale"], r["instance"], r["variant"])].append(r["objective"])
    rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
    out_rows = []
    req = (
        "Core_BA_Dual",
        "Core_NoBA_Dual",
        "Core_BA_BFC",
        "Core_NoBA_BFC",
        "Core_BA_BSC",
        "Core_NoBA_BSC",
    )
    for scale in scales:
        insts = sorted({k[1] for k in by_key if k[0] == scale and all((scale, k[1], v) in by_key for v in req)})
        if not insts:
            continue
        cells = {v: np.asarray([statistics.fmean(by_key[(scale, i, v)]) for i in insts], dtype=float) for v in req}
        ref = cells["Core_BA_Dual"]

        ba_dual = 100.0 * (cells["Core_NoBA_Dual"] - cells["Core_BA_Dual"]) / ref
        ba_bfc = 100.0 * (cells["Core_NoBA_BFC"] - cells["Core_BA_BFC"]) / ref
        ba_bsc = 100.0 * (cells["Core_NoBA_BSC"] - cells["Core_BA_BSC"]) / ref
        ba_main = (ba_dual + ba_bfc + ba_bsc) / 3.0

        dual_vs_bfc_ba = 100.0 * (cells["Core_BA_BFC"] - cells["Core_BA_Dual"]) / ref
        dual_vs_bfc_noba = 100.0 * (cells["Core_NoBA_BFC"] - cells["Core_NoBA_Dual"]) / ref
        dual_vs_bsc_ba = 100.0 * (cells["Core_BA_BSC"] - cells["Core_BA_Dual"]) / ref
        dual_vs_bsc_noba = 100.0 * (cells["Core_NoBA_BSC"] - cells["Core_NoBA_Dual"]) / ref

        inter_dual_vs_bsc = ba_dual - ba_bsc
        inter_dual_vs_bfc = ba_dual - ba_bfc

        for name, arr in [
            ("BA_simple_effect_under_Dual", ba_dual),
            ("BA_simple_effect_under_BFC", ba_bfc),
            ("BA_simple_effect_under_BSC", ba_bsc),
            ("BA_marginal_main_effect", ba_main),
            ("Dual_vs_BFC_under_BA_On", dual_vs_bfc_ba),
            ("Dual_vs_BFC_under_BA_Off", dual_vs_bfc_noba),
            ("Dual_vs_BSC_under_BA_On", dual_vs_bsc_ba),
            ("Dual_vs_BSC_under_BA_Off", dual_vs_bsc_noba),
            ("Interaction_BA_x_(Dual-BSC)", inter_dual_vs_bsc),
            ("Interaction_BA_x_(Dual-BFC)", inter_dual_vs_bfc),
        ]:
            lo, hi = bootstrap_ci(arr, np.mean, rng)
            nz = arr[arr != 0.0]
            pv = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
            out_rows.append(
                {
                    "scale": scale,
                    "instances": len(insts),
                    "effect": name,
                    "mean_pct": round(float(arr.mean()), 4),
                    "ci95_low_pct": round(lo, 4),
                    "ci95_high_pct": round(hi, 4),
                    "median_pct": round(float(np.median(arr)), 4),
                    "wilcoxon_p": pv,
                    "pos_zero_neg": f"{int((arr > 0).sum())}/{int((arr == 0).sum())}/{int((arr < 0).sum())}",
                }
            )
    write_csv(csv_out, out_rows)
    return out_rows


def bottleneck_stage_summary(rows: list[dict], csv_out: Path) -> list[dict]:
    by_sv = defaultdict(list)
    for r in rows:
        if r.get("move_diag_match_calls", 0) + r.get("move_diag_other_calls", 0) > 0:
            by_sv[(r["suite"], r["scale"], r["variant"])].append(r)
    out = []
    for (suite, scale, var), rs in sorted(by_sv.items()):
        mc = sum(r["move_diag_match_calls"] for r in rs)
        mi = sum(r["move_diag_match_imps"] for r in rs)
        mg = sum(r["move_diag_match_gain"] for r in rs)
        oc = sum(r["move_diag_other_calls"] for r in rs)
        oi = sum(r["move_diag_other_imps"] for r in rs)
        og = sum(r["move_diag_other_gain"] for r in rs)
        out.append(
            {
                "suite": suite,
                "scale": scale,
                "variant": var,
                "runs": len(rs),
                "match_calls": mc,
                "match_imps": mi,
                "match_imp_rate_pct": round(100.0 * mi / max(1, mc), 3),
                "match_gain_per_call": round(mg / max(1, mc), 3),
                "other_calls": oc,
                "other_imps": oi,
                "other_imp_rate_pct": round(100.0 * oi / max(1, oc), 3),
                "other_gain_per_call": round(og / max(1, oc), 3),
                "gain_per_call_ratio": round((mg / max(1, mc)) / max(1e-9, og / max(1, oc)), 3),
                "match_gain_share_pct": round(100.0 * mg / max(1, mg + og), 2),
                "match_call_share_pct": round(100.0 * mc / max(1, mc + oc), 2),
            }
        )
    write_csv(csv_out, out)
    return out


def strategic_idle_summary(rows: list[dict], csv_out: Path) -> list[dict]:
    by_sc = defaultdict(list)
    for r in rows:
        if r["variant"] == "Full":
            by_sc[r["scale"]].append(r)
    out = []
    for sc in sorted(by_sc, key=lambda s: int(s[1:])):
        rs = by_sc[sc]
        act = [r for r in rs if r["strategic_idle_gain"] > 0]
        pcts = [100.0 * r["strategic_idle_gain"] / max(1, r["objective_before_strategic_idle"]) for r in rs]
        act_pcts = [100.0 * r["strategic_idle_gain"] / max(1, r["objective_before_strategic_idle"]) for r in act]
        out.append(
            {
                "scale": sc,
                "full_runs": len(rs),
                "activated_runs": len(act),
                "activation_rate_pct": round(100.0 * len(act) / max(1, len(rs)), 2),
                "mean_gain_tc_all": round(statistics.fmean(r["strategic_idle_gain"] for r in rs), 2),
                "mean_gain_pct_all": round(statistics.fmean(pcts), 4),
                "mean_gain_tc_activated": round(statistics.fmean(r["strategic_idle_gain"] for r in act), 2) if act else 0.0,
                "mean_gain_pct_activated": round(statistics.fmean(act_pcts), 4) if act else 0.0,
                "max_gain_tc": max(r["strategic_idle_gain"] for r in rs),
            }
        )
    write_csv(csv_out, out)
    return out


def cpsat_multiseed_summary(rows: list[dict], csv_out: Path) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        if r["variant"] in ("Full", "wo_CPSAT") and r["jobs"] <= 600:
            by[(r["scale"], r["instance"], r["variant"])].append(r)
    rng = np.random.default_rng(BOOTSTRAP_SEED + 2)
    out = []
    for sc in ("J100", "J250", "J500"):
        insts = sorted({k[1] for k in by if k[0] == sc and (sc, k[1], "Full") in by and (sc, k[1], "wo_CPSAT") in by})
        if not insts:
            continue
        f_means = np.asarray([statistics.fmean(x["objective"] for x in by[(sc, i, "Full")]) for i in insts])
        n_means = np.asarray([statistics.fmean(x["objective"] for x in by[(sc, i, "wo_CPSAT")]) for i in insts])
        # Improvement of Full over wo_CPSAT (matches paper Table B5 definition)
        rel_imp = 100.0 * (n_means - f_means) / n_means
        overall_imp = 100.0 * (n_means.mean() - f_means.mean()) / n_means.mean()
        idx = rng.integers(0, len(insts), size=(BOOTSTRAP_REPLICATES, len(insts)))
        boot_ratio = 100.0 * (n_means[idx].mean(axis=1) - f_means[idx].mean(axis=1)) / n_means[idx].mean(axis=1)
        lo, hi = np.quantile(boot_ratio, (0.025, 0.975))
        nz = (n_means - f_means)[(n_means - f_means) != 0.0]
        pv = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
        full_rs = [x for i in insts for x in by[(sc, i, "Full")]]
        solve_share = 100.0 * sum(x["cp_solver_seconds"] for x in full_rs) / max(1e-9, sum(x["wall_seconds"] for x in full_rs))
        mod_share = 100.0 * sum(x["cp_wall_seconds"] for x in full_rs) / max(1e-9, sum(x["wall_seconds"] for x in full_rs))
        out.append(
            {
                "scale": sc,
                "instances": len(insts),
                "seeds_per_instance": len(by[(sc, insts[0], "Full")]),
                "full_mean_tc": round(float(f_means.mean()), 2),
                "wo_cpsat_mean_tc": round(float(n_means.mean()), 2),
                "relative_improvement_pct": round(float(overall_imp), 4),
                "ci95_low_pct": round(float(lo), 4),
                "ci95_high_pct": round(float(hi), 4),
                "wilcoxon_p": pv,
                "inst_W_T_L": f"{int((n_means > f_means).sum())}/{int((n_means == f_means).sum())}/{int((n_means < f_means).sum())}",
                "solver_time_share_pct": round(solve_share, 3),
                "module_time_share_pct": round(mod_share, 3),
            }
        )
    write_csv(csv_out, out)
    return out


def plot_bars(summary: list[dict], scales: list[str], order: list[tuple[str, str]], title_suffix: str, xlabel: str, out_path: Path) -> None:
    present_scales = [s for s in scales if any(r["scale"] == s for r in summary)]
    if not present_scales:
        return
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    lookup = {(r["scale"], r["variant"]): r for r in summary}
    fig, axes = plt.subplots(1, len(present_scales), figsize=(4.6 * len(present_scales), 4.6))
    if len(present_scales) == 1:
        axes = [axes]
    palette = ["#2b5c8f", "#3a86ff", "#4c9a2a", "#d95f02", "#7b2cbf", "#e63946", "#577590", "#f4a261", "#2a9d8f"]
    for ax, sc in zip(axes, present_scales):
        items = [(v, lbl) for v, lbl in order if (sc, v) in lookup]
        ys = np.arange(len(items))
        vals = [lookup[(sc, v)]["mean_inst_deg_pct"] for v, _ in items]
        lo = [max(0.0, lookup[(sc, v)]["mean_inst_deg_pct"] - lookup[(sc, v)]["mean_deg_ci_low"]) for v, _ in items]
        hi = [max(0.0, lookup[(sc, v)]["mean_deg_ci_high"] - lookup[(sc, v)]["mean_inst_deg_pct"]) for v, _ in items]
        cols = [palette[i % len(palette)] for i in range(len(items))]
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.barh(ys, vals, xerr=[lo, hi], color=cols, alpha=0.88, capsize=3, height=0.60)
        ax.set_yticks(ys)
        ax.set_yticklabels([lbl for _, lbl in items], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{sc} {title_suffix}", fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_anytime_curves(rows: list[dict], scales: list[str], variants: list[tuple[str, str]], out_path: Path) -> None:
    """Plot real wall-clock anytime convergence curves (% gap to instance best) with 95% CI bands."""
    with_curves = [r for r in rows if r.get("anytime_curve")]
    if not with_curves:
        return
    present_scales = [s for s in scales if any(r["scale"] == s for r in with_curves)]
    if not present_scales:
        return
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, len(present_scales), figsize=(4.8 * len(present_scales), 4.0))
    if len(present_scales) == 1:
        axes = [axes]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf"]

    for ax, sc in zip(axes, present_scales):
        sc_rows = [r for r in with_curves if r["scale"] == sc]
        t_max = max(float(r["time_limit_seconds"]) for r in sc_rows)
        grid = np.linspace(0.05 * t_max, t_max, 50)
        # Best terminal objective per instance across all variants for relative gap normalization
        inst_best: dict[str, float] = {}
        for r in sc_rows:
            inst = r["instance"]
            obj = float(r["objective"])
            if inst not in inst_best or obj < inst_best[inst]:
                inst_best[inst] = obj

        for idx, (var, label) in enumerate(variants):
            v_rows = [r for r in sc_rows if r["variant"] == var]
            if not v_rows:
                continue
            by_inst = defaultdict(list)
            for r in v_rows:
                curve = r["anytime_curve"]
                times = np.array([pt[0] for pt in curve], dtype=float)
                objs = np.array([pt[1] for pt in curve], dtype=float)
                # Step-function evaluation on common wall-clock grid
                pos = np.clip(np.searchsorted(times, grid, side="right") - 1, 0, len(objs) - 1)
                best_ref = inst_best[r["instance"]]
                gaps = 100.0 * (objs[pos] - best_ref) / max(1.0, best_ref)
                by_inst[r["instance"]].append(gaps)
            mat = np.array([np.mean(glist, axis=0) for glist in by_inst.values()])
            mean_curve = mat.mean(axis=0)
            se_curve = mat.std(axis=0, ddof=1) / np.sqrt(len(mat)) if len(mat) > 1 else np.zeros_like(mean_curve)
            c = colors[idx % len(colors)]
            lw = 2.2 if var in ("Full", "Core_BA_Dual") else 1.4
            ax.plot(grid, mean_curve, label=label, color=c, linewidth=lw)
            ax.fill_between(grid, np.maximum(0.0, mean_curve - 1.96 * se_curve), mean_curve + 1.96 * se_curve, color=c, alpha=0.12)

        ax.set_title(f"{sc} Anytime Convergence", fontsize=11, fontweight="bold")
        ax.set_xlabel("Elapsed Wall-Clock Time (s)", fontsize=9)
        ax.set_ylabel("Mean Gap to Best Found (%)", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=str, required=True)
    parser.add_argument("--core-file", type=str, default="v2_core.jsonl")
    parser.add_argument("--full-file", type=str, default="v2_full.jsonl")
    args = parser.parse_args()

    in_dir = Path(args.in_dir).resolve()
    fig_dir = in_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    core_rows = load_jsonl(in_dir / args.core_file)
    full_rows = load_jsonl(in_dir / args.full_file)
    print(f"Loaded: core={len(core_rows)} rows, full={len(full_rows)} rows")

    if core_rows:
        c_vars = [
            "Core_NoBA_Dual",
            "Core_BA_BFC",
            "Core_NoBA_BFC",
            "Core_BA_BSC",
            "Core_NoBA_BSC",
            "Core_BA_Dual_woArchive",
            "Core_BA_RandomRole",
        ]
        cs = paired_summary(core_rows, "Core_BA_Dual", c_vars, ["J25", "J100", "J250", "J500"], in_dir / "table_core_ablation.csv")
        factorial_2x3_analysis(core_rows, ["J25", "J100", "J250", "J500"], in_dir / "table_factorial_2x3_effects.csv")
        plot_bars(
            cs,
            ["J25", "J100", "J250", "J500"],
            [
                ("Core_NoBA_Dual", "w/o Bottleneck (Dual)"),
                ("Core_BA_BFC", "BFC-only (BA=On)"),
                ("Core_NoBA_BFC", "BFC-only (BA=Off)"),
                ("Core_BA_BSC", "BSC-only (BA=On)"),
                ("Core_NoBA_BSC", "BSC-only (BA=Off)"),
                ("Core_BA_Dual_woArchive", "w/o Elite Archive"),
                ("Core_BA_RandomRole", "Random Role"),
            ],
            "(Core 2x3 Factorial)",
            "TC Degradation vs. Core BA+Dual (%)",
            fig_dir / "fig_core_2x3_factorial.png",
        )

    if full_rows:
        # Pure paper ablation table (excludes V1_Original_Full so Holm correction applies
        # strictly to true architectural component ablations).
        f_vars = [
            "wo_Bottleneck",
            "BFC_only",
            "BSC_only",
            "Random_Role",
            "wo_Archive",
            "wo_Intensification",
            "wo_Alignment",
            "wo_AdaptiveSeed",
            "wo_StrategicIdle",
            "wo_CPSAT",
        ]
        fs = paired_summary(full_rows, "Full", f_vars, ["J100", "J250", "J500", "J1000"], in_dir / "table_full_ablation.csv")
        # Separate v2.5 vs. V1_Original_Full revision comparison table (for Response Letter)
        paired_summary(full_rows, "Full", ["V1_Original_Full"], ["J100", "J250", "J500", "J1000"], in_dir / "table_v2_vs_v1.csv")
        strategic_idle_summary(full_rows, in_dir / "table_strategic_idle_exact.csv")
        cpsat_multiseed_summary(full_rows, in_dir / "table_cpsat_multiseed.csv")
        plot_bars(
            fs,
            ["J100", "J250", "J500", "J1000"],
            [
                ("wo_AdaptiveSeed", "w/o Adaptive Seed"),
                ("wo_Intensification", "w/o Intensification"),
                ("wo_CPSAT", "w/o CP-SAT Repair"),
                ("wo_Bottleneck", "w/o Bottleneck Routing"),
                ("wo_Archive", "w/o Elite Archive"),
                ("BFC_only", "BFC-only"),
                ("BSC_only", "BSC-only"),
                ("Random_Role", "Random Role"),
                ("wo_Alignment", "w/o Cross-Stage Align"),
            ],
            "(Full IBS-CABC)",
            "TC Degradation vs. Full IBS-CABC (%)",
            fig_dir / "fig_full_component_ablation.png",
        )

        plot_anytime_curves(
            full_rows,
            ["J100", "J250", "J500", "J1000"],
            [
                ("Full", "Full IBS-CABC"),
                ("wo_Bottleneck", "w/o Bottleneck"),
                ("wo_Archive", "w/o Archive"),
                ("BFC_only", "BFC-only"),
                ("BSC_only", "BSC-only"),
                ("wo_Intensification", "w/o Intensification"),
                ("wo_CPSAT", "w/o CP-SAT"),
            ],
            fig_dir / "fig_anytime_full.png",
        )

    bottleneck_stage_summary(core_rows + full_rows, in_dir / "table_bottleneck_stage_validation.csv")
    print(f"Saved all tables & figures to {in_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
