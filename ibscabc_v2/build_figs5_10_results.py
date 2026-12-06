"""Build Publication-Grade Vector Data Figures 5–10 for IBS-CABC (Elsevier/EJOR Style).
100% real data from G:\\article\\outputs\\outputs_v25_clean32\\ and RealWorldInstances365.
Zero mention of 'v2.5' or 'old v1' anywhere in titles, legends, or annotations!
Outputs: PDF, SVG, and 600-DPI PNG into G:\\article\\adlation study\\figures_paper_v25\\.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(r"G:\article\outputs\outputs_v25_clean32")
OUT_DIR = Path(r"G:\article\adlation study\figures_paper_v25")
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_PATH = Path(r"C:\Users\Optimistic_Gu\.gemini\antigravity\brain\483f8664-39bf-4b55-8ed0-22bcbc0c30e8\scratch\all_paper_metrics.json")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.75,
    "axes.axisbelow": True,
    "xtick.labelsize": 11.2,
    "ytick.labelsize": 11.2,
    "axes.labelsize": 12.0,
    "axes.titlesize": 12.6,
    "legend.fontsize": 10.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Unified Restrained Elsevier/EJOR Academic Palette
C_IBS = "#1B365D"      # Deep Slate Navy (IBS-CABC)
C_ALNS = "#C85A17"     # Warm Rust (ALNS)
C_TS = "#00796B"       # Academic Teal (TS)
C_KRAUL = "#B8860B"    # Muted Ochre-Gold (Kraul-GA)
C_FFCB = "#7A869A"     # Neutral Slate Gray (FFCBSPT)
C_PURPLE = "#6A3D9A"   # Muted Plum (accent / BSC / CP-SAT)
C_RED = "#B91C1C"      # Deep Crimson (highlight / wo_Archive)
C_BLUE_L = "#3B71A8"   # Steel Blue (accent)

METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=0.85, colors="#1E293B")


def save_fig(fig, name: str):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {name}.{{png,pdf,svg}}")


# ==============================================================================
# FIGURE 5: Fixed-Scale Main Benchmark Comparison (J100–J1000, 8,000 runs)
# (a) Paired TC Reduction (%) vs ALNS/TS/Kraul-GA with 95% CI & 20/0/0 badges
# (b) Gap to Relaxation Lower Bound GapLB (%) across 4 algorithms
# (c) Stage-1 & Stage-2 Waiting Decomposition + Mean TIS
# (d) Makespan C_max & Stage-2 Utilization U_2 across scales
# ==============================================================================
def build_fig5():
    df_pair = pd.read_csv(ROOT / "fixed_j100_1000_all4_v25" / "table8_paired_v2.csv")
    fsum = METRICS["fixed_summary"]
    scales = ["J100", "J250", "J500", "J1000"]
    x = np.arange(len(scales))

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), gridspec_kw={"hspace": 0.36, "wspace": 0.28})

    # (a) Mean TC reduction (%) vs 3 baselines with 95% CI
    ax = axes[0, 0]
    w = 0.25
    specs = [("ALNS", C_ALNS, -w), ("TS", C_TS, 0.0), ("Kraul-GA", C_KRAUL, w)]
    for base, col, dx in specs:
        means, lo, hi = [], [], []
        for sc in scales:
            row = df_pair[(df_pair["scope"] == sc) & (df_pair["baseline"] == base)].iloc[0]
            m = float(row["mean_reduction_pct"])
            means.append(m)
            lo.append(m - float(row["mean_ci95_low_pct"]))
            hi.append(float(row["mean_ci95_high_pct"]) - m)
        bars = ax.bar(x + dx, means, width=w * 0.90, color=col, alpha=0.90, edgecolor="white", lw=0.6,
                      label=f"vs. {base} (80/0/0)", zorder=3)
        ax.errorbar(x + dx, means, yerr=[lo, hi], fmt="none", ecolor="#1E293B", elinewidth=1.1, capsize=3.0, zorder=4)
        for xi, m, h_err in zip(x + dx, means, hi):
            ax.text(xi, m + h_err + 0.25, f"{m:.1f}%", ha="center", va="bottom", fontsize=9.2,
                    fontweight="bold", color=col, rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels(scales, fontweight="bold")
    ax.set_ylabel("Mean TC Reduction (%)")
    ax.set_ylim(0, 12.8)
    ax.set_title("(a) Paired TC Reduction (All Scales: 20/0/0)", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right", fontsize=9.8)
    clean_ax(ax)

    # (b) Gap to Jobwise Relaxation Lower Bound (GapLB %)
    ax = axes[0, 1]
    w4 = 0.19
    alg_specs = [("IBS-CABC", C_IBS, -1.5 * w4), ("ALNS", C_ALNS, -0.5 * w4),
                 ("TS", C_TS, 0.5 * w4), ("Kraul-GA", C_KRAUL, 1.5 * w4)]
    for alg, col, dx in alg_specs:
        vals = [fsum[sc][alg]["gap_lb_pct"] for sc in scales]
        ax.bar(x + dx, vals, width=w4 * 0.90, color=col, alpha=0.90, edgecolor="white", lw=0.6, label=alg, zorder=3)
        if alg == "IBS-CABC":
            for xi, v in zip(x + dx, vals):
                ax.text(xi - 0.03, v + 0.85, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_IBS)
    ax.set_xticks(x)
    ax.set_xticklabels(scales, fontweight="bold")
    ax.set_ylabel(r"Gap to Lower Bound $\mathrm{Gap}_{\mathrm{LB}}$ (%)")
    ax.set_ylim(0, 40.5)
    ax.set_title("(b) Optimality Gap to Jobwise Lower Bound", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", ncol=2, fontsize=9.8)
    clean_ax(ax)

    # (c) Mean TIS & Stage-1/Stage-2 Waiting Breakdown across scales
    ax = axes[1, 0]
    for alg, col, dx in alg_specs:
        w1 = np.array([fsum[sc][alg]["w1_mean"] for sc in scales])
        w2 = np.array([fsum[sc][alg]["w2_mean"] for sc in scales])
        ax.bar(x + dx, w1, width=w4 * 0.90, color=col, alpha=0.42, edgecolor=col, lw=0.7, zorder=3)
        ax.bar(x + dx, w2, bottom=w1, width=w4 * 0.90, color=col, alpha=0.92, edgecolor="white", lw=0.5,
               label=alg, zorder=3)
        if alg == "IBS-CABC":
            for xi, tot in zip(x + dx, w1 + w2):
                ax.text(xi, tot + 14, f"{tot:.0f}", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_IBS)
    ax.set_xticks(x)
    ax.set_xticklabels(scales, fontweight="bold")
    ax.set_ylabel("Mean Waiting: $W_1$ + $W_2$ (min)")
    ax.set_ylim(0, 695)
    ax.set_title("(c) Stage-1 & Stage-2 Waiting Decomposition", fontweight="bold", loc="left", pad=8)
    h_algs = [Patch(fc=c, ec="white", label=a) for a, c, _ in alg_specs]
    h_st = [Patch(fc="#64748B", alpha=0.40, ec="#475569", label="Stage 1 ($W_1$)"),
            Patch(fc="#64748B", alpha=0.92, ec="white", label="Stage 2 ($W_2$)")]
    ax.legend(handles=h_algs + h_st, frameon=True, facecolor="white", edgecolor="#CBD5E1",
              loc="upper left", ncol=2, fontsize=9.4)
    clean_ax(ax)

    # (d) Makespan (C_max)
    ax = axes[1, 1]
    markers = {"IBS-CABC": "o", "ALNS": "s", "TS": "^", "Kraul-GA": "D"}
    for alg, col, _ in alg_specs:
        cmax = [fsum[sc][alg]["cmax_mean"] for sc in scales]
        lw = 2.6 if alg == "IBS-CABC" else 1.7
        ms = 7.5 if alg == "IBS-CABC" else 6.0
        ax.plot(x, cmax, marker=markers[alg], color=col, lw=lw, ms=ms, label=alg, zorder=4 if alg == "IBS-CABC" else 3)
    ax.annotate("J1000 lowest $C_{\\max}$\n(2,971.2 vs. 2,990–3,010)",
                xy=(3.0, fsum["J1000"]["IBS-CABC"]["cmax_mean"]),
                xytext=(1.05, 2420),
                fontsize=9.8, fontweight="bold", color=C_IBS,
                arrowprops=dict(arrowstyle="->", color=C_IBS, lw=1.4),
                bbox=dict(boxstyle="round,pad=0.28", fc="#EEF3F9", ec=C_IBS, lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(scales, fontweight="bold")
    ax.set_ylabel("Mean Makespan $C_{\\max}$ (min)")
    ax.set_ylim(1480, 3220)
    ax.set_title("(d) Makespan $C_{\\max}$ Scaling Across Benchmarks", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", ncol=2, fontsize=9.8)
    clean_ax(ax)

    save_fig(fig, "fig5_fixed_main_comparison")


# ==============================================================================
# FIGURE 6: Instance-Level Paired Gains (vs All 3 Baselines, 240/0/0) & CV% Stability
# ==============================================================================
def build_fig6():
    df_rep = pd.read_csv(ROOT / "fixed_j100_1000_all4_v25" / "all_repetitions_v2.csv")
    alg_map = {"alns": "ALNS", "ts": "TS", "kraul_ga": "Kraul-GA", "ibscabc": "IBS-CABC"}
    df_rep["alg"] = df_rep["algorithm"].map(alg_map)
    scales = [100, 250, 500, 1000]
    scale_labels = ["J100", "J250", "J500", "J1000"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"wspace": 0.25, "width_ratios": [1.15, 1.0]})

    # (a) Instance-level paired gains vs ALNS, TS, Kraul-GA across all 80 instances
    ax = axes[0]
    rng = np.random.default_rng(42)
    offsets = {"ALNS": -0.24, "TS": 0.0, "Kraul-GA": 0.24}
    colors = {"ALNS": C_ALNS, "TS": C_TS, "Kraul-GA": C_KRAUL}

    for si, jobs in enumerate(scales):
        sub = df_rep[df_rep["jobs"] == jobs]
        piv = sub.groupby(["instance", "alg"])["objective"].mean().unstack()
        for base in ["ALNS", "TS", "Kraul-GA"]:
            gains = (piv[base] - piv["IBS-CABC"]) / piv[base] * 100.0
            xp = si + offsets[base]
            jitter = rng.uniform(-0.055, 0.055, size=len(gains))
            ax.scatter(xp + jitter, gains, s=22, color=colors[base], alpha=0.58, edgecolors="white", lw=0.35, zorder=3)
            med = float(np.median(gains))
            q25, q75 = float(np.quantile(gains, 0.25)), float(np.quantile(gains, 0.75))
            ax.plot([xp, xp], [q25, q75], color="#0F172A", lw=2.0, zorder=4)
            ax.scatter([xp], [med], s=48, color=colors[base], edgecolors="#0F172A", lw=1.1, marker="D", zorder=5)

    ax.axhline(0.0, color="#334155", lw=1.0, ls="--", zorder=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(scale_labels, fontweight="bold")
    ax.set_ylabel("Instance-Level Relative TC Gain of IBS-CABC (%)")
    ax.set_ylim(-0.4, 15.2)
    ax.set_title("(a) Paired Instance Gains vs. All 3 Baselines (240/0/0 Wins)", fontweight="bold", loc="left", pad=8)
    leg_h = [Line2D([0], [0], marker="D", color="w", markerfacecolor=colors[b], markeredgecolor="#0F172A",
                    markersize=6.5, label=f"vs. {b} (80/0/0)") for b in ["ALNS", "TS", "Kraul-GA"]]
    ax.legend(handles=leg_h, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")
    ax.text(0.55, 0.72, "Zero negative instances (240/0/0)\nAll Holm Wilcoxon $p \\leq 2.29\\times 10^{-5}$",
            transform=ax.transAxes, fontsize=9.5, color=C_IBS, fontweight="bold", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.28", fc="#EEF3F9", ec="#9BB2CE", lw=0.9))
    clean_ax(ax)

    # (b) Within-instance cross-seed CV (%) boxplots across J100-J1000
    ax = axes[1]
    alg_order = ["IBS-CABC", "ALNS", "TS", "Kraul-GA"]
    alg_cols = {"IBS-CABC": C_IBS, "ALNS": C_ALNS, "TS": C_TS, "Kraul-GA": C_KRAUL}
    alg_offs = {"IBS-CABC": -0.27, "ALNS": -0.09, "TS": 0.09, "Kraul-GA": 0.27}

    for si, jobs in enumerate(scales):
        sub = df_rep[df_rep["jobs"] == jobs]
        for alg in alg_order:
            sa = sub[sub["alg"] == alg].groupby("instance")["objective"]
            cv = (sa.std(ddof=1) / sa.mean() * 100.0).values
            xp = si + alg_offs[alg]
            bp = ax.boxplot([cv], positions=[xp], widths=0.14, patch_artist=True, showfliers=False,
                            medianprops=dict(color="white", lw=1.4),
                            whiskerprops=dict(color=alg_cols[alg], lw=1.0),
                            capprops=dict(color=alg_cols[alg], lw=1.0),
                            boxprops=dict(facecolor=alg_cols[alg], edgecolor=alg_cols[alg], alpha=0.82, lw=0.9))
            jitter = rng.uniform(-0.03, 0.03, size=len(cv))
            ax.scatter(xp + jitter, cv, s=10, color=alg_cols[alg], alpha=0.45, zorder=3)

    ax.set_xticks(range(4))
    ax.set_xticklabels(scale_labels, fontweight="bold")
    ax.set_ylabel("Within-Instance Cross-Seed CV (%)")
    ax.set_ylim(-0.02, 2.05)
    ax.set_title("(b) Within-Instance Cross-Seed Stability (CV%)", fontweight="bold", loc="left", pad=8)
    ax.legend(handles=[Patch(fc=alg_cols[a], ec=alg_cols[a], alpha=0.85, label=a) for a in alg_order],
              frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right", ncol=2)
    clean_ax(ax)

    save_fig(fig, "fig6_paired_and_stability")


# ==============================================================================
# FIGURE 7: 9,680-Run Comprehensive Ablation Study (Core 2x3 Factorial + Full LOO)
# Zero mention of old v1! Clean Holm significance stars & 95% Bootstrap CIs.
# ==============================================================================
def build_fig7():
    df_core = pd.read_csv(ROOT / "ablation_standard_v25" / "table_core_ablation.csv")
    df_full = pd.read_csv(ROOT / "ablation_standard_v25" / "table_full_ablation.csv")

    fig, axes = plt.subplots(2, 4, figsize=(12.8, 7.8), gridspec_kw={"hspace": 0.40, "wspace": 0.26})

    def star(p):
        if p < 1e-3:
            return "***"
        if p < 1e-2:
            return "**"
        if p < 5e-2:
            return "*"
        return ""

    # Row 0: Core 2x3 Factorial (J25, J100, J250, J500)
    core_order = [
        ("Core_NoBA_Dual", "w/o Bottleneck (Dual)", C_IBS),
        ("Core_BA_BFC", "BFC-only (BA=On)", C_BLUE_L),
        ("Core_NoBA_BFC", "BFC-only (BA=Off)", C_TS),
        ("Core_BA_BSC", "BSC-only (BA=On)", C_ALNS),
        ("Core_NoBA_BSC", "BSC-only (BA=Off)", C_PURPLE),
        ("Core_BA_Dual_woArchive", "w/o Elite Archive", C_RED),
        ("Core_BA_RandomRole", "Random Role (50/50)", C_FFCB),
    ]
    for ci, sc in enumerate(["J25", "J100", "J250", "J500"]):
        ax = axes[0, ci]
        sub = df_core[df_core["scale"] == sc].set_index("variant")
        y = np.arange(len(core_order))[::-1]
        vals, lo, hi, cols, stars = [], [], [], [], []
        for var, lbl, col in core_order:
            r = sub.loc[var]
            m = float(r["mean_inst_deg_pct"])
            vals.append(m)
            lo.append(max(0.0, m - float(r["mean_deg_ci_low"])))
            hi.append(max(0.0, float(r["mean_deg_ci_high"]) - m))
            cols.append(col)
            stars.append(star(float(r["holm_p"])))
        ax.barh(y, vals, height=0.64, color=cols, alpha=0.88, edgecolor="white", lw=0.5, zorder=3)
        ax.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)
        ax.axvline(0.0, color="#334155", lw=0.9, ls="--", zorder=2)
        xmax = max(v + h for v, h in zip(vals, hi))
        for yi, m, h, st in zip(y, vals, hi, stars):
            if st:
                ax.text(max(m + h, 0) + xmax * 0.03, yi, st, va="center", ha="left",
                        fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl, _ in core_order] if ci == 0 else [""] * len(core_order), fontsize=10.2, fontweight="bold")
        ax.set_xlim(min(-0.15, min(vals) - xmax * 0.12), xmax * 1.28)
        ax.set_xlabel("TC Degradation (%)", fontsize=10.6)
        ax.set_title(f"{sc} (Core 2×3)", fontweight="bold", fontsize=11.6)
        clean_ax(ax)

    # Row 1: Full Leave-One-Out Component Ablation (J100, J250, J500, J1000)
    full_order = [
        ("wo_Bottleneck", "w/o Bottleneck", C_IBS),
        ("BFC_only", "BFC-only", C_BLUE_L),
        ("BSC_only", "BSC-only", C_ALNS),
        ("Random_Role", "Random Role", C_FFCB),
        ("wo_Archive", "w/o Elite Archive", C_RED),
        ("wo_Intensification", "w/o Intensification", C_TS),
        ("wo_Alignment", "w/o Alignment", "#2E7D32"),
        ("wo_AdaptiveSeed", "w/o Adaptive S2", C_KRAUL),
        ("wo_CPSAT", "w/o CP-SAT", C_PURPLE),
    ]
    for ci, sc in enumerate(["J100", "J250", "J500", "J1000"]):
        ax = axes[1, ci]
        sub = df_full[df_full["scale"] == sc].set_index("variant")
        y_all = np.arange(len(full_order))[::-1]
        vals, lo, hi, cols, stars, present_y = [], [], [], [], [], []
        for idx, (var, lbl, col) in enumerate(full_order):
            yi = y_all[idx]
            if var not in sub.index:
                ax.text(0.02, yi, "N/A (by design)", va="center", ha="left",
                        fontsize=9.0, color="#94A3B8", style="italic")
                continue
            r = sub.loc[var]
            m = float(r["mean_inst_deg_pct"])
            present_y.append(yi)
            vals.append(m)
            lo.append(max(0.0, m - float(r["mean_deg_ci_low"])))
            hi.append(max(0.0, float(r["mean_deg_ci_high"]) - m))
            cols.append(col)
            stars.append(star(float(r["holm_p"])))
        ax.barh(present_y, vals, height=0.64, color=cols, alpha=0.88, edgecolor="white", lw=0.5, zorder=3)
        ax.errorbar(vals, present_y, xerr=[lo, hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, zorder=4)
        ax.axvline(0.0, color="#334155", lw=0.9, ls="--", zorder=2)
        xmax = max(v + h for v, h in zip(vals, hi))
        for yi, m, h, st in zip(present_y, vals, hi, stars):
            if st:
                ax.text(max(m + h, 0) + xmax * 0.03, yi, st, va="center", ha="left",
                        fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.set_yticks(y_all)
        ax.set_yticklabels([lbl for _, lbl, _ in full_order] if ci == 0 else [""] * len(full_order), fontsize=10.2, fontweight="bold")
        ax.set_ylim(-0.75, len(full_order) - 0.25)
        xmin = min(-0.18, min(v - l for v, l in zip(vals, lo)) - xmax * 0.10)
        ax.set_xlim(xmin, xmax * 1.28)
        ax.set_xlabel("TC Degradation (%)", fontsize=10.6)
        ax.set_title(f"{sc} (Full LOO)", fontweight="bold", fontsize=11.6)
        clean_ax(ax)

    fig.text(0.01, 0.96, "(a) Core 2×3 Factorial Ablation (4,480 runs, neutral initialization)",
             fontsize=12.4, fontweight="bold", color=C_IBS)
    fig.text(0.01, 0.47, "(b) Full-Framework Leave-One-Out Ablation (5,200 runs; * $p<0.05$, ** $p<0.01$, *** $p<0.001$ Holm)",
             fontsize=12.4, fontweight="bold", color=C_IBS)
    save_fig(fig, "fig7_ablation_factorial_full")


# ==============================================================================
# FIGURE 8: Multi-Seed Wall-Clock Anytime Convergence Curves (J100–J1000)
# Direct answer to C8 (R1-M3, R2-2, R3-5, R7-6): true elapsed wall-clock seconds,
# multi-seed mean ± 95% CI ribbons from 5,200 v2_full.jsonl traces!
# ==============================================================================
def build_fig8():
    # Parse anytime_curve from v2_full.jsonl
    wanted = ["Full", "wo_Bottleneck", "wo_Archive", "wo_Intensification", "wo_CPSAT", "BSC_only"]
    style = {
        "Full": ("Full IBS-CABC", C_IBS, "-", 2.3),
        "wo_Bottleneck": ("w/o Bottleneck Routing", C_ALNS, "--", 1.5),
        "wo_Archive": ("w/o Elite Archive", C_RED, "-.", 1.5),
        "wo_Intensification": ("w/o Intensification", C_TS, ":", 1.6),
        "wo_CPSAT": ("w/o CP-SAT Repair", C_PURPLE, "--", 1.5),
        "BSC_only": ("BSC-only", C_KRAUL, "-", 1.3),
    }
    budgets = {"J100": 30.0, "J250": 60.0, "J500": 120.0, "J1000": 180.0}

    # First pass: collect best final TC per instance across wanted variants (for relative excess %)
    inst_best = defaultdict(lambda: 1e18)
    traces = defaultdict(lambda: defaultdict(list))  # scale -> variant -> list of (inst, curve)
    with (ROOT / "ablation_standard_v25" / "v2_full.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            v = r.get("variant")
            if v not in wanted:
                continue
            sc = r.get("scale", f"J{r.get('jobs')}")
            inst = r["instance"]
            obj = float(r["objective"])
            if obj < inst_best[(sc, inst)]:
                inst_best[(sc, inst)] = obj
            ac = r.get("anytime_curve")
            if ac:
                traces[sc][v].append((inst, ac))

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), gridspec_kw={"hspace": 0.36, "wspace": 0.24})
    for idx, sc in enumerate(["J100", "J250", "J500", "J1000"]):
        ax = axes[idx // 2, idx % 2]
        tmax = budgets[sc]
        grid = np.linspace(0.0, tmax, 121)

        for v in wanted:
            if v not in traces[sc] or not traces[sc][v]:
                continue
            by_inst = defaultdict(list)
            for inst, ac in traces[sc][v]:
                ts = np.array([pt[0] for pt in ac], dtype=float)
                ys = np.array([pt[1] for pt in ac], dtype=float)
                pos = np.searchsorted(ts, grid, side="right") - 1
                pos = np.clip(pos, 0, len(ys) - 1)
                best_ref = inst_best[(sc, inst)]
                rel_gap = (ys[pos] - best_ref) / best_ref * 100.0
                by_inst[inst].append(rel_gap)
            inst_mat = np.array([np.mean(arr, axis=0) for arr in by_inst.values()])
            mean_c = inst_mat.mean(axis=0)
            se_c = inst_mat.std(axis=0, ddof=1) / np.sqrt(len(inst_mat))
            lbl, col, ls, lw = style[v]
            ax.plot(grid, mean_c, color=col, ls=ls, lw=lw + 0.2, label=lbl, zorder=5 if v == "Full" else 3)
            ax.fill_between(grid, mean_c - 1.96 * se_c, mean_c + 1.96 * se_c,
                            color=col, alpha=0.14 if v == "Full" else 0.08, zorder=2)

        ax.set_xlabel("Elapsed Wall-Clock Time (s)")
        ax.set_ylabel("Excess over Best-Found TC (%)")
        ax.set_xlim(0, tmax)
        ax.set_title(f"({chr(97+idx)}) {sc}  (20 instances, {int(tmax)} s)",
                     fontweight="bold", loc="left", pad=7)
        if idx in (0, 3):
            ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right", fontsize=9.4)
        clean_ax(ax)

    save_fig(fig, "fig8_anytime_wallclock")


# ==============================================================================
# FIGURE 9: Mechanism Diagnostics (R1-M4 Bottleneck Gain Ratio + C4 CP-SAT + R1-M3 Idle)
# ==============================================================================
def build_fig9():
    df_bn = pd.read_csv(ROOT / "ablation_standard_v25" / "table_bottleneck_stage_validation.csv")
    df_cp = pd.read_csv(ROOT / "ablation_standard_v25" / "table_cpsat_multiseed.csv")
    df_id = pd.read_csv(ROOT / "ablation_standard_v25" / "table_strategic_idle_exact.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), gridspec_kw={"wspace": 0.48})

    # (a) R1-M4: Bottleneck-stage marginal gain per call ratio (Match / Other)
    ax = axes[0]
    all_sc = ["J25", "J100", "J250", "J500", "J1000"]
    x = np.arange(len(all_sc))
    w = 0.34
    core_ratios = []
    full_ratios = []
    for sc in all_sc:
        rc = df_bn[(df_bn["suite"] == "core") & (df_bn["scale"] == sc) & (df_bn["variant"] == "Core_BA_Dual")]
        core_ratios.append(float(rc["gain_per_call_ratio"].iloc[0]) if len(rc) else np.nan)
        rf = df_bn[(df_bn["suite"] == "full") & (df_bn["scale"] == sc) & (df_bn["variant"] == "Full")]
        full_ratios.append(float(rf["gain_per_call_ratio"].iloc[0]) if len(rf) else np.nan)

    for i, (vc, vf) in enumerate(zip(core_ratios, full_ratios)):
        if not np.isnan(vc):
            ax.bar(i - w / 2, vc, width=w * 0.90, color=C_BLUE_L, alpha=0.88, edgecolor="white",
                   label="Core (BA+Dual)" if i == 0 else None, zorder=3)
            ax.text(i - w / 2 - 0.08, vc + 0.07, f"{vc:.2f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_BLUE_L)
        if not np.isnan(vf):
            ax.bar(i + w / 2, vf, width=w * 0.90, color=C_IBS, alpha=0.92, edgecolor="white",
                   label="Full IBS-CABC" if i == 1 else None, zorder=3)
            ax.text(i + w / 2 + 0.08, vf + 0.07, f"{vf:.2f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_IBS)

    ax.axhline(1.0, color=C_RED, ls="--", lw=1.2, label="Parity (1.0×)", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(all_sc, fontweight="bold", fontsize=10.2)
    ax.set_ylabel("Marginal Gain Ratio (Diag./Other)", fontsize=11.0)
    ax.set_ylim(0, 3.35)
    ax.set_title("(a) Bottleneck Marginal Return", fontweight="bold", loc="left", pad=8, fontsize=11.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=8.8)
    clean_ax(ax)

    # (b) C4: Multi-seed CP-SAT Relative Improvement (%) vs Solver Time Share (%)
    ax = axes[1]
    sc_cp = df_cp["scale"].tolist()
    xcp = np.arange(len(sc_cp))
    imp = df_cp["relative_improvement_pct"].values
    lo = imp - df_cp["ci95_low_pct"].values
    hi = df_cp["ci95_high_pct"].values - imp
    tsol = df_cp["solver_time_share_pct"].values

    ax.bar(xcp - 0.17, imp, width=0.31, color=C_PURPLE, alpha=0.90, edgecolor="white",
           label="TC Gain (%) [95% CI]", zorder=3)
    ax.errorbar(xcp - 0.17, imp, yerr=[lo, hi], fmt="none", ecolor="#1E293B", elinewidth=1.1, capsize=3.2, zorder=4)
    for xi, v, h in zip(xcp - 0.17, imp, hi):
        ax.text(xi, v + h + 0.04, f"+{v:.2f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_PURPLE)
    ax.set_xticks(xcp)
    ax.set_xticklabels(sc_cp, fontweight="bold", fontsize=10.5)
    ax.set_ylabel("Relative TC Improvement (%)", color=C_PURPLE, fontsize=11.0)
    ax.set_ylim(-0.08, 1.48)
    ax.axhline(0.0, color="#64748B", lw=0.9, ls="--", zorder=2)

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.bar(xcp + 0.17, tsol, width=0.31, color=C_ALNS, alpha=0.84, edgecolor="white",
            label="Solver Time Share (%)", zorder=3)
    for xi, v in zip(xcp + 0.17, tsol):
        ax2.text(xi, v + 0.80, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_ALNS)
    ax2.set_ylabel("Solver Time Share (%)", color=C_ALNS, fontsize=11.0)
    ax2.set_ylim(-1.7, 31.5)
    ax2.spines["top"].set_visible(False)
    ax.set_title("(b) CP-SAT Gain vs. Time Share", fontweight="bold", loc="left", pad=8, fontsize=11.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=8.8)
    clean_ax(ax)

    # (c) R1-M3: Exact Stage-2 Strategic Idling Activation & Gain When Active
    ax = axes[2]
    sc_id = df_id["scale"].tolist()
    xid = np.arange(len(sc_id))
    mean_act = df_id["mean_gain_tc_activated"].values
    max_act = df_id["max_gain_tc"].values
    rate = df_id["activation_rate_pct"].values

    ax.bar(xid - 0.16, mean_act, width=0.30, color=C_TS, alpha=0.90, edgecolor="white", label="Mean When Active", zorder=3)
    ax.bar(xid + 0.16, max_act, width=0.30, color=C_IBS, alpha=0.45, edgecolor=C_IBS, lw=0.9, label="Max Single-Run", zorder=3)
    for xi, m, mx, rt in zip(xid, mean_act, max_act, rate):
        ax.text(xi - 0.16, m + 14, f"+{m:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_TS)
        ax.text(xi + 0.16, mx + 14, f"+{mx:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_IBS)
        ax.text(xi, -68, f"Act:{rt:.0f}%", ha="center", va="top", fontsize=8.8, color="#475569", fontweight="bold")

    ax.set_xticks(xid)
    ax.set_xticklabels(sc_id, fontweight="bold", fontsize=10.5)
    ax.set_ylabel("Strict TC Reduction (min)", fontsize=11.0)
    ax.set_ylim(0, 750)
    ax.set_title("(c) Stage-2 Strategic Idling", fontweight="bold", loc="left", pad=8, fontsize=11.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=8.8)
    clean_ax(ax)

    save_fig(fig, "fig9_mechanisms_cpsat_bottleneck")


# ==============================================================================
# FIGURE 10: 91-Day Real365 DBD Proxy Benchmark (3,731 runs, 22,927 jobs)
# (a) 91-Day Window vs Remaining 274 Days Distribution (Representativeness Audit)
# (b) Overall 5-Method Operational Comparison (TIS, W1, W2, U2)
# (c) Load-Stratified Tercile Comparison (Low / Medium / High Daily Workload)
# (d) Day-by-Day (91 Days) TIS Trajectory vs Daily Workload
# ==============================================================================
def build_fig10():
    sys.path.insert(0, str(Path(r"G:\article\IBS-CABC-public\cssd-kg-edr\src")))
    from cssd_ibscabc.io.loader import load_instance

    # Load 365-day job counts
    real_dir = Path(r"G:\article\IBS-CABC-public\dataset\RealWorldInstances365")
    win_jobs, rest_jobs = [], []
    for fp in sorted(real_dir.rglob("*.txt")):
        ms = re.search(r"seed[_-]?(\d+)", fp.stem, re.I)
        seed_num = int(ms.group(1)) if ms else int(re.findall(r"\d+", fp.stem)[-1])
        inst = load_instance(fp)
        if 233 <= seed_num <= 323:
            win_jobs.append(inst.job_count)
        else:
            rest_jobs.append(inst.job_count)

    # Load 3,731 DBD records
    dbd_rows = [json.loads(line) for line in (ROOT / "dbd_91days_all4_v25" / "dbd_v2_results.jsonl").open("r", encoding="utf-8")]
    df_dbd = pd.DataFrame(dbd_rows)
    df_dbd["day_tis"] = df_dbd["tis_sum"] / df_dbd["jobs"]
    df_dbd["day_w1"] = df_dbd["wait1_sum"] / df_dbd["jobs"]
    df_dbd["day_w2"] = df_dbd["wait2_sum"] / df_dbd["jobs"]
    day_alg = df_dbd.groupby(["day_index", "method"]).agg(
        n_jobs=("jobs", "first"), tis=("day_tis", "mean"), w1=("day_w1", "mean"), w2=("day_w2", "mean")
    ).reset_index()
    piv_tis = day_alg.pivot(index="day_index", columns="method", values="tis")
    day_jobs = day_alg.groupby("day_index")["n_jobs"].first()

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), gridspec_kw={"hspace": 0.37, "wspace": 0.30})

    # (a) 365-day window representativeness (Histogram + KDE)
    ax = axes[0, 0]
    bins = np.linspace(60, 440, 16)
    ax.hist(rest_jobs, bins=bins, density=True, color="#94A3B8", alpha=0.45, edgecolor="white", label="Remaining 274 days")
    ax.hist(win_jobs, bins=bins, density=True, color=C_IBS, alpha=0.52, edgecolor="white", label="91-day window (233–323)")
    xs = np.linspace(60, 440, 200)
    ax.plot(xs, stats.gaussian_kde(rest_jobs)(xs), color="#475569", lw=1.8, ls="--")
    ax.plot(xs, stats.gaussian_kde(win_jobs)(xs), color=C_IBS, lw=2.3)
    rep = METRICS["real365_representativeness"]
    ax.text(0.97, 0.95,
            f"91d: {rep['win91_jobs_mean']:.1f}±{rep['win91_jobs_sd']:.1f}\n"
            f"365d: {rep['all365_jobs_mean']:.1f}±{rep['all365_jobs_sd']:.1f}\n"
            f"KS $D={rep['ks_jobs_stat']:.3f}$ ($p={rep['ks_jobs_p']:.3f}$)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.1, color=C_IBS, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc="#EEF3F9", ec="#9BB2CE", lw=0.85))
    ax.set_xlabel("Daily Job Count ($n_d$)")
    ax.set_ylabel("Probability Density")
    ax.set_ylim(0, 0.0049)
    ax.set_title("(a) 91-Day Window vs. Real365", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=9.1)
    clean_ax(ax)

    # (b) Overall 5-method operational performance
    ax = axes[0, 1]
    methods = ["FFCBSPT", "Kraul-GA", "TS", "ALNS", "IBS-CABC"]
    msum = METRICS["dbd_method_summary"]
    xm = np.arange(len(methods))
    w = 0.25
    tis_v = [msum[m]["tis_mean"] for m in methods]
    w1_v = [msum[m]["w1_mean"] for m in methods]
    w2_v = [msum[m]["w2_mean"] for m in methods]
    u2_v = [msum[m]["u2_mean"] for m in methods]

    ax.bar(xm - w, tis_v, width=w * 0.92, color=C_IBS, alpha=0.88, edgecolor="white", label="Mean TIS", zorder=3)
    ax.bar(xm, w1_v, width=w * 0.92, color=C_TS, alpha=0.85, edgecolor="white", label="$W_1$", zorder=3)
    ax.bar(xm + w, w2_v, width=w * 0.92, color=C_ALNS, alpha=0.88, edgecolor="white", label="$W_2$", zorder=3)
    for i, (t, w1, w2) in enumerate(zip(tis_v, w1_v, w2_v)):
        fw = "bold" if methods[i] == "IBS-CABC" else "normal"
        ax.text(i - w, t + 10, f"{t:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight=fw, color=C_IBS)
        ax.text(i, w1 + 10, f"{w1:.0f}", ha="center", va="bottom", fontsize=8.4, fontweight=fw, color=C_TS)
        ax.text(i + w, w2 + 10, f"{w2:.0f}", ha="center", va="bottom", fontsize=8.4, fontweight=fw, color=C_ALNS)

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(xm, u2_v, color=C_PURPLE, marker="o", lw=2.2, ms=7.0, label="$U_2$ (%)", zorder=5)
    ax2.set_ylabel("Stage-2 Util. $U_2$ (%)", color=C_PURPLE)
    ax2.set_ylim(22, 88)
    ax2.spines["top"].set_visible(False)

    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontweight="bold", fontsize=9.6)
    ax.set_ylabel("Time Metrics (min)")
    ax.set_ylim(0, 650)
    ax.set_title("(b) Overall 91-Day Metrics (22,927 Jobs)", fontweight="bold", loc="left", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right", fontsize=8.8, ncol=2)
    clean_ax(ax)

    # (c) Load-Stratified Terciles
    ax = axes[1, 0]
    strata = METRICS["dbd_load_strata"]
    st_keys = ["Low", "Medium", "High"]
    st_lbls = [
        f"Low\n({strata['Low']['jobs_min']}–{strata['Low']['jobs_max']})",
        f"Medium\n({strata['Medium']['jobs_min']}–{strata['Medium']['jobs_max']})",
        f"High\n({strata['High']['jobs_min']}–{strata['High']['jobs_max']})",
    ]
    xs = np.arange(3)
    w5 = 0.16
    m_order = ["FFCBSPT", "Kraul-GA", "TS", "ALNS", "IBS-CABC"]
    m_cdict = {"FFCBSPT": C_FFCB, "Kraul-GA": C_KRAUL, "TS": C_TS, "ALNS": C_ALNS, "IBS-CABC": C_IBS}
    for mi, m in enumerate(m_order):
        dx = (mi - 2) * w5
        vals = [strata[k][f"{m}_tis"] for k in st_keys]
        ax.bar(xs + dx, vals, width=w5 * 0.90, color=m_cdict[m], alpha=0.92 if m == "IBS-CABC" else 0.80,
               edgecolor="white", lw=0.5, label=m, zorder=3)
        if m == "IBS-CABC":
            for xi, k, v in zip(xs + dx, st_keys, vals):
                red_alns = strata[k]["red_vs_ALNS_pct"]
                ax.text(xi, v + 8, f"{v:.0f}\n(-{red_alns:.1f}%)", ha="center", va="bottom",
                        fontsize=8.6, fontweight="bold", color=C_IBS)
    ax.set_xticks(xs)
    ax.set_xticklabels(st_lbls, fontweight="bold", fontsize=10.2)
    ax.set_ylabel("Job-Weighted Mean TIS (min)")
    ax.set_ylim(250, 610)
    ax.set_title("(c) Load-Stratified TIS (91/91 Wins)", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right", ncol=3, fontsize=8.8)
    clean_ax(ax)

    # (d) Daily TIS vs Daily Job Count
    ax = axes[1, 1]
    order_days = np.argsort(day_jobs.values)
    nj_sorted = day_jobs.values[order_days]
    for m, col, mk, lw, alpha in [
        ("FFCBSPT", C_FFCB, ".", 1.3, 0.55),
        ("Kraul-GA", C_KRAUL, "s", 1.5, 0.65),
        ("ALNS", C_ALNS, "^", 1.6, 0.72),
        ("IBS-CABC", C_IBS, "o", 2.3, 0.92),
    ]:
        yv = piv_tis[m].values[order_days]
        ax.scatter(nj_sorted, yv, s=26 if m == "IBS-CABC" else 16, color=col, alpha=alpha,
                   marker=mk, edgecolors="white", lw=0.3, label=m, zorder=4 if m == "IBS-CABC" else 3)
        z = np.polyfit(nj_sorted, yv, 2)
        p = np.poly1d(z)
        xline = np.linspace(nj_sorted.min(), nj_sorted.max(), 100)
        ax.plot(xline, p(xline), color=col, lw=lw, ls="-" if m == "IBS-CABC" else "--", zorder=5 if m == "IBS-CABC" else 3)
    ax.set_xlabel("Daily Job Count ($n_d$)")
    ax.set_ylabel("Daily Mean TIS (min)")
    ax.set_ylim(290, 630)
    ax.set_title("(d) Per-Day Mean TIS (All 91 Days)", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right", fontsize=9.4)
    clean_ax(ax)

    save_fig(fig, "fig10_dbd_91day_comprehensive")


if __name__ == "__main__":
    build_fig5()
    build_fig6()
    build_fig7()
    build_fig8()
    build_fig9()
    build_fig10()
