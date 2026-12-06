"""Build Extra-Large Print-Font Vector Figures 3 & 4 for IBS-CABC (Elsevier/EJOR Style).
Calibrated at 11.4–11.6 in width with 10.6–13.4 pt fonts (~6.2–7.8 pt final print size on A4).
Outputs: PDF, SVG, and 600-DPI PNG into G:\\article\\adlation study\\figures_paper_v25\\.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(r"G:\article\adlation study\figures_paper_v25")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

C_NAVY = "#1B365D"
C_NAVY_BG = "#EEF3F9"
C_NAVY_BD = "#9BB2CE"
C_PURPLE = "#5B3278"
C_PURPLE_BG = "#F3EEF7"
C_PURPLE_BD = "#BEA8D0"
C_GREEN = "#145A4A"
C_GREEN_BG = "#EAF4F1"
C_GREEN_BD = "#84B9AC"
C_RUST = "#9E4718"
C_RUST_BG = "#FBF1EB"
C_RUST_BD = "#D9A484"
C_SLATE = "#334155"
C_MUTED = "#5A6B7C"
C_LIGHT = "#F8FAFC"
C_BORDER = "#CBD5E1"


def rbox(ax, x, y, w, h, fc="white", ec=C_BORDER, lw=1.1, r=0.14, ls="-", zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def arrow(ax, p1, p2, color=C_NAVY, lw=1.65, rad=0.0, ls="-", style="-|>", ms=11.5, zorder=5):
    a = FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                        arrowstyle=style, mutation_scale=ms,
                        color=color, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(a)
    return a


def orth_arrow(ax, pts, color=C_NAVY, lw=1.65, ms=11.5, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="round",
                solid_joinstyle="round", zorder=zorder)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, zorder=zorder)


# ==============================================================================
# FIGURE 3: BFC / BSC Dual-Neighborhood Cooperative Search Mechanism (Large Font)
# ==============================================================================
def build_fig3():
    fig, ax = plt.subplots(figsize=(11.4, 7.1))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    # Top Banner
    rbox(ax, 0.25, 7.36, 13.50, 1.02, fc=C_NAVY_BG, ec=C_NAVY_BD, lw=1.2, r=0.14)
    ax.text(7.00, 8.05, r"Shared Complete Food Source   $X = (\Pi_1, G_1, \Sigma_1,\; \Pi_2, G_2, \Sigma_2)$",
            ha="center", va="center", fontsize=12.6, fontweight="bold", color=C_NAVY)
    ax.text(7.00, 7.62,
            r"Congestion Gate ($\delta_{\mathrm{wait}}$):  Heavy ($\geq 0.35$) $\rightarrow$ 1:1   ·   "
            r"Moderate ($\geq 0.22$) $\rightarrow$ 3:1   ·   Light $\rightarrow$ BFC + Elite Polish",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_SLATE)

    # Outer dashed cooperation frame
    rbox(ax, 0.25, 2.74, 13.50, 4.24, fc=C_LIGHT, ec="#94A3B8", lw=1.15, ls="--", r=0.16, zorder=1)

    # ---------------- LEFT PANEL: BFC ----------------
    rbox(ax, 0.45, 2.94, 6.08, 3.84, fc="white", ec=C_NAVY_BD, lw=1.25, r=0.14)
    rbox(ax, 0.45, 6.18, 6.08, 0.60, fc=C_NAVY_BG, ec=C_NAVY_BD, lw=1.05, r=0.12)
    ax.text(3.49, 6.48, "BFC  |  Batch Formation Search",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color=C_NAVY)
    ax.text(3.49, 5.90, r"Modifies $(\Pi_k, G_k)$  ·  Inherits priorities $\Sigma_k$",
            ha="center", va="center", fontsize=10.5, fontweight="medium", color=C_SLATE)

    # Before row
    ax.text(0.65, 5.40, "Before:", ha="left", va="center", fontsize=10.4, fontweight="bold", color=C_MUTED)
    rbox(ax, 1.68, 5.14, 2.15, 0.52, fc=C_NAVY_BG, ec=C_NAVY, lw=1.15, r=0.08)
    ax.text(2.755, 5.40, "A: [1, 2, 3, 4]", ha="center", va="center", fontsize=10.4, color=C_NAVY, fontweight="bold")
    rbox(ax, 3.98, 5.14, 1.28, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(4.62, 5.40, "B: [5, 6]", ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold")
    rbox(ax, 5.40, 5.14, 0.94, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(5.87, 5.40, "C: [7]", ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold")

    # Split arrows
    orth_arrow(ax, [(2.755, 5.14), (2.755, 4.86), (2.20, 4.86), (2.20, 4.58)], color=C_NAVY, lw=1.45, ms=9.5)
    orth_arrow(ax, [(2.755, 5.14), (2.755, 4.86), (3.40, 4.86), (3.40, 4.58)], color=C_NAVY, lw=1.45, ms=9.5)

    # After row
    ax.text(0.65, 4.30, "After:", ha="left", va="center", fontsize=10.4, fontweight="bold", color=C_MUTED)
    rbox(ax, 1.65, 4.04, 1.12, 0.52, fc=C_GREEN_BG, ec=C_GREEN, lw=1.25, r=0.08)
    ax.text(2.21, 4.30, r"$A_1$:[1,2]", ha="center", va="center", fontsize=10.1, color=C_GREEN, fontweight="bold")
    rbox(ax, 2.86, 4.04, 1.12, 0.52, fc=C_GREEN_BG, ec=C_GREEN, lw=1.25, r=0.08)
    ax.text(3.42, 4.30, r"$A_2$:[3,4]", ha="center", va="center", fontsize=10.1, color=C_GREEN, fontweight="bold")
    rbox(ax, 4.10, 4.04, 1.18, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(4.69, 4.30, "B: [5, 6]", ha="center", va="center", fontsize=10.1, color=C_SLATE, fontweight="bold")
    rbox(ax, 5.40, 4.04, 0.94, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(5.87, 4.30, "C: [7]", ha="center", va="center", fontsize=10.1, color=C_SLATE, fontweight="bold")

    # BFC summary box
    rbox(ax, 0.65, 3.08, 5.68, 0.80, fc=C_LIGHT, ec=C_BORDER, lw=1.0, r=0.10)
    ax.text(3.49, 3.64, "Split · Merge · Move · Ejection · Reconstruct",
            ha="center", va="center", fontsize=10.0, color=C_SLATE, fontweight="bold")
    ax.text(3.49, 3.28, r"Elite Recombine $X_i \oplus X_r$ from archive $\mathcal{A}$",
            ha="center", va="center", fontsize=10.0, color=C_GREEN, fontweight="bold")

    # ---------------- RIGHT PANEL: BSC ----------------
    rbox(ax, 7.47, 2.94, 6.08, 3.84, fc="white", ec=C_PURPLE_BD, lw=1.25, r=0.14)
    rbox(ax, 7.47, 6.18, 6.08, 0.60, fc=C_PURPLE_BG, ec=C_PURPLE_BD, lw=1.05, r=0.12)
    ax.text(10.51, 6.48, "BSC  |  Contention-Aware Sequencing",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color=C_PURPLE)
    ax.text(10.51, 5.90, r"Fixes $(\Pi_k, G_k)$  ·  Reorders $\Sigma_k$ on active delays",
            ha="center", va="center", fontsize=10.5, fontweight="medium", color=C_SLATE)

    # Before row
    ax.text(7.65, 5.40, "Before:", ha="left", va="center", fontsize=10.4, fontweight="bold", color=C_MUTED)
    rbox(ax, 8.66, 5.14, 1.48, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(9.40, 5.40, r"Blocker $b'$", ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold")
    rbox(ax, 10.28, 5.14, 1.18, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(10.87, 5.40, r"Batch $B$", ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold")
    rbox(ax, 11.60, 5.14, 1.76, 0.52, fc=C_RUST_BG, ec=C_RUST, lw=1.25, r=0.08)
    ax.text(12.48, 5.40, r"Delayed $b$", ha="center", va="center", fontsize=10.3, color=C_RUST, fontweight="bold")

    # Promotion arrow
    orth_arrow(ax, [(12.48, 5.14), (12.48, 4.84), (9.40, 4.84), (9.40, 4.58)], color=C_PURPLE, lw=1.55, ms=10.5, zorder=5)
    ax.text(10.94, 4.84, r"Promote ($P_{b'}/w^{\mathrm{eff}}_{b'} > P_b/w^{\mathrm{eff}}_b$)",
            ha="center", va="center", fontsize=9.8, color=C_PURPLE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"), zorder=6)

    # After row
    ax.text(7.65, 4.30, "After:", ha="left", va="center", fontsize=10.4, fontweight="bold", color=C_MUTED)
    rbox(ax, 8.66, 4.04, 1.72, 0.52, fc=C_PURPLE_BG, ec=C_PURPLE, lw=1.25, r=0.08)
    ax.text(9.52, 4.30, r"Delayed $b$", ha="center", va="center", fontsize=10.3, color=C_PURPLE, fontweight="bold")
    rbox(ax, 10.52, 4.04, 1.44, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(11.24, 4.30, r"Blocker $b'$", ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold")
    rbox(ax, 12.10, 4.04, 1.26, 0.52, fc="#F1F5F9", ec="#94A3B8", lw=1.0, r=0.08)
    ax.text(12.73, 4.30, r"Batch $B$", ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold")

    # BSC summary box
    rbox(ax, 7.67, 3.08, 5.68, 0.80, fc=C_LIGHT, ec=C_BORDER, lw=1.0, r=0.10)
    ax.text(10.51, 3.64, "Insert · WSPT Swap · Upstream Pull · Rerank",
            ha="center", va="center", fontsize=10.0, color=C_SLATE, fontweight="bold")
    ax.text(10.51, 3.28, r"Coupled $w^{\mathrm{eff}}(b_1) = |J_{b_1}| + \sum_{b_2 \ni b_1} |J_{b_2}|$",
            ha="center", va="center", fontsize=10.0, color=C_RUST, fontweight="bold")

    # Cooperative bridge BFC -> BSC
    arrow(ax, (6.53, 4.70), (7.47, 4.70), color=C_RUST, lw=2.2, ms=12.5)
    ax.text(7.00, 5.26, "Elite\npolish", ha="center", va="center", fontsize=10.1,
            fontweight="bold", color=C_RUST,
            bbox=dict(boxstyle="round,pad=0.22", fc=C_RUST_BG, ec=C_RUST_BD, lw=1.0), zorder=6)

    # Top arrows into BFC and BSC
    arrow(ax, (3.49, 7.36), (3.49, 6.79), color=C_NAVY, lw=1.75)
    arrow(ax, (10.51, 7.36), (10.51, 6.79), color=C_PURPLE, lw=1.75)

    # ---------------- BOTTOM ROW: UNIFIED EVALUATION & ACCEPTANCE ----------------
    rbox(ax, 0.25, 0.48, 8.78, 1.72, fc="white", ec=C_NAVY_BD, lw=1.25, r=0.14)
    ax.text(4.64, 1.92, "Unified Complete Two-Stage Coupled Evaluation & Audit",
            ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_NAVY)

    rbox(ax, 0.48, 0.78, 1.95, 0.80, fc=C_NAVY_BG, ec=C_NAVY_BD, lw=1.05, r=0.09)
    ax.text(1.455, 1.33, "Stage 1", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax.text(1.455, 0.99, r"Compute $C_{j,1}$", ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold")
    arrow(ax, (2.43, 1.18), (2.92, 1.18), color=C_NAVY, lw=1.65)

    rbox(ax, 2.92, 0.78, 2.95, 0.80, fc=C_LIGHT, ec=C_BORDER, lw=1.05, r=0.09)
    ax.text(4.395, 1.35, "Cross-Stage Coupling", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax.text(4.395, 0.99, r"$R_{b,2} = \max_{j \in J_{b,2}} C_{j,1}$", ha="center", va="center", fontsize=10.8, color=C_NAVY, fontweight="bold")
    arrow(ax, (5.87, 1.18), (6.36, 1.18), color=C_PURPLE, lw=1.65)

    rbox(ax, 6.36, 0.78, 2.45, 0.80, fc=C_PURPLE_BG, ec=C_PURPLE_BD, lw=1.05, r=0.09)
    ax.text(7.585, 1.35, "Stage 2 & Objective", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_PURPLE)
    ax.text(7.585, 0.99, r"$F(X') = \sum_{j \in J} C_{j,2}$", ha="center", va="center", fontsize=10.8, color=C_PURPLE, fontweight="bold")

    rbox(ax, 9.38, 0.48, 4.37, 1.72, fc=C_GREEN_BG, ec=C_GREEN_BD, lw=1.25, r=0.14)
    ax.text(11.565, 1.92, "Strict Acceptance & Feedback",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_GREEN)
    ax.text(11.565, 1.48, r"Accept $X'$ iff $F(X') < F(X_i)$",
            ha="center", va="center", fontsize=11.1, fontweight="bold", color=C_GREEN)
    ax.text(11.565, 1.07, r"Replace $X_i$, $\mathrm{trial}_i\leftarrow 0$, offer $\mathcal{A}$",
            ha="center", va="center", fontsize=10.0, color=C_SLATE, fontweight="medium")
    ax.text(11.565, 0.72, r"Else: keep $X_i$, $\mathrm{trial}_i\leftarrow \mathrm{trial}_i+1$",
            ha="center", va="center", fontsize=10.0, color=C_MUTED, fontweight="medium")

    orth_arrow(ax, [(3.49, 2.94), (3.49, 2.20)], color=C_NAVY, lw=1.75, zorder=5)
    orth_arrow(ax, [(10.51, 2.94), (10.51, 2.48), (5.80, 2.48), (5.80, 2.20)], color=C_PURPLE, lw=1.75, zorder=5)
    ax.text(8.15, 2.48, r"Active role outputs feasible $X'$",
            ha="center", va="center", fontsize=10.2, color=C_SLATE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none"), zorder=7)
    arrow(ax, (9.03, 1.34), (9.38, 1.34), color=C_GREEN, lw=1.9)

    ax.text(7.00, 0.14,
            r"Capacity ($\sum q_{jk} \leq Q_k$), family compatibility, and non-overlapping constraints hold by construction ($k \in \{1,2\}$).",
            ha="center", va="center", fontsize=9.8, color=C_MUTED, fontweight="medium")

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig3_dual_neighborhood.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved extra-large print-font fig3_dual_neighborhood.{png,pdf,svg}")


# ==============================================================================
# FIGURE 4: Minimalist, Ultra-Clean Bottleneck Routing & Elite Archive Feedback
# ~45% less text, no redundant title banner, generous whitespace, huge print fonts.
# ==============================================================================
def build_fig4():
    fig, ax = plt.subplots(figsize=(11.4, 6.15))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 7.65)
    ax.axis("off")

    # Four minimalist top-row stage cards (y=2.85 .. 6.72, h=3.87)
    y_top, h_top = 2.88, 3.84
    hdr_h = 0.62

    # ---------------- Card 1: Source Selection ----------------
    rbox(ax, 0.25, y_top, 3.14, h_top, fc="white", ec=C_NAVY_BD, lw=1.25, r=0.15)
    rbox(ax, 0.25, y_top + h_top - hdr_h, 3.14, hdr_h, fc=C_NAVY_BG, ec=C_NAVY_BD, lw=1.05, r=0.13)
    ax.text(1.82, y_top + h_top - hdr_h / 2, "1. Source Selection", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=C_NAVY)

    ax.text(1.82, 5.66, "Employed: all sources", ha="center", va="center",
            fontsize=10.5, color=C_SLATE, fontweight="medium")
    rbox(ax, 0.44, 4.30, 2.76, 1.00, fc=C_LIGHT, ec=C_BORDER, lw=1.0, r=0.10)
    ax.text(1.82, 5.00, "Onlooker Score (Eq. 4-6):", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=C_NAVY)
    ax.text(1.82, 4.58, r"$S_i = 0.60\tilde{Q}_i + 0.15\tilde{D}_i + 0.25B_i$",
            ha="center", va="center", fontsize=10.0, color=C_NAVY, fontweight="bold")

    ax.text(1.82, 3.84, r"Quality-gated $\tilde{D}_i$", ha="center", va="center",
            fontsize=10.5, color=C_GREEN, fontweight="bold")
    ax.text(1.82, 3.34, r"Pressure $B_i = \mathrm{max}_k\, P_k$", ha="center", va="center",
            fontsize=10.5, color=C_PURPLE, fontweight="bold")

    # ---------------- Card 2: Bottleneck Diagnosis ----------------
    rbox(ax, 3.76, y_top, 3.18, h_top, fc="white", ec=C_PURPLE_BD, lw=1.25, r=0.15)
    rbox(ax, 3.76, y_top + h_top - hdr_h, 3.18, hdr_h, fc=C_PURPLE_BG, ec=C_PURPLE_BD, lw=1.05, r=0.13)
    ax.text(5.35, y_top + h_top - hdr_h / 2, "2. Bottleneck Diagnosis", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=C_PURPLE)

    ax.text(5.35, 5.68, r"$P_k = 0.50U_k + 0.30\hat{W}_k + 0.20K_k$",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_SLATE)

    # Clean visual stage-pressure bars
    ax.text(4.02, 5.14, r"$P_1$", ha="left", va="center", fontsize=11.0, fontweight="bold", color=C_NAVY)
    rbox(ax, 4.46, 4.98, 2.24, 0.30, fc="#E2E8F0", ec="none", r=0.07)
    rbox(ax, 4.46, 4.98, 1.18, 0.30, fc="#3B71A8", ec="none", r=0.07)
    ax.text(4.02, 4.68, r"$P_2$", ha="left", va="center", fontsize=11.0, fontweight="bold", color=C_PURPLE)
    rbox(ax, 4.46, 4.52, 2.24, 0.30, fc="#E2E8F0", ec="none", r=0.07)
    rbox(ax, 4.46, 4.52, 1.84, 0.30, fc="#7E4A9E", ec="none", r=0.07)

    rbox(ax, 3.96, 3.68, 2.78, 0.56, fc=C_LIGHT, ec=C_BORDER, lw=1.0, r=0.09)
    ax.text(5.35, 3.96, r"$k^* = \mathrm{argmax}_k\, P_k$  ·  conf. $c$", ha="center", va="center",
            fontsize=10.3, fontweight="bold", color=C_PURPLE)

    ax.text(5.35, 3.26, "Context: wait · fill · idle · trial", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=C_MUTED)

    # ---------------- Card 3: Soft Routing ----------------
    rbox(ax, 7.30, y_top, 3.22, h_top, fc="white", ec=C_RUST_BD, lw=1.25, r=0.15)
    rbox(ax, 7.30, y_top + h_top - hdr_h, 3.22, hdr_h, fc=C_RUST_BG, ec=C_RUST_BD, lw=1.05, r=0.13)
    ax.text(8.91, y_top + h_top - hdr_h / 2, "3. Soft Routing", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=C_RUST)

    ax.text(8.91, 5.68, r"Role $r \in \{\mathrm{BFC},\mathrm{BSC}\}$ via $\delta_{\mathrm{wait}}$",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color=C_RUST)

    rbox(ax, 7.50, 4.78, 2.82, 0.60, fc=C_LIGHT, ec=C_BORDER, lw=1.0, r=0.09)
    ax.text(8.91, 5.08, r"Stage: $\rho_{k^*} = 0.50 + 0.45c$", ha="center", va="center",
            fontsize=10.5, color=C_NAVY, fontweight="bold")

    rbox(ax, 7.50, 3.96, 2.82, 0.62, fc=C_LIGHT, ec=C_BORDER, lw=1.0, r=0.09)
    ax.text(8.91, 4.27, r"Op: $w_o = w_o^{\mathrm{ctx}} \cdot f(s_o)$", ha="center", va="center",
            fontsize=10.5, color=C_NAVY, fontweight="bold")

    ax.text(8.91, 3.36, r"20% elite recombine $X_i \oplus X_r$", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=C_GREEN)

    # ---------------- Card 4: Evaluate & Update ----------------
    rbox(ax, 10.88, y_top, 3.07, h_top, fc="white", ec=C_GREEN_BD, lw=1.25, r=0.15)
    rbox(ax, 10.88, y_top + h_top - hdr_h, 3.07, hdr_h, fc=C_GREEN_BG, ec=C_GREEN_BD, lw=1.05, r=0.13)
    ax.text(12.415, y_top + h_top - hdr_h / 2, "4. Evaluate & Update", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=C_GREEN)

    ax.text(12.415, 5.68, r"Coupled decode $\rightarrow F(X')$", ha="center", va="center",
            fontsize=10.5, color=C_SLATE, fontweight="bold")

    rbox(ax, 11.03, 4.62, 2.77, 0.76, fc=C_GREEN_BG, ec=C_GREEN, lw=1.15, r=0.10)
    ax.text(12.415, 5.13, r"Accept iff $F(X') < F(X_i)$", ha="center", va="center",
            fontsize=10.3, fontweight="bold", color=C_GREEN)
    ax.text(12.415, 4.81, r"$\mathrm{trial}_i \leftarrow 0,\; n_o^{\mathrm{imp}}\!++$", ha="center", va="center",
            fontsize=9.9, color=C_SLATE, fontweight="bold")

    rbox(ax, 11.03, 3.34, 2.77, 0.96, fc=C_LIGHT, ec=C_BORDER, lw=1.0, r=0.10)
    ax.text(12.415, 4.02, r"Scout ($\mathrm{trial}_i \geq L$):", ha="center", va="center",
            fontsize=10.4, fontweight="bold", color=C_NAVY)
    ax.text(12.415, 3.62, "70% archive · 30% random", ha="center", va="center",
            fontsize=9.6, color=C_GREEN, fontweight="bold")

    # Horizontal step arrows 1 -> 2 -> 3 -> 4
    arrow(ax, (3.39, 4.80), (3.76, 4.80), color=C_NAVY, lw=1.95, ms=12)
    arrow(ax, (6.94, 4.80), (7.30, 4.80), color=C_PURPLE, lw=1.95, ms=12)
    arrow(ax, (10.52, 4.80), (10.88, 4.80), color=C_RUST, lw=1.95, ms=12)

    # ---------------- Bottom Row: Clean Two Memory Panels (y=0.76 .. 2.20) ----------------
    rbox(ax, 0.25, 0.76, 6.69, 1.44, fc=C_GREEN_BG, ec=C_GREEN_BD, lw=1.25, r=0.15)
    ax.text(3.595, 1.88, r"Diverse Elite Archive $\mathcal{A}$  ($M=20$, keeps $\mathcal{A}^*$)",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color=C_GREEN)
    ax.text(3.595, 1.44, r"Distance $d(X,Y)$ (Eq. 4-7)  ·  Diversity pruning",
            ha="center", va="center", fontsize=10.3, color=C_NAVY, fontweight="bold")
    ax.text(3.595, 1.02, r"Feeds:  $D_i$   ·   Partner $X_r$   ·   Scout restart",
            ha="center", va="center", fontsize=10.2, color=C_GREEN, fontweight="bold")

    rbox(ax, 7.30, 0.76, 6.65, 1.44, fc="white", ec=C_NAVY_BD, lw=1.25, r=0.15)
    ax.text(10.625, 1.88, "Smoothed Operator Success Memory",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color=C_NAVY)
    ax.text(10.625, 1.42, r"$s_o = \frac{n_o^{\mathrm{imp}}+1}{n_o^{\mathrm{sel}}+10} \;\Rightarrow\; f(s_o) \in [0.80,\; 1.20]$",
            ha="center", va="center", fontsize=10.7, color=C_NAVY, fontweight="bold")
    ax.text(10.625, 1.00, "Bounded factor prevents operator starvation",
            ha="center", va="center", fontsize=10.2, color=C_MUTED, fontweight="medium")

    # ---------------- Streamlined Feedback Arrows (wide clean spacing) ----------------
    # Archive -> Card 1 (D_i)
    arrow(ax, (1.82, 2.20), (1.82, 2.88), color=C_GREEN, lw=1.8)
    ax.text(1.98, 2.54, r"$D_i$", ha="left", va="center", fontsize=11.0, fontweight="bold", color=C_GREEN)

    # Archive -> Card 3 (Partner X_r) routed cleanly left of Card 3's internal arrows
    orth_arrow(ax, [(5.35, 2.20), (5.35, 2.54), (7.65, 2.54), (7.65, 2.88)], color=C_GREEN, lw=1.7)
    ax.text(6.48, 2.54, r"Partner $X_r$", ha="center", va="center", fontsize=10.1, fontweight="bold", color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none"), zorder=7)

    # Card 3 <-> Operator Memory (generous spacing, zero overlap)
    arrow(ax, (8.55, 2.88), (8.55, 2.20), color=C_NAVY, lw=1.65)
    ax.text(8.70, 2.54, r"$n_o^{\mathrm{sel}}\!++$", ha="left", va="center", fontsize=10.0, color=C_NAVY, fontweight="bold")
    arrow(ax, (9.95, 2.20), (9.95, 2.88), color=C_RUST, lw=1.75)
    ax.text(10.10, 2.54, r"$s_o$", ha="left", va="center", fontsize=11.0, fontweight="bold", color=C_RUST)

    # Card 4 -> Operator Memory (n_o^imp++)
    arrow(ax, (12.00, 2.88), (12.00, 2.20), color=C_GREEN, lw=1.75)
    ax.text(11.84, 2.54, r"$n_o^{\mathrm{imp}}\!++$", ha="right", va="center", fontsize=10.0, color=C_GREEN, fontweight="bold")

    # Outer bottom return channel: Card 4 -> Archive A
    orth_arrow(ax, [(13.38, 2.88), (13.38, 2.54), (14.08, 2.54), (14.08, 0.28), (3.595, 0.28), (3.595, 0.76)],
               color=C_GREEN, lw=1.75, zorder=5)
    ax.text(8.85, 0.28, r"Offer improved candidates to $\mathcal{A}$  ·  Elites seed 70% of scout restarts",
            ha="center", va="center", fontsize=10.2, color=C_GREEN, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none"), zorder=7)

    # Top return channel: Card 4 -> Card 1 (no bulky title box above it!)
    orth_arrow(ax, [(12.415, 6.72), (12.415, 7.22), (1.82, 7.22), (1.82, 6.72)], color=C_NAVY, lw=1.75, zorder=5)
    ax.text(7.12, 7.22, "Updated population & stage state feed next iteration", ha="center", va="center",
            fontsize=11.0, color=C_NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"), zorder=7)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig4_routing_archive.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved minimalist clean fig4_routing_archive.{png,pdf,svg}")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
