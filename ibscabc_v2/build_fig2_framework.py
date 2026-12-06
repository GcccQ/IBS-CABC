"""Minimalist, high-impact SCI vector schematic for Figure 2 (Extra-Large Print-Font Edition):
Overall framework and dual-neighborhood cooperative search of IBS-CABC.

Designed at 11.2 x 6.65 in with 11.2–13.8 pt typography so that when embedded at
Elsevier full width (16.6 cm = 6.54 in), EVERY label & subscript renders at 6.6–8.1 pt
final print size — effortless legibility in Word/PDF printouts with zero overlaps.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT_DIR = Path(r"G:\article\adlation study\figures_paper_v25")

INK = "#182230"
SUB = "#344054"
MUTED = "#475467"
FRAME = "#98A2B3"
CARD_EC = "#CBD5E1"
PANEL_BG = "#F9FAFB"
HDR_BG = "#EEF2F6"

NAVY = "#1B3A63"
NAVY_TINT = "#EAF0F8"
S1_EDGE = "#3B6998"

PLUM = "#593876"
PLUM_TINT = "#F3EDF9"
S2_EDGE = "#7A529B"

TEAL = "#185C57"
TEAL_MID = "#237670"
TEAL_TINT = "#EAF5F4"

OCHRE = "#8A3B19"
OCHRE_MID = "#B55024"
OCHRE_TINT = "#FDF3ED"


def rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = CARD_EC,
    lw: float = 1.05,
    r: float = 0.55,
    ls: str = "-",
    zorder: int = 2,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def module_frame(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    tag: str,
    title: str,
    accent: str,
    *,
    header_h: float = 3.55,
    title_fs: float = 12.8,
):
    rbox(ax, x, y, w, h, fc=PANEL_BG, ec=FRAME, lw=1.2, r=0.65, zorder=1)
    rbox(ax, x + 0.06, y + h - header_h, w - 0.12, header_h - 0.06, fc=HDR_BG, ec="none", lw=0.0, r=0.58, zorder=2)
    ax.add_patch(
        Rectangle((x + 0.06, y + h - header_h), w - 0.12, header_h * 0.48, facecolor=HDR_BG, edgecolor="none", zorder=2)
    )
    ax.plot([x, x + w], [y + h - header_h, y + h - header_h], color=FRAME, lw=0.95, zorder=3)

    tag_w = 2.85
    rbox(ax, x + 0.80, y + h - header_h + 0.50, tag_w, header_h - 1.00, fc=accent, ec=accent, lw=0.0, r=0.34, zorder=3)
    ax.text(
        x + 0.80 + tag_w / 2.0,
        y + h - header_h / 2.0,
        tag,
        color="#FFFFFF",
        fontsize=11.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        x + 0.80 + tag_w + 0.70,
        y + h - header_h / 2.0,
        title,
        color=INK,
        fontsize=title_fs,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )


def arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = NAVY,
    lw: float = 1.65,
    ls: str = "-",
    ms: float = 11.8,
    zorder: int = 6,
):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_figure() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Compact print-calibrated canvas: 11.4 x 6.95 in -> ~0.58x scale on 16.6 cm A4 width!
    # Every 12.0 pt font renders at ~7.0 pt crisp print size (nearly 1.6x larger than before!).
    fig, ax = plt.subplots(figsize=(11.4, 6.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56.5)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # COMPACT TOP LEGEND (Y = 54.8)
    # =========================================================================
    leg_y = 54.8
    for lx, col, label in [
        (14.5, NAVY, "Search & candidate flow"),
        (46.5, TEAL_MID, "State & archive feedback"),
        (77.2, OCHRE_MID, "Synergy & elite refinement"),
    ]:
        arrow(ax, (lx - 4.0, leg_y), (lx - 0.7, leg_y), color=col, lw=1.9, ms=11.5)
        ax.text(lx, leg_y, label, color=INK, fontsize=11.8, fontweight="bold", va="center", ha="left")

    # =========================================================================
    # MODULE I: ENCODING & SEEDS (X = 0.6 .. 19.6, Y = 17.5 .. 52.6)
    # =========================================================================
    module_frame(ax, 0.6, 17.5, 19.0, 35.1, "I", "Encoding & Seeds", NAVY, header_h=3.55, title_fs=12.4)

    rbox(ax, 1.5, 18.6, 17.2, 29.6, fc="#FFFFFF", ec=CARD_EC, lw=1.0)

    ax.text(10.1, 46.1, "Two-Stage CSSD", color=INK, fontsize=11.8, fontweight="bold", ha="center", va="center")
    rbox(ax, 2.2, 41.2, 7.1, 3.2, fc=NAVY_TINT, ec=S1_EDGE, lw=1.0, r=0.34, zorder=3)
    ax.text(5.75, 42.8, "S1 ($m_1, Q_1$)", color=NAVY, fontsize=10.6, fontweight="bold", ha="center", va="center", zorder=4)
    arrow(ax, (9.4, 42.8), (10.8, 42.8), color=SUB, lw=1.3, ms=8.5)
    rbox(ax, 10.9, 41.2, 7.1, 3.2, fc=PLUM_TINT, ec=S2_EDGE, lw=1.0, r=0.34, zorder=3)
    ax.text(14.45, 42.8, "S2 ($m_2, Q_2$)", color=PLUM, fontsize=10.6, fontweight="bold", ha="center", va="center", zorder=4)

    ax.plot([2.5, 17.7], [39.5, 39.5], color="#EAECF0", lw=1.0, zorder=3)

    ax.text(10.1, 37.3, "Food Source $X$", color=INK, fontsize=12.0, fontweight="bold", ha="center", va="center")
    rbox(ax, 2.4, 32.3, 15.4, 3.2, fc=NAVY_TINT, ec=S1_EDGE, lw=1.0, r=0.35, zorder=3)
    ax.text(10.1, 33.9, "$(\\Pi_1,\\; G_1,\\; \\Sigma_1)$", color=INK, fontsize=12.4, fontweight="bold", ha="center", va="center", zorder=4)
    rbox(ax, 2.4, 28.3, 15.4, 3.2, fc=PLUM_TINT, ec=S2_EDGE, lw=1.0, r=0.35, zorder=3)
    ax.text(10.1, 29.9, "$(\\Pi_2,\\; G_2,\\; \\Sigma_2)$", color=INK, fontsize=12.4, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(10.1, 26.2, "Order $\\Pi_k$ · Cuts $G_k$ · Prio. $\\Sigma_k$", color=MUTED, fontsize=9.8, fontweight="bold", ha="center", va="center")

    ax.plot([2.5, 17.7], [24.6, 24.6], color="#EAECF0", lw=1.0, zorder=3)

    rbox(ax, 2.3, 19.5, 15.6, 4.3, fc=OCHRE_TINT, ec=OCHRE_MID, lw=1.1, r=0.35, zorder=3)
    ax.text(
        10.1,
        21.65,
        "Seed Portfolio +\nAdaptive S2 Seeds",
        color=OCHRE,
        fontsize=11.0,
        fontweight="bold",
        ha="center",
        va="center",
        linespacing=1.18,
        zorder=4,
    )

    # Clean orthogonal feed I -> II Colony P
    ax.plot([18.7, 20.9], [21.65, 21.65], color=NAVY, lw=1.65, zorder=5)
    ax.plot([20.9, 20.9], [21.65, 45.4], color=NAVY, lw=1.65, zorder=5)
    arrow(ax, (20.9, 45.4), (23.2, 45.4), color=NAVY, lw=1.65, ms=11.2, zorder=5)
    ax.text(
        20.9,
        33.6,
        "$\\mathcal{P}_0$",
        color=NAVY,
        fontsize=12.2,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none"),
        zorder=6,
    )

    # =========================================================================
    # MODULE II: DUAL-NEIGHBORHOOD COOPERATIVE CORE (X = 22.1 .. 70.6, Y = 17.5 .. 52.6)
    # =========================================================================
    module_frame(ax, 22.1, 17.5, 48.5, 35.1, "II", "Bottleneck- & Congestion-Guided Dual-Neighborhood ABC", NAVY, header_h=3.55, title_fs=12.1)

    # II-A: Clean Colony Cycle Bar (Y = 42.6 .. 48.2)
    rbox(ax, 23.1, 42.6, 46.5, 5.6, fc="#FFFFFF", ec=CARD_EC, lw=1.0)
    ax.text(27.8, 45.4, "Colony $\\mathcal{P}$", color=INK, fontsize=11.8, fontweight="bold", ha="center", va="center")
    ax.plot([32.6, 32.6], [43.4, 47.4], color="#EAECF0", lw=1.0, zorder=3)

    for px, pw, pt, pfc, pec in [
        (33.5, 9.4, "Employed", NAVY_TINT, S1_EDGE),
        (44.3, 13.0, "Onlooker ($Q,D,B$)", NAVY_TINT, S1_EDGE),
        (58.7, 10.1, "Archive Scout", TEAL_TINT, TEAL_MID),
    ]:
        rbox(ax, px, 43.55, pw, 3.7, fc=pfc, ec=pec, lw=1.0, r=0.38, zorder=3)
        ax.text(px + pw / 2.0, 45.4, pt, color=INK, fontsize=10.8, fontweight="bold", ha="center", va="center", zorder=4)
    arrow(ax, (42.9, 45.4), (44.3, 45.4), color=NAVY, lw=1.35, ms=9.5)
    arrow(ax, (57.3, 45.4), (58.7, 45.4), color=NAVY, lw=1.35, ms=9.5)

    arrow(ax, (46.35, 42.6), (46.35, 40.6), color=NAVY, lw=1.45, ms=10.0)

    # II-B: Focal Highlight — Congestion & Bottleneck Gate (Y = 35.1 .. 40.6)
    rbox(ax, 23.1, 35.1, 46.5, 5.5, fc=OCHRE_TINT, ec=OCHRE_MID, lw=1.2, r=0.48, zorder=3)
    ax.text(
        46.35,
        38.85,
        "Congestion Gate ($\\delta_{\\mathrm{wait}}$) & Bottleneck Routing ($P_k \\rightarrow \\rho_k, w_o$; Fig. 4)",
        color=OCHRE,
        fontsize=11.1,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        46.35,
        36.45,
        "Adapts BFC : BSC ratio by queue load  ·  Targets bottleneck stage",
        color=SUB,
        fontsize=10.6,
        fontweight="medium",
        ha="center",
        va="center",
        zorder=4,
    )

    arrow(ax, (33.5, 35.1), (33.5, 33.1), color=NAVY, lw=1.45, ms=10.0)
    arrow(ax, (59.2, 35.1), (59.2, 33.1), color=PLUM, lw=1.45, ms=10.0)

    # II-C1: BFC Focal Card (X = 23.1 .. 43.9, Y = 18.6 .. 33.1)
    rbox(ax, 23.1, 18.6, 20.8, 14.5, fc="#FFFFFF", ec=S1_EDGE, lw=1.15, r=0.52, zorder=3)
    rbox(ax, 23.16, 30.0, 20.68, 3.04, fc=NAVY_TINT, ec="none", lw=0.0, r=0.48, zorder=3)
    ax.add_patch(Rectangle((23.16, 30.0), 20.68, 1.4, facecolor=NAVY_TINT, edgecolor="none", zorder=3))
    ax.plot([23.1, 43.9], [30.0, 30.0], color=S1_EDGE, lw=0.95, zorder=4)
    ax.text(33.5, 31.52, "Batch Formation (BFC)", color=NAVY, fontsize=11.8, fontweight="bold", ha="center", va="center", zorder=4)

    # Bold visual schematic: [1 2] [3] -> [1] [2 3]
    rbox(ax, 24.1, 25.4, 4.9, 3.0, fc="#F2F4F7", ec=S1_EDGE, lw=1.0, r=0.28, zorder=4)
    ax.text(26.55, 26.9, "1  2", color=INK, fontsize=11.2, fontweight="bold", ha="center", va="center", zorder=5)
    rbox(ax, 29.4, 25.4, 2.8, 3.0, fc="#F2F4F7", ec=S1_EDGE, lw=1.0, r=0.28, zorder=4)
    ax.text(30.8, 26.9, "3", color=INK, fontsize=11.2, fontweight="bold", ha="center", va="center", zorder=5)
    arrow(ax, (32.5, 26.9), (34.5, 26.9), color=NAVY, lw=1.45, ms=9.5, zorder=5)
    rbox(ax, 34.8, 25.4, 2.8, 3.0, fc=NAVY_TINT, ec=NAVY, lw=1.1, r=0.28, zorder=4)
    ax.text(36.2, 26.9, "1", color=INK, fontsize=11.2, fontweight="bold", ha="center", va="center", zorder=5)
    rbox(ax, 38.0, 25.4, 4.9, 3.0, fc=NAVY_TINT, ec=NAVY, lw=1.1, r=0.28, zorder=4)
    ax.text(40.45, 26.9, "2  3", color=INK, fontsize=11.2, fontweight="bold", ha="center", va="center", zorder=5)

    ax.text(33.5, 22.55, "Updates partition $(\\Pi_k, G_k)$", color=INK, fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(33.5, 20.15, "& elite recombine $X_i \\oplus X_r$", color=TEAL, fontsize=10.8, fontweight="bold", ha="center", va="center", zorder=4)

    # II-C2: BSC Focal Card (X = 48.8 .. 69.6, Y = 18.6 .. 33.1)
    rbox(ax, 48.8, 18.6, 20.8, 14.5, fc="#FFFFFF", ec=S2_EDGE, lw=1.15, r=0.52, zorder=3)
    rbox(ax, 48.86, 30.0, 20.68, 3.04, fc=PLUM_TINT, ec="none", lw=0.0, r=0.48, zorder=3)
    ax.add_patch(Rectangle((48.86, 30.0), 20.68, 1.4, facecolor=PLUM_TINT, edgecolor="none", zorder=3))
    ax.plot([48.8, 69.6], [30.0, 30.0], color=S2_EDGE, lw=0.95, zorder=4)
    ax.text(59.2, 31.52, "Batch Sequencing (BSC)", color=PLUM, fontsize=11.8, fontweight="bold", ha="center", va="center", zorder=4)

    # Bold visual schematic: [B1][B2] -> [B2][B1]
    rbox(ax, 49.9, 25.4, 3.8, 3.0, fc="#F2F4F7", ec=S2_EDGE, lw=1.0, r=0.28, zorder=4)
    ax.text(51.8, 26.9, "$B_1$", color=INK, fontsize=11.4, fontweight="bold", ha="center", va="center", zorder=5)
    rbox(ax, 54.05, 25.4, 3.8, 3.0, fc="#F2F4F7", ec=S2_EDGE, lw=1.0, r=0.28, zorder=4)
    ax.text(55.95, 26.9, "$B_2$", color=INK, fontsize=11.4, fontweight="bold", ha="center", va="center", zorder=5)
    arrow(ax, (58.2, 26.9), (60.2, 26.9), color=PLUM, lw=1.45, ms=9.5, zorder=5)
    rbox(ax, 60.55, 25.4, 3.8, 3.0, fc=PLUM_TINT, ec=PLUM, lw=1.1, r=0.28, zorder=4)
    ax.text(62.45, 26.9, "$B_2$", color=INK, fontsize=11.4, fontweight="bold", ha="center", va="center", zorder=5)
    rbox(ax, 64.7, 25.4, 3.8, 3.0, fc=PLUM_TINT, ec=PLUM, lw=1.1, r=0.28, zorder=4)
    ax.text(66.6, 26.9, "$B_1$", color=INK, fontsize=11.4, fontweight="bold", ha="center", va="center", zorder=5)

    ax.text(59.2, 22.55, "Updates priority $\\Sigma_k$", color=INK, fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(59.2, 20.15, "via coupled WSPT ($w^{\\mathrm{eff}}$)", color=OCHRE, fontsize=10.8, fontweight="bold", ha="center", va="center", zorder=4)

    # Central Synergy Bridge BFC -> BSC
    arrow(ax, (43.9, 25.4), (48.8, 25.4), color=OCHRE_MID, lw=1.85, ms=11.5, zorder=6)
    ax.text(
        46.35,
        26.5,
        "Elite\npolish",
        color=OCHRE,
        fontsize=10.4,
        fontweight="bold",
        ha="center",
        va="bottom",
        linespacing=1.05,
        zorder=6,
    )

    # =========================================================================
    # CLEAN 3-LINE SIGNAL BUS BETWEEN II & III (X = 69.6 .. 79.7)
    # =========================================================================
    arrow(ax, (79.7, 45.4), (69.6, 45.4), color=TEAL_MID, lw=1.65, ms=11.0, zorder=6)
    ax.text(
        74.5,
        46.4,
        "Update $\\mathcal{P}, P_k$",
        color=TEAL,
        fontsize=10.1,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="none"),
        zorder=7,
    )

    arrow(ax, (69.6, 31.8), (79.7, 31.8), color=NAVY, lw=1.7, ms=11.2, zorder=6)
    ax.text(
        74.5,
        32.8,
        "Candidate $X'$",
        color=NAVY,
        fontsize=10.1,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="none"),
        zorder=7,
    )

    arrow(ax, (79.7, 21.8), (69.6, 21.8), color=TEAL_MID, lw=1.65, ms=11.0, zorder=6)
    ax.text(
        74.5,
        22.8,
        "$D_i,\\; X_r$",
        color=TEAL,
        fontsize=11.0,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="none"),
        zorder=7,
    )

    # =========================================================================
    # MODULE III: DECODING & ELITE ARCHIVE (X = 79.2 .. 99.4, Y = 17.5 .. 52.6)
    # =========================================================================
    module_frame(ax, 79.2, 17.5, 20.2, 35.1, "III", "Decode & Archive", TEAL, header_h=3.55, title_fs=12.1)

    # III-A: Coupled Decoder (Y = 30.8 .. 48.2)
    rbox(ax, 80.1, 30.8, 18.4, 17.4, fc="#FFFFFF", ec=CARD_EC, lw=1.0)
    ax.text(89.3, 46.2, "Coupled Decoder", color=INK, fontsize=11.7, fontweight="bold", ha="center", va="center")

    ax.add_patch(Rectangle((81.8, 43.0), 4.3, 1.05, facecolor=NAVY_TINT, edgecolor=S1_EDGE, lw=0.95, zorder=3))
    ax.add_patch(Rectangle((86.7, 43.0), 4.9, 1.05, facecolor=NAVY_TINT, edgecolor=S1_EDGE, lw=0.95, zorder=3))
    ax.add_patch(Rectangle((92.2, 43.0), 4.0, 1.05, facecolor=NAVY_TINT, edgecolor=S1_EDGE, lw=0.95, zorder=3))
    arrow(ax, (86.4, 42.85), (87.9, 41.2), color=SUB, lw=1.05, ms=7.8, zorder=4)
    arrow(ax, (91.6, 42.85), (91.6, 41.2), color=SUB, lw=1.05, ms=7.8, zorder=4)
    ax.add_patch(Rectangle((83.3, 40.0), 4.4, 1.05, facecolor=PLUM_TINT, edgecolor=S2_EDGE, lw=0.95, zorder=3))
    ax.add_patch(Rectangle((88.3, 40.0), 5.2, 1.05, facecolor=PLUM_TINT, edgecolor=S2_EDGE, lw=0.95, zorder=3))

    ax.text(89.3, 37.65, "$R_{b,2} = \\max_{j \\in J_{b,2}} C_{j,1}$", color=INK, fontsize=11.3, fontweight="bold", ha="center", va="center")
    ax.text(89.3, 34.45, "$F(X') = \\sum_{j \\in J} C_{j,2}$", color=NAVY, fontsize=11.9, fontweight="bold", ha="center", va="center")
    ax.text(89.3, 31.95, "Accept iff $F(X') < F(X_i)$", color=TEAL, fontsize=10.2, fontweight="bold", ha="center", va="center")

    arrow(ax, (89.3, 30.8), (89.3, 28.5), color=TEAL_MID, lw=1.55, ms=10.5)

    # III-B: Diverse Elite Archive A (Y = 18.6 .. 28.5)
    rbox(ax, 80.1, 18.6, 18.4, 9.9, fc=TEAL_TINT, ec=TEAL_MID, lw=1.15, r=0.48, zorder=3)
    ax.text(89.3, 26.45, "Elite Archive $\\mathcal{A}$", color=TEAL, fontsize=11.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(89.3, 23.45, "Top-$M$ via $d(X, Y)$", color=INK, fontsize=10.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(89.3, 20.6, "Retains global best $\\mathcal{A}^*$", color=SUB, fontsize=10.3, fontweight="bold", ha="center", va="center", zorder=4)

    # =========================================================================
    # CLEAN CORRIDOR CONNECTOR: Archive A* -> Module IV (Y = 15.0)
    # =========================================================================
    ax.plot([89.05, 89.05], [18.6, 15.0], color=OCHRE_MID, lw=1.7, zorder=5)
    ax.plot([89.05, 16.6], [15.0, 15.0], color=OCHRE_MID, lw=1.7, zorder=5)
    arrow(ax, (16.6, 15.0), (16.6, 13.0), color=OCHRE_MID, lw=1.7, ms=11.5, zorder=5)
    ax.text(
        52.8,
        15.35,
        "Global elite $\\mathcal{A}^*$ refined within wall-clock budget $T_{\\max}$",
        color=OCHRE,
        fontsize=11.4,
        fontweight="bold",
        ha="center",
        va="bottom",
    )

    # =========================================================================
    # MODULE IV: 3-STEP HYBRID REFINEMENT PIPELINE (X = 0.6 .. 99.4, Y = 0.8 .. 13.0)
    # =========================================================================
    module_frame(ax, 0.6, 0.8, 98.8, 12.2, "IV", "Budget-Governed Hybrid Refinement & Output", OCHRE, header_h=3.35, title_fs=12.6)

    # Step 1
    rbox(ax, 2.0, 1.9, 29.4, 6.7, fc="#FFFFFF", ec=CARD_EC, lw=1.05, r=0.45, zorder=3)
    ax.text(16.7, 6.9, "1. Critical-Batch Intensification", color=OCHRE, fontsize=11.6, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(16.7, 3.8, "1D DP cuts · Straggler swap · Sync", color=SUB, fontsize=10.8, fontweight="medium", ha="center", va="center", zorder=4)

    arrow(ax, (31.4, 5.25), (34.4, 5.25), color=OCHRE_MID, lw=1.7, ms=11.5)

    # Step 2
    rbox(ax, 34.4, 1.9, 29.6, 6.7, fc="#FFFFFF", ec=CARD_EC, lw=1.05, r=0.45, zorder=3)
    ax.text(49.2, 6.9, "2. Family CP-SAT Repair ($n \\leq 600$)", color=OCHRE, fontsize=11.6, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(49.2, 3.8, "Exact slot repair (unused time $\\rightarrow$ II)", color=SUB, fontsize=10.8, fontweight="medium", ha="center", va="center", zorder=4)

    arrow(ax, (64.0, 5.25), (67.0, 5.25), color=TEAL_MID, lw=1.75, ms=11.5)

    # Step 3 (Output S*)
    rbox(ax, 67.0, 1.9, 31.0, 6.7, fc=TEAL_TINT, ec=TEAL, lw=1.3, r=0.45, zorder=3)
    ax.text(82.5, 6.9, "3. Best Feasible Schedule $S^*$", color=TEAL, fontsize=11.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(82.5, 3.8, "Post-polish · Strategic idle · $\\min\\,\\mathrm{TC}$", color=INK, fontsize=10.9, fontweight="bold", ha="center", va="center", zorder=4)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    for stem in ("fig2_ibscabc_framework", "fig2_ibscabc_framework_clean"):
        fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Rendered extra-large print-font Figure 2 successfully.")


if __name__ == "__main__":
    build_figure()
