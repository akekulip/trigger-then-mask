"""Generate clean, uncluttered publication figures (PDF + 300-DPI PNG) for Trigger-then-Mask.
Style: boxed 4-sided axes, inward-facing ticks, subtle dotted gridlines, flat thin legends,
cohesive muted palette, zero floating commentary boxes, and zero crowded value labels over bars.
All numbers match the verified simulation CSVs in results/.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(_BASE_DIR, "figures") if os.path.basename(_BASE_DIR) != "figures" else _BASE_DIR
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.5,
    "axes.linewidth": 0.78,
    "axes.edgecolor": "#222222",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.72,
    "ytick.major.width": 0.72,
    "legend.fontsize": 8.0,
    "legend.fancybox": False,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "#333333",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": ":",
    "grid.color": "#888888",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# Cohesive muted, colorblind-safe publication palette
C_TEAL  = "#0E7C7B"   # Deep slate teal (100 ms SONiC / primary ours)
C_BLUE  = "#2563A6"   # Steel cobalt (20 ms fast path / REPS)
C_AMBER = "#E08E26"   # Warm ochre (SpraySense)
C_RED   = "#D6453A"   # Muted vermilion (Walsh / 007 / fault)
C_GRAY  = "#7B8794"   # Neutral slate (Oblivious / NetBouncer 100k)
C_SLATE = "#B8C2CC"   # Light slate (NetBouncer 1k)
C_INK   = "#1E293B"   # Crisp slate ink


def style_legend(leg):
    leg.get_frame().set_linewidth(0.65)
    return leg


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf & .png")


def make_fig1_cancellation():
    """Fig 1: Adaptive-Spraying Weight Cancellation vs. Binary Masking (htsim_uec 400G)."""
    fig, ax = plt.subplots(figsize=(6.4, 2.85))
    modes = [
        "Baseline\n($\\epsilon=0$)",
        "Partial WCMP\n($\\epsilon=0.40$)",
        "1 Leftover Slot\n($\\epsilon=0.99$)",
        "Binary Mask $G_{-0}$\n($\\epsilon=1.00$)"
    ]
    x = np.arange(len(modes))
    w = 0.24
    oblv = [0.980, 0.660, 0.040, 0.000]
    reps = [1.000, 0.810, 0.070, 0.000]
    bmap = [0.990, 0.960, 0.460, 0.000]
    expected = [1.000, 0.600, 0.031, 0.000]

    ax.bar(x - w, oblv, w, label="Oblivious", color=C_GRAY, edgecolor=C_INK, linewidth=0.65)
    ax.bar(x,     reps, w, label="UEC REPS", color=C_BLUE, edgecolor=C_INK, linewidth=0.65)
    ax.bar(x + w, bmap, w, label="NoTrim Bitmap", color=C_RED, edgecolor=C_INK, linewidth=0.65)

    for xi, exp_v in zip(x, expected):
        ax.hlines(exp_v, xi - 1.55 * w, xi + 1.55 * w, colors=C_INK, linestyles="--", linewidth=1.25,
                  label="Expected WCMP share" if xi == 0 else None)

    ax.set_ylabel("Masked Spine Traffic Share\n(Relative to Uniform $1/S$)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0, 1.15)
    style_legend(ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=4, fontsize=7.6))
    save_fig(fig, "fig1_cancellation")


def make_fig2_overhead():
    """Fig 2: Collective, LLM Step, and RoCEv2 Packet-Level Slowdown (140 uet-htsim runs)."""
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 2.95))

    # (a) UEC G_{-s} slowdown at 75-81% load vs 100% saturation
    ax = axes[0]
    cats = ["S=8\n75% Load", "S=16\n81% Load", "S=8\n100% Sat.", "S=16\n100% Sat."]
    x = np.arange(len(cats))
    w = 0.34
    reps_u0 = [0.01, 0.02, 12.91, 5.43]
    bmap_u0 = [0.00, 0.01, 11.08, 5.64]
    ax.bar(x - w/2, reps_u0, w, label="UEC REPS ($G_{-s}$ u0)", color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(x + w/2, bmap_u0, w, label="Bitmap+SLEEK ($G_{-s}$ u0)", color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.hlines(14.29, 2 - w, 2 + w, colors=C_RED, linestyles="--", lw=1.25, label="Capacity bound $1/(S-1)$")
    ax.hlines(6.67,  3 - w, 3 + w, colors=C_RED, linestyles="--", lw=1.25)
    ax.set_title("(a) UEC $G_{-s}$ slowdown ($S=8, 16$)")
    ax.set_ylabel("CCT Slowdown vs. Static $G_{\\mathrm{all}}$ (%)")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0, 18.0)
    style_legend(ax.legend(loc="upper left", fontsize=7.2))

    # (b) Interleaved 4-Step LLM Training + Walsh comparison
    ax = axes[1]
    cats_b = ["LLM Steps\n(REPS)", "LLM Steps\n(Bitmap)", "Ring 100%\n(REPS)", "Ring 100%\n(REPS-Leg)"]
    xb = np.arange(len(cats_b))
    ours_u0  = [0.18, 0.60, 3.41, 1.31]
    ours_all = [0.94, 0.72, 6.34, 11.93]
    walsh    = [0.0,  0.0, 18.68, 30.91]
    ax.bar(xb[:2] - 0.17, ours_u0[:2],  0.30, label="Targeted u0 ($G_{-s}$ / $-40\\%$)", color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[:2] + 0.17, ours_all[:2], 0.30, label="Whole-fabric ALL", color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[2:] - 0.25, ours_u0[2:],  0.23, color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[2:],        ours_all[2:], 0.23, color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[2:] + 0.25, walsh[2:],    0.23, label="Symmetric Walsh ($\\pm 20\\%$)", color=C_RED, edgecolor=C_INK, lw=0.6)
    ax.set_title("(b) Interleaved LLM steps & Walsh")
    ax.set_xticks(xb); ax.set_xticklabels(cats_b)
    ax.set_ylim(0, 35.0)
    style_legend(ax.legend(loc="upper left", fontsize=7.1))

    # (c) RoCEv2 + DCQCN + Lossless PFC (GBN vs reorder-tolerant OOO receiver)
    ax = axes[2]
    cats_c = ["S=8 75%\n(GBN)", "S=8 75%\n(OOO)", "S=16 81%\n(GBN)", "S=16 81%\n(OOO)"]
    xc = np.arange(len(cats_c))
    g_u0  = [-1.57, -1.57, -0.93, -1.11]
    g_all = [ 0.13, -0.90,  1.14,  1.14]
    w_all = [10.38, 10.67,  0.62,  0.75]
    ax.bar(xc - 0.24, g_u0,  0.23, label="$G_{-s}$ u0 (5 ms)", color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.bar(xc,        g_all, 0.23, label="$G_{-s}$ ALL (5 ms)", color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(xc + 0.24, w_all, 0.23, label="Walsh $\\pm 20\\%$ (2 ms)", color=C_RED, edgecolor=C_INK, lw=0.6)
    ax.axhline(0, color=C_INK, lw=0.75)
    ax.set_title("(c) RoCEv2 + DCQCN + PFC")
    ax.set_xticks(xc); ax.set_xticklabels(cats_c)
    ax.set_ylim(-2.8, 13.0)
    style_legend(ax.legend(loc="upper right", fontsize=7.1))

    fig.tight_layout()
    save_fig(fig, "fig2_overhead")


def make_fig3_literature():
    """Fig 3: Faithful Head-to-Head Comparison vs. Prior Paradigms (same models in both panels)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.55), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # (a) Exact Localization Accuracy across 5 silent-fault regimes (matched against summary_literature_benchmark.csv)
    scens = ["Uplink\n0.5%", "Uplink\n0.1%", "Uplink\n0.03%", "Downlink\n0.1%", "Internal\nSpine 0"]
    x = np.arange(len(scens))
    w = 0.132
    ours100 = [100.0, 100.0, 100.0, 100.0, 100.0]
    ours20  = [100.0, 100.0,  20.0, 100.0, 100.0]
    ss      = [ 94.0,  98.0,  57.5,  96.0,  95.0]
    nb100k  = [ 97.0,  94.5,  19.0,  94.5,  97.5]
    nb1k    = [ 13.5,   4.0,   1.0,   2.0,   0.0]
    z007    = [  0.0,   0.0,   0.0,   0.0,   0.0]

    ax1.bar(x - 2.5*w, ours100, w, label="Ours (100 ms SONiC, 0 P4)", color=C_TEAL, edgecolor=C_INK, lw=0.55)
    ax1.bar(x - 1.5*w, ours20,  w, label="Ours (20 ms Fast, 0 P4)", color=C_BLUE, edgecolor=C_INK, lw=0.55)
    ax1.bar(x - 0.5*w, ss,      w, label="SpraySense (P4, JSQ2)", color=C_AMBER, edgecolor=C_INK, lw=0.55, hatch="//")
    ax1.bar(x + 0.5*w, nb100k,  w, label="NetBouncer (100k probes, bidir)", color=C_GRAY, edgecolor=C_INK, lw=0.55)
    ax1.bar(x + 1.5*w, nb1k,    w, label="NetBouncer (1k probes, bidir)", color=C_SLATE, edgecolor=C_INK, lw=0.55)
    ax1.bar(x + 2.5*w, z007,    w, label="007 Alg. 1 (Sprayed)", color=C_RED, edgecolor=C_INK, lw=0.55)
    ax1.set_ylabel("Exact Fault Localization (%)")
    ax1.set_xticks(x); ax1.set_xticklabels(scens)
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Silent-fault localization (8$\\times$8 400G Clos, mean-4 bursts)")

    # (b) False Alarm Rate across the exact same 6 models (no model swapping!)
    nulls = ["Healthy\nControl", "Global 1.9x\nLoss Shift", "Unknown 5%\nDLB Skew"]
    xn = np.arange(len(nulls))
    w2 = 0.125
    f_o100   = [0.0,  1.0,   0.0]
    f_o20    = [0.0,  0.0,   0.0]
    f_ss     = [6.0, 58.0, 100.0]
    f_nb100k = [2.0, 30.5,   2.0]
    f_nb1k   = [3.5,  6.0,   3.5]
    f_007    = [2.5,  0.0,   2.5]

    ax2.bar(xn - 2.5*w2, f_o100,   w2, color=C_TEAL, edgecolor=C_INK, lw=0.55)
    ax2.bar(xn - 1.5*w2, f_o20,    w2, color=C_BLUE, edgecolor=C_INK, lw=0.55)
    ax2.bar(xn - 0.5*w2, f_ss,     w2, color=C_AMBER, edgecolor=C_INK, lw=0.55, hatch="//")
    ax2.bar(xn + 0.5*w2, f_nb100k, w2, color=C_GRAY, edgecolor=C_INK, lw=0.55)
    ax2.bar(xn + 1.5*w2, f_nb1k,   w2, color=C_SLATE, edgecolor=C_INK, lw=0.55)
    ax2.bar(xn + 2.5*w2, f_007,    w2, color=C_RED, edgecolor=C_INK, lw=0.55)
    ax2.axhline(5.0, color=C_INK, linestyle="--", lw=1.1, label="5% FWER limit")
    ax2.set_ylabel("False Alarm Rate (%)")
    ax2.set_xticks(xn); ax2.set_xticklabels(nulls)
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) Healthy, shift, and weight-skew false alarms")

    # Unified shared legend cleanly centered across both panels
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    style_legend(fig.legend(
        handles1 + handles2, labels1 + labels2,
        loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, fontsize=7.6
    ))
    fig.subplots_adjust(bottom=0.28, wspace=0.24)
    save_fig(fig, "fig3_literature")


def make_fig4_sensitivity():
    """Fig 4: 5-Panel Parameter Sensitivity Curves (balanced 2-row layout, zero floating boxes)."""
    fig = plt.figure(figsize=(10.4, 4.75))
    gs = GridSpec(2, 6, figure=fig, hspace=0.46, wspace=0.72)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 1:3])
    ax_e = fig.add_subplot(gs[1, 3:5])

    # (a) Severity curve
    dps = [0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 0.50]
    ex20  = [0.0,  0.0,  15.0,  77.5, 100.0, 100.0, 100.0]
    ex100 = [5.0, 80.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    ax_a.plot(dps, ex100, "o-", color=C_TEAL, lw=1.7, ms=4.8, mec=C_INK, mew=0.5, label="100 ms (8.8 s)")
    ax_a.plot(dps, ex20,  "s--", color=C_BLUE, lw=1.7, ms=4.6, mec=C_INK, mew=0.5, label="20 ms (1.76 s)")
    ax_a.axvline(0.40, color=C_AMBER, ls=":", lw=1.4, label="SpraySense (0.4%)")
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.01, 0.02, 0.05, 0.10, 0.20, 0.50])
    ax_a.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"], fontsize=7.6)
    ax_a.set_xlabel("Fault Loss Rate $\\delta_p$ (%)")
    ax_a.set_ylabel("Exact Localization (%)")
    ax_a.set_ylim(-5, 108)
    ax_a.set_title("(a) Fault severity")
    style_legend(ax_a.legend(loc="lower right", fontsize=6.7, handlelength=1.8))

    # (b) Burst length B
    Bs = [1, 2, 4, 8, 16, 32]
    b_ex  = [100.0, 100.0, 100.0, 91.2, 33.8, 11.2]
    b_far = [0.0,   0.0,   0.0,   0.0,  0.0,  0.0]
    ax_b.plot(Bs, b_ex,  "o-", color=C_BLUE, lw=1.7, ms=4.8, mec=C_INK, mew=0.5, label="Exact ID (0.1%, 20 ms)")
    ax_b.plot(Bs, b_far, "^--", color=C_RED, lw=1.5, ms=4.8, mec=C_INK, mew=0.5, label="False Alarm Rate")
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(Bs); ax_b.set_xticklabels([str(b) for b in Bs])
    ax_b.set_xlabel("Mean Burst Length $B$ (pkts)")
    ax_b.set_ylabel("Percentage (%)")
    ax_b.set_ylim(-5, 108)
    ax_b.set_title("(b) Burst tolerance")
    style_legend(ax_b.legend(loc="center left", fontsize=7.0))

    # (c) Fabric Utilization rho
    rhos = [25, 50, 75, 90, 95]
    r_ex  = [66.2, 98.8, 100.0, 100.0, 100.0]
    r_far = [0.0,  0.0,  0.0,   0.0,   0.0]
    ax_c.plot(rhos, r_ex,  "o-", color=C_TEAL, lw=1.7, ms=4.8, mec=C_INK, mew=0.5, label="Exact ID ($S=8$, 20 ms)")
    ax_c.plot(rhos, r_far, "^--", color=C_RED, lw=1.5, ms=4.8, mec=C_INK, mew=0.5, label="False Alarm Rate")
    ax_c.set_xlabel("Fabric Utilization $\\rho$ (%)")
    ax_c.set_ylabel("Percentage (%)")
    ax_c.set_ylim(-5, 108)
    ax_c.set_title("(c) Fabric utilization")
    style_legend(ax_c.legend(loc="center right", fontsize=7.0))

    # (d) Spine Radix Scaling S = 8, 16, 32
    Ss = [8, 16, 32]
    s_ex  = [100.0, 98.3, 92.5]
    s_far = [0.0,   1.7,  0.0]
    ax_d.plot(Ss, s_ex,  "o-", color=C_BLUE, lw=1.7, ms=5.0, mec=C_INK, mew=0.5, label="Exact ID ($\\delta_p=0.1\\%$)")
    ax_d.plot(Ss, s_far, "^--", color=C_RED, lw=1.5, ms=5.0, mec=C_INK, mew=0.5, label="False Alarm Rate")
    ax_d.set_xscale("log", base=2)
    ax_d.set_xticks(Ss); ax_d.set_xticklabels(["8", "16", "32"])
    ax_d.set_xlabel("Spine Radix $S$ (spines)")
    ax_d.set_ylabel("Percentage (%)")
    ax_d.set_ylim(-5, 108)
    ax_d.set_title("(d) Spine radix scaling")
    style_legend(ax_d.legend(loc="center right", fontsize=7.0))

    # (e) SAI Apply Jitter
    j20  = [0, 3, 6, 10, 15]
    e20  = [98.8, 100.0, 100.0, 98.8, 91.2]
    j100 = [0, 5, 15]
    e100 = [100.0, 100.0, 100.0]
    ax_e.plot(j100, e100, "o-", color=C_TEAL, lw=1.7, ms=4.8, mec=C_INK, mew=0.5, label="100 ms SONiC ($T_{\\mathrm{settle}}=10$ ms)")
    ax_e.plot(j20,  e20,  "s--", color=C_BLUE, lw=1.7, ms=4.6, mec=C_INK, mew=0.5, label="20 ms Fast ($T_{\\mathrm{settle}}=5$ ms)")
    ax_e.axvline(2.0, color=C_INK, ls=":", lw=1.2, label="Reported SONiC ECMP (<2 ms)")
    ax_e.set_xlabel("SAI Apply Jitter $\\sigma_{\\mathrm{SAI}}$ (ms)")
    ax_e.set_ylabel("Exact Localization (%)")
    ax_e.set_ylim(75, 104)
    ax_e.set_title("(e) Switch apply jitter")
    style_legend(ax_e.legend(loc="lower left", fontsize=6.8))

    save_fig(fig, "fig4_sensitivity")


if __name__ == "__main__":
    make_fig1_cancellation()
    make_fig2_overhead()
    make_fig3_literature()
    make_fig4_sensitivity()
    print("ALL 4 CLEAN EVALUATION FIGURES GENERATED.")
