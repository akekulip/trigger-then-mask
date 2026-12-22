"""Generate camera-ready publication figures (PDF + 300-DPI PNG) for Trigger-then-Mask
styled to match FANcY (SIGCOMM '22) visual design: boxed 4-sided axes, inward-facing ticks,
crisp serif labels, thin flat legends, and the harmonized FANcY color palette
(teal #009090, cobalt #0074B8, amber #FC9000, coral-red #E04838, lime #7BB62D / #E4FCAC, peach #FCE8D4).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(_BASE_DIR, "figures") if os.path.basename(_BASE_DIR) != "figures" else _BASE_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# FANcY (ETH NSG / SIGCOMM '22) clean publication Matplotlib style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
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
    "grid.alpha": 0.30,
    "grid.linestyle": ":",
    "grid.color": "#888888",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# Exact FANcY (SIGCOMM '22) Harmonized Palette
C_TEAL   = "#009090"   # FANcY control-plane teal (primary ours / 100 ms SONiC)
C_BLUE   = "#0074B8"   # FANcY structural cobalt blue (fast path / REPS)
C_AMBER  = "#FC9000"   # FANcY signature amber-orange (highlights / SpraySense)
C_RED    = "#E04838"   # FANcY coral-red (fault / Walsh / 007)
C_LIME   = "#6BA82E"   # FANcY crisp lime-green (clean / Bitmap)
C_GRAY   = "#7A8694"   # Neutral slate (Oblivious / NetBouncer)
C_INK    = "#1A1A1A"   # Crisp black ink
# Pastel fills matching FANcY Figs 1, 4, 6
BG_PEACH = "#FCE8D4"
BG_LIME  = "#E4FCAC"
BG_ICE   = "#E4F0F8"
BG_CORAL = "#FDE2DF"


def style_legend(leg):
    leg.get_frame().set_linewidth(0.65)
    return leg


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf & .png")


def make_fig1_cancellation():
    """Fig 1: Adaptive-Spraying Weight Cancellation Discovery (htsim_uec 400G)."""
    fig, ax = plt.subplots(figsize=(6.8, 3.15))
    modes = [
        "OFF\n($\\epsilon=0$)",
        "Partial WCMP\n($\\epsilon=0.40$)",
        "1 Leftover Slot\n($\\epsilon=0.99$)",
        "Binary Mask $G_{-0}$\n($\\epsilon=1.00$, 0 slots)"
    ]
    x = np.arange(len(modes))
    w = 0.24
    reps = [1.000, 0.810, 0.070, 0.000]
    bmap = [0.990, 0.960, 0.460, 0.000]
    oblv = [0.980, 0.660, 0.040, 0.000]
    expected = [1.000, 0.600, 0.031, 0.000]

    b1 = ax.bar(x - w, oblv, w, label="Oblivious", color=C_GRAY, edgecolor=C_INK, linewidth=0.65)
    b2 = ax.bar(x,     reps, w, label="UEC REPS (Freeze)", color=C_BLUE, edgecolor=C_INK, linewidth=0.65)
    b3 = ax.bar(x + w, bmap, w, label="NoTrim Bitmap", color=C_RED, edgecolor=C_INK, linewidth=0.65)

    for xi, exp_v in zip(x, expected):
        ax.hlines(exp_v, xi - 1.55 * w, xi + 1.55 * w, colors=C_INK, linestyles=":", linewidth=1.35,
                  label="Ideal WCMP share" if xi == 0 else None)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.2f}x" if h > 0 else "0.00x"
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.022, txt,
                    ha="center", va="bottom", fontsize=7.0, color=C_INK)

    ax.annotate("52% canceled (REPS)\n90% canceled (Bitmap!)",
                xy=(1 + w, 1.03), xytext=(1.54, 1.13),
                fontsize=7.6, fontweight="bold", color="#B82C1E",
                bbox=dict(boxstyle="square,pad=0.25", fc=BG_PEACH, ec=C_RED, lw=0.75),
                arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=0.9))
    ax.annotate("15x slot share!",
                xy=(2 + w, 0.54), xytext=(2.05, 0.78),
                fontsize=7.6, fontweight="bold", color="#B82C1E",
                arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=0.9))
    ax.annotate("Exact 0.000x\nacross ALL sprayers",
                xy=(3, 0.09), xytext=(2.55, 0.42),
                fontsize=7.7, fontweight="bold", color="#006666",
                bbox=dict(boxstyle="square,pad=0.26", fc=BG_LIME, ec=C_TEAL, lw=0.8),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=0.9))

    ax.set_ylabel("Masked Spine Traffic Share\n(Relative to Uniform $1/S$)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0, 1.36)
    style_legend(ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, fontsize=7.6))
    ax.set_title("Adaptive-Spraying Weight Cancellation vs. Binary Single-Spine Masking ($G_{-s}$)", pad=25)
    save_fig(fig, "fig1_cancellation")


def make_fig2_overhead():
    """Fig 2: Collective, LLM Step, and RoCEv2 Packet-Level Slowdown (140 uet-htsim runs)."""
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.15))

    # (a) UEC G_{-s} slowdown at realistic 75-81% load vs 100% saturation
    ax = axes[0]
    cats = ["S=8\n75% Load", "S=16\n81% Load", "S=8\n100% Sat.", "S=16\n100% Sat."]
    x = np.arange(len(cats))
    w = 0.34
    reps_u0 = [0.01, 0.02, 12.91, 5.43]
    bmap_u0 = [0.00, 0.01, 11.08, 5.64]
    ax.bar(x - w/2, reps_u0, w, label="UEC REPS ($G_{-s}$ u0)", color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(x + w/2, bmap_u0, w, label="Bitmap+SLEEK ($G_{-s}$ u0)", color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.hlines(14.29, 2 - w, 2 + w, colors=C_RED, linestyles="--", lw=1.25, label="Cap. bound $1/(S-1)$")
    ax.hlines(6.67,  3 - w, 3 + w, colors=C_RED, linestyles="--", lw=1.25)
    ax.text(0, 0.60, "+0.00–0.01%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#006666")
    ax.text(1, 0.60, "+0.01–0.02%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#006666")
    ax.text(2 - w/2 - 0.03, 13.15, "+12.9%", ha="center", va="bottom", fontsize=6.8)
    ax.text(2 + w/2 + 0.06, 11.35, "+11.1%", ha="center", va="bottom", fontsize=6.8)
    ax.text(3 - 0.05, 6.95, "+5.4%", ha="right", va="bottom", fontsize=6.8)
    ax.text(3 + 0.05, 6.95, "+5.6%", ha="left", va="bottom", fontsize=6.8)
    ax.set_title("(a) UEC $G_{-s}$ Slowdown ($S=8, 16$)")
    ax.set_ylabel("CCT Slowdown vs. Static $G_{\\mathrm{all}}$ (%)")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0, 20.5)
    style_legend(ax.legend(loc="upper left", fontsize=7.0))

    # (b) Interleaved 4-Step LLM Training (Suite 3B) + Walsh comparison
    ax = axes[1]
    cats_b = ["LLM Steps\n(REPS)", "LLM Steps\n(Bitmap)", "Ring 100%\n(REPS)", "Ring 100%\n(REPS-Leg)"]
    xb = np.arange(len(cats_b))
    ours_u0  = [0.18, 0.60, 3.41, 1.31]
    ours_all = [0.94, 0.72, 6.34, 11.93]
    walsh    = [0.0,  0.0, 18.68, 30.91]
    ax.bar(xb[:2] - 0.17, ours_u0[:2],  0.30, label="Targeted u0 ($G_{-s}$ / -40%)", color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[:2] + 0.17, ours_all[:2], 0.30, label="Whole-fabric ALL", color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[2:] - 0.25, ours_u0[2:],  0.23, color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[2:],        ours_all[2:], 0.23, color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(xb[2:] + 0.25, walsh[2:],    0.23, label="Symmetric Walsh $\\pm 20\\%$", color=C_RED, edgecolor=C_INK, lw=0.6)
    ax.text(0, 1.5, "+0.18%\n(+0.94%)", ha="center", fontsize=6.5, fontweight="bold", color=C_INK)
    ax.text(1, 1.5, "+0.60%\n(+0.72%)", ha="center", fontsize=6.5, fontweight="bold", color=C_INK)
    for i in range(2, 4):
        ax.text(xb[i] - 0.27, ours_u0[i] + 0.6, f"+{ours_u0[i]:.1f}%", ha="center", fontsize=6.5)
        ax.text(xb[i],        ours_all[i] + 0.6, f"+{ours_all[i]:.1f}%", ha="center", fontsize=6.5)
        ax.text(xb[i] + 0.25, walsh[i] + 0.6, f"+{walsh[i]:.1f}%", ha="center", fontsize=6.6, color="#B82C1E", fontweight="bold")
    ax.set_title("(b) Interleaved LLM Steps & Walsh")
    ax.set_xticks(xb); ax.set_xticklabels(cats_b)
    ax.set_ylim(0, 36.0)
    style_legend(ax.legend(loc="upper left", fontsize=6.9))

    # (c) RoCEv2 + DCQCN + Lossless PFC (Gate 2C)
    ax = axes[2]
    cats_c = ["S=8 75%\n(GBN)", "S=8 75%\n(IRN)", "S=16 81%\n(GBN)", "S=16 81%\n(IRN)"]
    xc = np.arange(len(cats_c))
    g_u0  = [-1.57, -1.57, -0.93, -1.11]
    g_all = [ 0.13, -0.90,  1.14,  1.14]
    w_all = [10.38, 10.67,  0.62,  0.75]
    ax.bar(xc - 0.24, g_u0,  0.23, label="$G_{-s}$ u0 (5 ms)", color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax.bar(xc,        g_all, 0.23, label="$G_{-s}$ ALL (5 ms)", color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax.bar(xc + 0.24, w_all, 0.23, label="Walsh $\\pm 20\\%$ (2 ms)", color=C_RED, edgecolor=C_INK, lw=0.6)
    ax.axhline(0, color=C_INK, lw=0.75)
    ax.text(0.24, 10.7, "+10.4%", ha="center", fontsize=6.7, color="#B82C1E", fontweight="bold")
    ax.text(1.24, 11.0, "+10.7%", ha="center", fontsize=6.7, color="#B82C1E", fontweight="bold")
    ax.text(2.05,  1.5, "+1.1%", ha="center", fontsize=6.5)
    ax.text(3.05,  1.5, "+1.1%", ha="center", fontsize=6.5)
    ax.text(2.38, 5.2, "0 NACKs, 0 Rtx\non all IRN runs!", ha="center",
            fontsize=7.2, fontweight="bold", color=C_INK,
            bbox=dict(boxstyle="square,pad=0.28", fc=BG_LIME, ec=C_TEAL, lw=0.75))
    ax.set_title("(c) RoCEv2 + DCQCN + PFC ($0$ RTOs)")
    ax.set_xticks(xc); ax.set_xticklabels(cats_c)
    ax.set_ylim(-3.2, 13.8)
    style_legend(ax.legend(loc="upper right", fontsize=6.8))

    fig.tight_layout()
    save_fig(fig, "fig2_overhead")


def make_fig3_literature():
    """Fig 3: Head-to-Head Comparison vs. 5 Published Paradigms."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # (a) Exact Localization Accuracy across 5 fault regimes
    scens = ["Uplink\n0.5%", "Uplink\n0.1%", "Uplink\n0.03%", "Downlink\n0.1%", "Internal\nSpine 0"]
    x = np.arange(len(scens))
    w = 0.145
    ours20  = [100.0, 100.0,  20.0, 100.0, 100.0]
    ours100 = [100.0, 100.0, 100.0, 100.0, 100.0]
    ss      = [ 98.5,  99.0,  99.5,  96.0,  99.0]
    nb_ber  = [ 38.5,   4.5,   0.5,   3.5,   0.0]
    z007    = [  0.0,   0.0,   0.0,   0.0,   0.0]

    ax1.bar(x - 2*w, ours100, w, label="Ours (100 ms SONiC, 0 P4)", color=C_TEAL, edgecolor=C_INK, lw=0.6)
    ax1.bar(x - 1*w, ours20,  w, label="Ours (20 ms Fast, 0 P4)", color=C_BLUE, edgecolor=C_INK, lw=0.6)
    ax1.bar(x + 0*w, ss,      w, label="SpraySense* (11-stg Tofino P4)", color=C_AMBER, edgecolor=C_INK, lw=0.6, hatch="//")
    ax1.bar(x + 1*w, nb_ber,  w, label="NetBouncer (64B Optical BER)", color=C_GRAY, edgecolor=C_INK, lw=0.6)
    ax1.bar(x + 2*w, z007,    w, label="007 (Sprayed; 95.5% on ECMP)", color=C_RED, edgecolor=C_INK, lw=0.6)
    ax1.set_ylabel("Exact Fault Localization (%)")
    ax1.set_xticks(x); ax1.set_xticklabels(scens)
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Localization Accuracy (8$\\times$8 400G Clos, Mean-4 Bursts)")
    style_legend(ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.5))

    # (b) False Alarm Rate under Global 1.9x Shift and 5% DLB Weight Skew
    nulls = ["Global 1.9x\nLoss Shift", "5% DLB/WCMP\nWeight Skew"]
    xn = np.arange(len(nulls))
    w2 = 0.145
    f_o100 = [1.0,   0.0]
    f_o20  = [0.0,   0.0]
    f_ss   = [100.0, 100.0]
    f_007  = [98.0,  3.0]
    f_nbf  = [55.5,  4.0]
    ax2.bar(xn - 2*w2, f_o100, w2, color=C_TEAL, edgecolor=C_INK, lw=0.6, label="Ours (100 ms SONiC)")
    ax2.bar(xn - 1*w2, f_o20,  w2, color=C_BLUE, edgecolor=C_INK, lw=0.6, label="Ours (20 ms Fast)")
    ax2.bar(xn + 0*w2, f_ss,   w2, color=C_AMBER, edgecolor=C_INK, lw=0.6, hatch="//", label="SpraySense* (P4)")
    ax2.bar(xn + 1*w2, f_007,  w2, color=C_RED, edgecolor=C_INK, lw=0.6, label="007 (Sprayed)")
    ax2.bar(xn + 2*w2, f_nbf,  w2, color=C_GRAY, edgecolor=C_INK, lw=0.6, label="NetBouncer (Flat)")
    ax2.axhline(5.0, color=C_INK, linestyle="--", lw=1.1, label="5% FWER Limit")
    ax2.text(0 - 1.5*w2, 8.0, "0–1%", ha="center", fontsize=7.5, fontweight="bold", color="#006666")
    ax2.text(1 - 1.5*w2, 8.0, "0.0%", ha="center", fontsize=7.5, fontweight="bold", color="#006666")
    ax2.text(0, 102.5, "100%", ha="center", fontsize=7.5, fontweight="bold", color="#B82C1E")
    ax2.text(1, 102.5, "100%", ha="center", fontsize=7.5, fontweight="bold", color="#B82C1E")
    ax2.set_ylabel("False Alarm Rate (%)")
    ax2.set_xticks(xn); ax2.set_xticklabels(nulls)
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) Shift & Weight-Skew False Alarms")
    style_legend(ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.4))

    fig.subplots_adjust(bottom=0.32, wspace=0.26)
    save_fig(fig, "fig3_literature")


def make_fig4_sensitivity():
    """Fig 4: 4-Panel Parameter Sensitivity Curves (FANcY Fig. 8/10 boxed-axis line style!)."""
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.25))

    # (a) Severity curve
    ax = axes[0, 0]
    dps = [0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 0.50]
    ex20  = [0.0,  0.0,  15.0,  77.5, 100.0, 100.0, 100.0]
    ex100 = [5.0, 80.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    ax.plot(dps, ex100, "o-", color=C_TEAL, lw=1.8, ms=5.2, mec=C_INK, mew=0.5, label="100 ms Stock SONiC (8.8 s)")
    ax.plot(dps, ex20,  "s--", color=C_BLUE, lw=1.8, ms=5.0, mec=C_INK, mew=0.5, label="20 ms Fast Path (1.76 s)")
    ax.axvline(0.50, color=C_AMBER, ls=":", lw=1.4, label="SpraySense min eval (0.5%)")
    ax.set_xscale("log")
    ax.set_xticks(dps); ax.set_xticklabels(["0.01", "0.02", "0.03", "0.05", "0.1", "0.2", "0.5"])
    ax.set_xlabel("Fault Loss Rate $\\delta_p$ (%)")
    ax.set_ylabel("Exact Localization (%)")
    ax.set_ylim(-5, 108)
    ax.set_title("(a) Fault Severity Sensitivity (0% FAR)")
    style_legend(ax.legend(loc="lower right", fontsize=7.4))

    # (b) Burst length B
    ax = axes[0, 1]
    Bs = [1, 2, 4, 8, 16, 32]
    b_ex  = [100.0, 100.0, 100.0, 91.2, 33.8, 11.2]
    b_far = [0.0,   0.0,   0.0,   0.0,  0.0,  0.0]
    ax.plot(Bs, b_ex,  "o-", color=C_BLUE, lw=1.8, ms=5.2, mec=C_INK, mew=0.5, label="Exact ID (Uplink 0.1%, 20 ms)")
    ax.plot(Bs, b_far, "^--", color=C_RED, lw=1.6, ms=5.2, mec=C_INK, mew=0.5, label="False Alarm Rate (0.0% up to B=32)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Bs); ax.set_xticklabels([str(b) for b in Bs])
    ax.set_xlabel("Mean Optical Burst Length $B$ (packets)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-5, 108)
    ax.set_title("(b) Optical Burst Tolerance ($B=1..32$)")
    style_legend(ax.legend(loc="center left", fontsize=7.4))

    # (c) Spine Radix S & Fabric Load rho
    ax = axes[1, 0]
    rhos = [25, 50, 75, 90, 95]
    r_ex = [66.2, 98.8, 100.0, 100.0, 100.0]
    ax.plot(rhos, r_ex, "o-", color=C_TEAL, lw=1.8, ms=5.2, mec=C_INK, mew=0.5, label="Load $\\rho$ ($S=8$, 20 ms, 0% FAR)")
    ax.text(46, 26,
            "Spine Radix Scaling ($\\delta_p=0.1\\%$):\n"
            "• $S=8$  (1.76 s): 100.0% Exact (0.0% FAR)\n"
            "• $S=16$ (3.52 s):  98.3% Exact (1.7% FAR)\n"
            "• $S=32$ (7.04 s):  92.5% Exact (0.0% FAR)",
            fontsize=7.3, bbox=dict(boxstyle="square,pad=0.35", fc=BG_ICE, ec=C_BLUE, lw=0.75))
    ax.set_xlabel("Fabric Utilization $\\rho$ (%)")
    ax.set_ylabel("Exact Localization (%)")
    ax.set_ylim(-5, 108)
    ax.set_title("(c) Utilization & Spine Radix Scaling ($S=8..32$)")
    style_legend(ax.legend(loc="lower right", fontsize=7.4))

    # (d) SAI Apply Jitter
    ax = axes[1, 1]
    j20 = [0, 3, 6, 10, 15]
    e20 = [98.8, 100.0, 100.0, 98.8, 91.2]
    j100 = [0, 5, 15]
    e100 = [100.0, 100.0, 100.0]
    ax.plot(j100, e100, "o-", color=C_TEAL, lw=1.8, ms=5.2, mec=C_INK, mew=0.5, label="100 ms SONiC ($T_{\\mathrm{settle}}=10$ ms)")
    ax.plot(j20,  e20,  "s--", color=C_BLUE, lw=1.8, ms=5.0, mec=C_INK, mew=0.5, label="20 ms Fast ($T_{\\mathrm{settle}}=5$ ms)")
    ax.axvline(2.0, color=C_INK, ls=":", lw=1.2, label="Broadcom SONiC swap (<2 ms)")
    ax.set_xlabel("SAI Apply Jitter $\\sigma_{\\mathrm{SAI}}$ (ms)")
    ax.set_ylabel("Exact Localization (%)")
    ax.set_ylim(75, 104)
    ax.set_title("(d) Switch Apply-Jitter Robustness")
    style_legend(ax.legend(loc="lower left", fontsize=7.3))

    fig.tight_layout()
    save_fig(fig, "fig4_sensitivity")


if __name__ == "__main__":
    make_fig1_cancellation()
    make_fig2_overhead()
    make_fig3_literature()
    make_fig4_sensitivity()
    print("ALL 4 FANCY-STYLED CAMERA-READY FIGURES GENERATED SUCCESSFULLY!")
