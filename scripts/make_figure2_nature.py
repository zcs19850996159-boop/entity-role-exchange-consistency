from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#4D4D4D",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

PALETTE = {
    "baseline_dark": "#484878",
    "baseline_mid": "#7884B4",
    "baseline_soft": "#B4C0E4",
    "ours_tiny": "#E4E4F0",
    "ours_base": "#E4CCD8",
    "ours_large": "#F0C0CC",
    "neutral_light": "#D8D8D8",
    "neutral_mid": "#A8A8A8",
    "neutral_dark": "#606060",
    "delta_up": "#2E9E44",
    "delta_down": "#B64342",
    "teal": "#42949E",
    "ink": "#272727",
}

METHODS = ["Single", "Hard swap", "SPO", "Full distill"]
COLORS = {
    "Single": PALETTE["baseline_dark"],
    "Hard swap": PALETTE["ours_base"],
    "SPO": PALETTE["teal"],
    "Full distill": PALETTE["ours_large"],
}

CORE = {
    "Single": {"f1w": 94.5542, "f1w_sd": 0.5433, "swap": 12.3936, "swap_sd": 1.9282,
               "failure": 87.61, "failure_sd": 1.93, "conflicts": 857.7},
    "Hard swap": {"f1w": 95.0464, "f1w_sd": 0.3599, "swap": 99.3531, "swap_sd": 0.5808,
                  "failure": 0.65, "failure_sd": 0.58, "conflicts": 6.3},
    "SPO": {"f1w": 94.6363, "f1w_sd": 0.3246, "swap": 95.1311, "swap_sd": 2.4308,
            "failure": 4.87, "failure_sd": 2.43, "conflicts": 47.7},
    "Full distill": {"f1w": 95.0514, "f1w_sd": 0.1454, "swap": 99.5574, "swap_sd": 0.1179,
                     "failure": 0.44, "failure_sd": 0.12, "conflicts": 4.3},
}

EFF = {
    "Single": {"params": 1.0, "memory": 1.0, "throughput": 1.0},
    "Teacher": {"params": 328.8 / 109.4, "memory": 1398 / 692, "throughput": 141.0 / 418.5},
    "SPO": {"params": 1.0, "memory": 1.0, "throughput": 422.6 / 418.5},
}


def add_panel_label(ax, label: str) -> None:
    ax.text(-0.08, 1.06, label, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left", color=PALETTE["ink"])


def clean_axis(ax) -> None:
    ax.grid(axis="y", color="#E6E8EF", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7, length=3, color="#4D4D4D")


def rounded_box(ax, xy, width, height, text, fc="#FFFFFF", ec="#A8A8A8",
                fontsize=7, weight="normal") -> None:
    patch = FancyBboxPatch(
        xy, width, height, boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=0.8, edgecolor=ec, facecolor=fc, transform=ax.transAxes,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, transform=ax.transAxes,
            ha="center", va="center", fontsize=fontsize, fontweight=weight,
            color=PALETTE["ink"])


def arrow(ax, start, end, color="#606060", rad=0.0) -> None:
    arr = FancyArrowPatch(
        start, end, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=10,
        linewidth=0.9, color=color, connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def panel_a(ax) -> None:
    ax.set_axis_off()
    add_panel_label(ax, "a")
    ax.text(0.00, 1.00, "Role-exchange probe defines a reliability check",
            transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")

    rounded_box(ax, (0.05, 0.64), 0.28, 0.16, "Original view\n(E1, E2)",
                fc="#F4F5FA", ec=PALETTE["baseline_mid"])
    rounded_box(ax, (0.05, 0.30), 0.28, 0.16, "Swapped view\n(E2, E1)",
                fc="#F4F5FA", ec=PALETTE["baseline_mid"])
    rounded_box(ax, (0.48, 0.61), 0.25, 0.20, "Shared\nPubMedBERT",
                fc="#FFFFFF", ec=PALETTE["neutral_mid"], weight="bold")
    rounded_box(ax, (0.48, 0.27), 0.25, 0.20, "Shared\nPubMedBERT",
                fc="#FFFFFF", ec=PALETTE["neutral_mid"], weight="bold")
    rounded_box(ax, (0.80, 0.44), 0.17, 0.18, "align\nrel + dir",
                fc="#FFF4F7", ec=COLORS["Full distill"], weight="bold")

    arrow(ax, (0.33, 0.72), (0.48, 0.72))
    arrow(ax, (0.33, 0.38), (0.48, 0.38))
    arrow(ax, (0.73, 0.70), (0.80, 0.55), color=COLORS["Full distill"], rad=-0.12)
    arrow(ax, (0.73, 0.38), (0.80, 0.50), color=COLORS["Full distill"], rad=0.12)
    arrow(ax, (0.19, 0.64), (0.19, 0.46), color=PALETTE["neutral_mid"])
    ax.text(0.22, 0.55, "marker swap", transform=ax.transAxes,
            fontsize=6.5, color=PALETTE["neutral_dark"], va="center")

    ax.plot([0.48, 0.73], [0.53, 0.53], transform=ax.transAxes,
            linestyle=(0, (2, 2)), color=PALETTE["neutral_mid"], linewidth=0.8)
    ax.text(0.605, 0.50, "same parameters", transform=ax.transAxes,
            fontsize=6.5, color=PALETTE["neutral_dark"], ha="center")
    ax.text(0.05, 0.08, "Inference remains one PubMedBERT forward pass.",
            transform=ax.transAxes, fontsize=7, color=PALETTE["neutral_dark"])


def panel_b(ax) -> None:
    add_panel_label(ax, "b")
    ax.set_title("High F1 can still hide low role consistency", loc="left",
                 fontsize=8, pad=5)
    clean_axis(ax)
    ax.set_xlim(93.8, 95.35)
    ax.set_ylim(0, 104)
    ax.set_xlabel("Weighted-F1 (%)", fontsize=7)
    ax.set_ylabel("Swap+ (%)", fontsize=7)
    ax.set_xticks([94.0, 94.5, 95.0])
    ax.set_yticks([0, 25, 50, 75, 100])

    for method in METHODS:
        d = CORE[method]
        ax.errorbar(d["f1w"], d["swap"], xerr=d["f1w_sd"], yerr=d["swap_sd"],
                    fmt="o", ms=4.8, capsize=2.2, elinewidth=0.8,
                    color=COLORS[method], markeredgecolor="#272727",
                    markeredgewidth=0.35, zorder=3)
    ax.text(CORE["Single"]["f1w"] + 0.08, CORE["Single"]["swap"] - 2.5,
            "Single", fontsize=6.5, color=COLORS["Single"])
    ax.text(CORE["SPO"]["f1w"] - 0.27, CORE["SPO"]["swap"] - 7,
            "SPO", fontsize=6.5, color=COLORS["SPO"])
    ax.text(CORE["Hard swap"]["f1w"] - 0.48, CORE["Hard swap"]["swap"] + 2,
            "Hard swap", fontsize=6.5, color="#7A5265")
    ax.text(CORE["Full distill"]["f1w"] - 0.12, CORE["Full distill"]["swap"] - 8,
            "Full distill", fontsize=6.5, color="#8A5467")
    ax.annotate("same F1 regime,\ndifferent reliability",
                xy=(94.58, 12.4), xytext=(93.95, 42),
                arrowprops=dict(arrowstyle="->", lw=0.7, color=PALETTE["neutral_dark"]),
                fontsize=6.5, color=PALETTE["neutral_dark"])


def panel_c(ax) -> None:
    add_panel_label(ax, "c")
    ax.set_title("Sentence-level conflict proxy collapses under swap-aware training",
                 loc="left", fontsize=8, pad=5)
    clean_axis(ax)
    vals = np.array([CORE[m]["failure"] for m in METHODS])
    errs = np.array([CORE[m]["failure_sd"] for m in METHODS])
    x = np.arange(len(METHODS))
    colors = [COLORS[m] for m in METHODS]
    bars = ax.bar(x, vals, yerr=errs, capsize=2.5, color=colors,
                  edgecolor="#272727", linewidth=0.35, width=0.62,
                  error_kw={"elinewidth": 0.8, "ecolor": "#272727"})
    ax.set_ylabel("1 - Swap+ on gold-positive DDI (%)", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["Single", "Hard\nswap", "SPO", "Full\ndistill"], fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    for bar, method in zip(bars, METHODS):
        val = CORE[method]["failure"]
        ax.text(bar.get_x() + bar.get_width() / 2, val + CORE[method]["failure_sd"] + 2.5,
                f"{val:.2f}", ha="center", va="bottom", fontsize=6.5,
                color=PALETTE["ink"], fontweight="bold")
    ax.text(0.52, 0.94, "mean +/- s.d.; n=3 seeds",
            transform=ax.transAxes, fontsize=6.5, color=PALETTE["neutral_dark"])
    ax.text(0.58, 0.78, "99.49% reduction\nfor full distillation",
            transform=ax.transAxes, fontsize=7, color=PALETTE["delta_down"],
            ha="left", va="center")


def panel_d(ax) -> None:
    add_panel_label(ax, "d")
    ax.set_title("Deployment remains single-encoder", loc="left", fontsize=8, pad=5)
    clean_axis(ax)
    groups = ["Single", "Teacher", "SPO"]
    metrics = ["params", "memory", "throughput"]
    metric_labels = ["Params", "Memory", "Throughput"]
    metric_colors = [PALETTE["neutral_light"], "#AADCA9", "#B4C0E4"]
    x = np.arange(len(groups))
    width = 0.22
    for i, metric in enumerate(metrics):
        vals = [EFF[g][metric] for g in groups]
        ax.bar(x + (i - 1) * width, vals, width=width,
               color=metric_colors[i], edgecolor="#272727", linewidth=0.35,
               label=metric_labels[i])
    ax.axhline(1.0, linestyle=(0, (2, 2)), linewidth=0.8, color=PALETTE["neutral_mid"])
    ax.set_ylabel("Relative to single PubMedBERT", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7)
    ax.set_ylim(0, 3.3)
    ax.set_yticks([0, 1, 2, 3])
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.3)
    ax.text(2, 1.12, "single-pass\nstudent", ha="center", va="bottom",
            fontsize=6.5, color=PALETTE["neutral_dark"])


def make_figure() -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 5.0), constrained_layout=False)
    gs = GridSpec(2, 2, figure=fig, left=0.08, right=0.98, bottom=0.10, top=0.94,
                  wspace=0.32, hspace=0.46)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    panel_d(ax_d)
    return fig


def save_all(fig: plt.Figure, stem: str) -> None:
    base = OUT / stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fig = make_figure()
    save_all(fig, "figure2_reliability_deployment_analysis")
    plt.close(fig)
    print("wrote figure2_reliability_deployment_analysis.{svg,pdf,png}")


if __name__ == "__main__":
    main()
