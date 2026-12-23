"""Draws the charts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, SOFT, GRID = "#1d242b", "#5c6873", "#e3e7ea"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "axes.edgecolor": GRID,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 130,
    }
)


def percent(axis):
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def attack_chart(path, networks):
    """``networks`` holds a dictionary of curves, by plan, for each name. One panel for each network."""
    figure, panels = plt.subplots(1, len(networks), figsize=(3.6 * len(networks) + 0.6, 3.7), sharey=True, squeeze=False)
    for panel, (name, curves) in zip(panels[0], networks.items(), strict=True):
        for colour, (plan, curve) in zip(COLOURS, curves.items(), strict=False):
            panel.plot(np.linspace(0, 1, len(curve)), curve, color=colour, linewidth=2, label=plan)
        panel.set_title(name, loc="left", fontsize=11, fontweight="bold")
        panel.set_xlabel("nodes gone")
        panel.set_xlim(0, 1)
        panel.set_ylim(0, 1.02)
        percent(panel.xaxis)
        percent(panel.yaxis)
    panels[0][0].set_ylabel("in the largest piece")
    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False, title="Nodes go by", title_fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.87), w_pad=2)
    figure.savefig(path)
    plt.close(figure)


def spread_chart(path, chances, reaches):
    figure, panel = plt.subplots(figsize=(6.4, 3.8))
    for colour, (name, shares) in zip(COLOURS, reaches.items(), strict=False):
        panel.plot(chances, shares, color=colour, linewidth=2, marker="o", markersize=5, label=name)
    panel.set_xlabel("chance that one node passes it to the next")
    panel.set_ylabel("nodes that hear it, on average")
    panel.set_xlim(0, max(chances))
    panel.set_ylim(0, 1.02)
    percent(panel.xaxis)
    percent(panel.yaxis)
    panel.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
