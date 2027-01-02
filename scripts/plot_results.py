"""Draw docs/results.png from results/metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {
    "original_recipe": ("Original model", "#f47230"),
    "shipped_probe": ("Current model", "#257de0"),
    "unseen_source": ("Current recipe, never trained on that engine", "#00b894"),
}


def main() -> None:
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
    panels = [("fake", "Fakes caught (higher is better)", list(SERIES)),
              ("real", "Real speech wrongly flagged (lower is better)", ["original_recipe", "shipped_probe"])]
    for ax, (side, title, runs) in zip(axes, panels, strict=True):
        groups = list(m["original_recipe"]["clean"][side])
        width = 0.8 / len(runs)
        for j, run in enumerate(runs):
            label, color = SERIES[run]
            values = [m[run]["clean"][side][g]["rate"] * 100 for g in groups]
            x = [i + (j - (len(runs) - 1) / 2) * width for i in range(len(groups))]
            ax.bar(x, values, width=width - 0.03, color=color, label=label, zorder=2)
            for xi, v in zip(x, values, strict=True):
                ax.text(xi, v + 2, f"{v:.0f}%", ha="center", fontsize=7.5, color=INK)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=12)
        ax.set_xticks(range(len(groups)), groups, color=INK)
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)], color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", ncols=3, frameon=False,
               bbox_to_anchor=(0.04, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = ROOT / "docs" / "results.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
