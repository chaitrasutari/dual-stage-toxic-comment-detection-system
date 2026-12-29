"""Draw the threshold trade-off figure from the held-out evaluation.

Run demo/evaluate_holdout.py first; this reads its CSV so the figure can never
drift from the measurement.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = HERE / "holdout_metrics.csv"
OUT = HERE / "threshold_tradeoff.png"

# Validated categorical slots 1, 2 and 3 on a white surface.
COLOURS = {"precision": "#257de0", "recall": "#f47230", "f1": "#00b894"}
LABELS = {"precision": "Precision", "recall": "Recall", "f1": "F1"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    data = pd.read_csv(METRICS)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # The three lines converge at the right, so each is labelled where it is
    # clearly separated instead of at its end. Direct labels stand in for a
    # legend, which the palette's contrast warning requires.
    label_at = {"recall": (0.20, 14), "precision": (0.55, -16), "f1": (0.40, 12)}
    for column in ("precision", "recall", "f1"):
        ax.plot(data["threshold"], data[column], linewidth=2,
                color=COLOURS[column], solid_capstyle="round")
        x_at, dy = label_at[column]
        y_at = float(data.loc[data["threshold"].sub(x_at).abs().idxmin(), column])
        ax.annotate(LABELS[column], (x_at, y_at), xytext=(0, dy),
                    textcoords="offset points", color=COLOURS[column],
                    fontsize=10.5, ha="center", fontweight="bold")

    best = data.loc[data["f1"].idxmax()]
    ax.scatter([best["threshold"]], [best["f1"]], s=36, zorder=5,
               color=COLOURS["f1"], edgecolor="white", linewidth=2)
    # A leader line into empty space, rather than text laid over the curves.
    ax.annotate(f"best F1 {best['f1']:.2f}\nat threshold {best['threshold']:.2f}",
                xy=(best["threshold"], best["f1"]), xytext=(0.70, 0.14),
                textcoords="data", ha="left", va="center", color=MUTED, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=GRID, linewidth=1.2,
                                shrinkA=2, shrinkB=6))

    ax.set_xlabel("Stage 1 threshold", color=MUTED, fontsize=10)
    ax.set_ylabel("Score on the toxic class", color=MUTED, fontsize=10)
    ax.set_xlim(0.03, 0.97)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)

    # Title and subtitle in axes coordinates, so they stack without colliding.
    ax.text(0, 1.16, "Lowering the threshold buys recall and costs precision",
            transform=ax.transAxes, color=TEXT, fontsize=13.5, fontweight="bold",
            ha="left", va="bottom")
    ax.text(0, 1.05,
            "Stage 1 on 63,978 held-out Jigsaw test comments, 9.8% of them toxic",
            transform=ax.transAxes, color=MUTED, fontsize=9.5, ha="left", va="bottom")

    fig.tight_layout()
    fig.savefig(OUT, facecolor="white", bbox_inches="tight")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
