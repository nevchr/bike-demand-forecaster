"""Render a held-out comparison with identical axes and a common identity line."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def predicted_vs_actual(predictions, metrics, path):
    names = {"weekly": "Same hour last week", "ridge": "Ridge regression", "boosted_trees": "Boosted trees"}
    overall = metrics.loc[metrics["segment"].eq("overall")].set_index("method")["mae"]
    limit = 100 * np.ceil(predictions[["actual", *names]].max().max() / 100)
    colors = {False: "#147689", True: "#b75418"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.076, right=0.98, top=0.77, bottom=0.14, wspace=0.14)
    fig.suptitle("Next-hour rentals on the held-out quarter", x=0.076, y=0.96,
                 ha="left", fontsize=19, fontweight="semibold")
    fig.text(0.076, 0.875, f"October–December 2012  •  {len(predictions):,} common target hours",
             fontsize=11, color="#44515b")
    for ax, (method, title) in zip(axes, names.items(), strict=True):
        for rush, points in predictions.groupby("rush"):
            ax.scatter(points["actual"], points[method], color=colors[rush], alpha=0.4,
                       s=11, edgecolors="none")
        ax.plot([0, limit], [0, limit], linewidth=1, color="#323e49", linestyle="--")
        ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal", xlabel="Actual rentals")
        ax.set_title(f"{title}\nMAE {overall[method]:.1f}", loc="left", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Predicted rentals")
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=colors[False], label="Off-peak"),
        Line2D([], [], marker="o", linestyle="none", color=colors[True], label="Rush hour"),
        Line2D([], [], linestyle="--", color="#323e49", label="Exact forecast"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)
