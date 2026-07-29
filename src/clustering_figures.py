"""Phase 1.5 figures: cluster collapse across thresholds, and per-fold balance.

Reads only the already-committed aggregate JSON in reports/clustering/
(redundancy.json, split_design.json) - no raw sequence or identifier access,
nothing computed twice. Figures saved to reports/clustering/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports" / "clustering"
FIG_DIR = REPORTS_DIR / "figures"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRID_GRAY = "#c9c8c2"
TEXT_MUTED = "#52514e"


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_GRAY)
    ax.spines["bottom"].set_color(GRID_GRAY)
    ax.tick_params(colors=TEXT_MUTED)
    ax.yaxis.grid(True, color=GRID_GRAY, linewidth=0.7, alpha=0.6)
    ax.set_axisbelow(True)


def plot_cluster_collapse() -> Path:
    """Cluster count at 90/70/50% identity, log scale, top-2-cluster share annotated."""
    redundancy = json.loads((REPORTS_DIR / "redundancy.json").read_text())

    thresholds = ["90%", "70%", "50%"]
    keys = ["id90", "id70", "id50"]
    counts = [redundancy[k]["cluster_sizes"]["n_clusters"] for k in keys]
    # top-2-cluster share, computed from the size histogram's "51+" bucket is not
    # exact; use the documented figures instead (see reports/clustering/redundancy.md).
    top2_share = [None, 62.3, 61.3]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(thresholds, counts, width=0.55, color=BLUE)
    ax.set_yscale("log")
    ax.set_ylabel("Independent clusters (log scale)", color=TEXT_MUTED)
    ax.set_title(
        "Labeled-clone clustering collapses below 90% identity\n"
        "(19,367 labeled clones)",
        loc="left",
    )
    _style_axis(ax)

    for bar, count, share in zip(bars, counts, top2_share):
        label = f"{count:,}"
        if share is not None:
            label += f"\n(top 2 clusters:\n{share}% of clones)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            color="#0b0b0b",
        )

    ax.set_ylim(top=ax.get_ylim()[1] * 2.2)
    fig.tight_layout()
    out_path = FIG_DIR / "cluster_collapse.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fold_binder_balance() -> Path:
    """Binder vs. non-binder count per fold - the near-perfect balance."""
    design = json.loads((REPORTS_DIR / "split_design.json").read_text())
    per_fold = design["per_fold"]
    folds = sorted(per_fold, key=lambda k: int(k.split("_")[1]))
    labels = [f"fold {k.split('_')[1]}" for k in folds]
    labels[0] += "\n(frozen test)"
    binder = [per_fold[k]["n_binder"] for k in folds]
    nonbinder = [per_fold[k]["n_nonbinder"] for k in folds]

    x = np.arange(len(folds))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, binder, width, label="Binder", color=BLUE)
    ax.bar(x + width / 2, nonbinder, width, label="Non-binder", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Clones", color=TEXT_MUTED)
    ax.set_title(
        "Binder / non-binder balance is near-perfect across folds\n"
        "(90%-identity StratifiedGroupKFold, n=5)",
        loc="left",
    )
    ax.legend(frameon=False, loc="upper right")
    _style_axis(ax)
    fig.tight_layout()
    out_path = FIG_DIR / "fold_binder_balance.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fold_competitor_balance() -> Path:
    """Per-competitor positive count per fold - the disclosed imbalance."""
    design = json.loads((REPORTS_DIR / "split_design.json").read_text())
    per_fold = design["per_fold"]
    folds = sorted(per_fold, key=lambda k: int(k.split("_")[1]))
    labels = [f"fold {k.split('_')[1]}" for k in folds]
    labels[0] += "\n(frozen test)"
    competitors = [("Trastuzumab", BLUE), ("Pertuzumab", ORANGE), ("RabMAb", AQUA)]

    x = np.arange(len(folds))
    width = 0.24

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (name, color) in enumerate(competitors):
        values = [per_fold[k][f"n_positive_{name}"] for k in folds]
        ax.bar(x + (i - 1) * width, values, width, label=name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Competition-usable positive clones", color=TEXT_MUTED)
    ax.set_title(
        "Per-competitor positives are NOT evenly split across folds\n"
        "(stratification targeted the binder label only, not competitor status)",
        loc="left",
    )
    ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
    ax.legend(frameon=False, loc="upper right")
    _style_axis(ax)
    fig.tight_layout()
    out_path = FIG_DIR / "fold_competitor_balance.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    """Generate all Phase 1.5 figures."""
    for path in (
        plot_cluster_collapse(),
        plot_fold_binder_balance(),
        plot_fold_competitor_balance(),
    ):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
