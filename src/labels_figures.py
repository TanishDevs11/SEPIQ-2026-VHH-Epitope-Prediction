"""Phase 2, Task 3 figures: discreteness, the threshold decision, and the
formulation comparison. Reads the already-committed aggregate JSON in
reports/phase2/ (discreteness.json, formulation_comparison.json) plus a
light recomputation of the raw per-competitor diff distributions for the
histogram panel (small, 19,367-row frame - not the 1.84M-row raw CSV).
Figures saved to reports/phase2/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.labels import (
    COMPETITOR_COLS,
    PRINCIPLED_CUTOFF,
    REPORTS_DIR,
    build_differenced_frame,
)

FIG_DIR = REPORTS_DIR / "figures"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRID_GRAY = "#c9c8c2"
TEXT_MUTED = "#52514e"
COMPETITOR_COLORS = {"Trastuzumab": BLUE, "Pertuzumab": ORANGE, "RabMAb": AQUA}


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_GRAY)
    ax.spines["bottom"].set_color(GRID_GRAY)
    ax.tick_params(colors=TEXT_MUTED)
    ax.yaxis.grid(True, color=GRID_GRAY, linewidth=0.7, alpha=0.6)
    ax.set_axisbelow(True)


def plot_discreteness_by_depth() -> Path:
    """Top-4 exact-value mass concentration vs. read-depth bucket, on one
    representative competition-arm diff column - the direct evidence for
    "low-depth labels are barely better than noise": at 1-9 reads, 98.5% of
    all diff values collapse onto just 4 exact numbers; by 300+ reads, the
    same top-4 values cover only 5.4%.
    """
    discreteness = json.loads((REPORTS_DIR / "discreteness.json").read_text())
    by_bucket = discreteness["depth_stratified_discreteness"]["by_depth_bucket"]
    rep_col = discreteness["depth_stratified_discreteness"]["representative_column"]

    order = ["1-9", "10-29", "30-99", "100-299", "300+"]
    top4_pct = [by_bucket[b]["top_k_cum_pct"][-1] for b in order]
    n_unique = [by_bucket[b]["n_unique"] for b in order]
    n_clones = [by_bucket[b]["n"] for b in order]

    fig, ax1 = plt.subplots(figsize=(8.5, 5.5))
    bars = ax1.bar(order, top4_pct, width=0.55, color=BLUE)
    ax1.set_ylabel("Top-4 exact-value mass (%)", color=BLUE)
    ax1.set_xlabel("Total NGS reads (depth bucket)", color=TEXT_MUTED)
    ax1.set_ylim(0, 108)
    _style_axis(ax1)
    for bar, pct, n, u in zip(bars, top4_pct, n_clones, n_unique):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{pct:.1f}%\n(n={n:,}, {u} unique)",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0b0b0b",
        )
    ax1.set_title(
        "Low-depth competition-arm diffs are nearly categorical, not continuous\n"
        f"(top-4 exact-value mass, {rep_col.replace('Marin-', '')})",
        loc="left",
        fontsize=10,
    )
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "discreteness_by_depth.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_diff_distribution_with_cutoff() -> Path:
    """Per-competitor diff_<competitor> histogram, with the principled
    +-1.3 cutoff marked - shows the unimodal, no-natural-valley shape the
    binary cutoff has to be imposed on rather than read off."""
    df = build_differenced_frame()
    binders = df[df["is_binder"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)

    for ax, competitor in zip(axes, COMPETITOR_COLS):
        col = f"diff_{competitor}"
        vals_full = binders[col].dropna()
        n_compete = int((vals_full >= PRINCIPLED_CUTOFF).sum())
        n_not = int((vals_full <= -PRINCIPLED_CUTOFF).sum())
        n_ambig = int(len(vals_full) - n_compete - n_not)
        vals = vals_full[vals_full.abs() <= 10]  # trim extreme clamp-driven tail for readability only
        color = COMPETITOR_COLORS[competitor]
        ax.hist(vals, bins=80, color=color, edgecolor="none")
        ax.axvline(PRINCIPLED_CUTOFF, color="#c0392b", linestyle="--", linewidth=1.2)
        ax.axvline(-PRINCIPLED_CUTOFF, color="#c0392b", linestyle="--", linewidth=1.2)
        ax.set_title(
            f"{competitor}\ncompetes={n_compete}  ambiguous={n_ambig}  not={n_not}",
            fontsize=9,
        )
        ax.set_xlabel("diff = IE(arm) - IE(baseline)", fontsize=8, color=TEXT_MUTED)
        _style_axis(ax)

    axes[0].set_ylabel("Binder count", color=TEXT_MUTED)
    fig.suptitle(
        "Baseline-differenced competition signal is unimodal, not bimodal - "
        "the +-1.3 cutoff is imposed, not discovered",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "diff_distribution_with_cutoff.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_formulation_label_counts() -> Path:
    """Usable label counts per competitor: CONTINUOUS/HURDLE (identical
    count) vs. BINARY (positive + negative, ambiguous band excluded)."""
    formulations = json.loads((REPORTS_DIR / "formulation_comparison.json").read_text())
    per_comp = formulations["per_competitor"]
    competitors = list(COMPETITOR_COLS.keys())

    continuous = [per_comp[c]["continuous_or_hurdle_usable"] for c in competitors]
    binary_pos = [per_comp[c]["binary_positive_competes"] for c in competitors]
    binary_neg = [per_comp[c]["binary_negative_not_compete"] for c in competitors]
    binary_ambig = [per_comp[c]["binary_ambiguous_excluded"] for c in competitors]

    x = np.arange(len(competitors))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.bar(x - width / 2, continuous, width, label="CONTINUOUS / HURDLE\n(non-missing diff)", color=BLUE)
    ax.bar(
        x + width / 2,
        [p + n for p, n in zip(binary_pos, binary_neg)],
        width,
        label="BINARY\n(|diff| >= 1.3 only)",
        color=ORANGE,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(competitors)
    ax.set_ylabel("Usable labeled binders", color=TEXT_MUTED)
    ax.set_title("BINARY discards the ambiguous middle;\nCONTINUOUS/HURDLE keep it", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for i, (c, b) in enumerate(zip(continuous, [p + n for p, n in zip(binary_pos, binary_neg)])):
        ax.text(i - width / 2, c + 15, f"{c:,}", ha="center", fontsize=8)
        ax.text(i + width / 2, b + 15, f"{b:,}", ha="center", fontsize=8)
    _style_axis(ax)

    ax = axes[1]
    ax.bar(x, binary_pos, width, label="competes (diff >= +1.3)", color="#c44e52")
    ax.bar(x, binary_neg, width, bottom=binary_pos, label="does not compete (diff <= -1.3)", color="#4c72b0")
    ax.bar(
        x,
        binary_ambig,
        width,
        bottom=[p + n for p, n in zip(binary_pos, binary_neg)],
        label="ambiguous (excluded)",
        color="#c9c8c2",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(competitors)
    ax.set_ylabel("Binders with a non-missing diff", color=TEXT_MUTED)
    ax.set_title("Within BINARY's usable population,\nthe ambiguous band is the majority", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style_axis(ax)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "formulation_label_counts.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    for path in (
        plot_discreteness_by_depth(),
        plot_diff_distribution_with_cutoff(),
        plot_formulation_label_counts(),
    ):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
