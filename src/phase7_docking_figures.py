"""Phase 7 Task 3 figures: the A9-vs-A8 thesis test, visualized.

Three real figures from already-computed artifacts - nothing here is
illustrative/schematic (contrast `src/her2_schematic_figure.py`, which is
explicitly a placeholder pending real coordinates; this phase has real
coordinates now):

1. ``thesis_test_pr_auc.png`` - per-clone PR-AUC, A8 (unrestrained) vs A9
   (restrained), from ``reports/phase7/docking_thesis_test.csv``.
2. ``contact_frequency_profile.png`` - per-residue contact frequency along
   the HER2 receptor for one representative clone, from
   ``reports/phase7/docking_contact_frequencies.csv``, with the true
   Trastuzumab footprint shaded.
3. ``docking_structural_render.png`` - the real 1N8Z HER2 receptor CA
   coordinates (``src.structure.dock.load_receptor_ca``), colored by
   predicted contact frequency, A8 vs A9 side by side.

Colors match this repo's existing validated palette
(``src/her2_schematic_figure.py``): blue ``#2a78d6`` for A8 (unrestrained),
orange ``#eb6834`` for A9 (restrained) - the same two-slot categorical
pairing already used for the README's HER2 domain schematic, re-validated
for this exact pairing via the dataviz skill's palette validator (worst
adjacent CVD deltaE 24.7, normal-vision deltaE 33.6 - both clear of every
gate). The structural render's magnitude scale uses the palette's blue
sequential ramp (single hue, light to dark - never a rainbow for a
magnitude encoding).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "reports" / "phase7"
FIGURES_DIR = RESULTS_DIR / "figures"
THESIS_TEST_PATH = RESULTS_DIR / "docking_thesis_test.csv"
CONTACT_FREQ_PATH = RESULTS_DIR / "docking_contact_frequencies.csv"

A8_COLOR = "#2a78d6"  # blue - unrestrained
A9_COLOR = "#eb6834"  # orange - restrained
FAR_BUCKET_BG = "#f0efec"  # neutral gray, diverging-pair midpoint
TEXT_MUTED = "#52514e"
INK = "#1a1a1a"
SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]

REPRESENTATIVE_CLONE = "ONU13"  # largest A9 improvement (0.086 -> 0.586 PR-AUC)


def plot_thesis_test_pr_auc(out_path: Path = FIGURES_DIR / "thesis_test_pr_auc.png") -> Path:
    result = pd.read_csv(THESIS_TEST_PATH).sort_values("nn_identity").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(len(result))
    width = 0.36

    far_mask = result["far_bucket"].to_numpy()
    if far_mask.any():
        far_end = np.where(far_mask)[0].max() + 0.5
        ax.axvspan(-0.5, far_end, color=FAR_BUCKET_BG, zorder=0, label="FAR bucket")

    ax.bar(x - width / 2, result["pr_auc_A8_unrestrained"], width, color=A8_COLOR, label="A8 (unrestrained)")
    ax.bar(x + width / 2, result["pr_auc_A9_restrained"], width, color=A9_COLOR, label="A9 (restrained)")

    ax.set_xticks(x)
    ax.set_xticklabels(result["clone_id"], rotation=30, ha="right")
    ax.set_ylabel("PR-AUC vs. true footprint proxy")
    ax.set_title(
        "Thesis test: restraint-guided (A9) vs. unrestrained (A8) docking\n"
        "epitope recovery, sorted by training-set similarity (shaded = FAR bucket)"
    )
    ax.legend(fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_contact_frequency_profile(
    clone_id: str = REPRESENTATIVE_CLONE,
    out_path: Path = FIGURES_DIR / "contact_frequency_profile.png",
) -> Path:
    from src.structure.dock import PDB_AUTHOR_TO_P04626_OFFSET, PRIOR_PATH

    freq = pd.read_csv(CONTACT_FREQ_PATH)
    clone_freq = freq[freq["clone_id"] == clone_id]
    prior = pd.read_parquet(PRIOR_PATH)
    footprint = prior.set_index("residue_id")["trastuzumab_footprint"]

    a8 = clone_freq[clone_freq["arm"] == "A8_unrestrained"].set_index("residue_id")["contact_frequency"]
    a9 = clone_freq[clone_freq["arm"] == "A9_restrained"].set_index("residue_id")["contact_frequency"]
    residue_ids = sorted(a8.index)  # docking_contact_frequencies.csv is 1N8Z-mature numbering

    fig, ax = plt.subplots(figsize=(10, 4.6))
    # footprint (prior["residue_id"]) is P04626 full-length (G2b); residue_ids
    # here is 1N8Z-mature - shift at this lookup boundary, same offset used
    # throughout src/structure/dock.py, src/uncertainty.py, src/fusion.py.
    full_length_residue_ids = [rid + PDB_AUTHOR_TO_P04626_OFFSET for rid in residue_ids]
    footprint_mask = (footprint.reindex(full_length_residue_ids).fillna(0) > 0).to_numpy()
    if footprint_mask.any():
        spans = np.where(footprint_mask)[0]
        ax.axvspan(
            residue_ids[spans.min()], residue_ids[spans.max()],
            color="#dfe7f4", zorder=0, label="True Trastuzumab footprint region",
        )

    ax.plot(residue_ids, a8.reindex(residue_ids), color=A8_COLOR, lw=1.6, label="A8 (unrestrained)")
    ax.plot(residue_ids, a9.reindex(residue_ids), color=A9_COLOR, lw=1.6, label="A9 (restrained)")

    ax.set_xlabel("HER2 residue (1N8Z mature numbering)")
    ax.set_ylabel("Docked-ensemble contact frequency")
    ax.set_title(f"Per-residue contact frequency along HER2 - {clone_id}")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


DARK_BG = "#14141a"
DARK_PANE = "#1e1e26"
DARK_TEXT = "#e8e6e1"
DARK_GRID = "#3a3a44"


def plot_structural_render(
    clone_id: str = REPRESENTATIVE_CLONE,
    out_path: Path = FIGURES_DIR / "docking_structural_render.png",
) -> Path:
    from matplotlib.colors import LinearSegmentedColormap

    from src.structure.dock import load_receptor_ca

    receptor_ids, receptor_coords = load_receptor_ca()
    freq = pd.read_csv(CONTACT_FREQ_PATH)
    clone_freq = freq[freq["clone_id"] == clone_id]

    cmap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_BLUE)
    # Shared vmax across both panels - a separate scale per panel would make
    # A8's much smaller magnitudes look artificially comparable to A9's.
    shared_vmax = max(
        clone_freq.loc[clone_freq["arm"] == arm, "contact_frequency"].max()
        for arm in ("A8_unrestrained", "A9_restrained")
    )

    fig = plt.figure(figsize=(11, 5.4), facecolor=DARK_BG)
    for panel, (arm, title) in enumerate(
        [("A8_unrestrained", "A8: unrestrained"), ("A9_restrained", "A9: restraint-guided")]
    ):
        ax = fig.add_subplot(1, 2, panel + 1, projection="3d", facecolor=DARK_BG)
        arm_freq = clone_freq[clone_freq["arm"] == arm].set_index("residue_id")["contact_frequency"]
        values = arm_freq.reindex(receptor_ids).fillna(0.0).to_numpy()

        scatter = ax.scatter(
            receptor_coords[:, 0], receptor_coords[:, 1], receptor_coords[:, 2],
            c=values, cmap=cmap, vmin=0, vmax=shared_vmax,
            s=14, depthshade=True,
        )
        ax.set_title(title, fontsize=11, color=DARK_TEXT)
        ax.set_axis_off()
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor(DARK_PANE)
            pane.set_edgecolor(DARK_GRID)
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.02, label="Contact frequency")
        cbar.ax.yaxis.label.set_color(DARK_TEXT)
        cbar.ax.tick_params(colors=DARK_TEXT)
        cbar.outline.set_edgecolor(DARK_GRID)

    fig.suptitle(
        f"HER2 receptor (1N8Z, real coordinates), colored by docked-ensemble "
        f"contact frequency - {clone_id}",
        fontsize=12, color=DARK_TEXT,
    )
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def main() -> None:
    paths = [
        plot_thesis_test_pr_auc(),
        plot_contact_frequency_profile(),
        plot_structural_render(),
    ]
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
