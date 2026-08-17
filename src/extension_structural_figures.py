"""Post-Phase-9 extension (Phase 10E/12E) structural figures - the same
docking-render visual language `src/phase7_docking_figures.py` established
(dark theme, dual 3D panel, shared color scale), applied to the two real
findings this extension added on top of the frozen docking work rather than
re-running any docking:

1. ``real_epitope_structural_render.png`` - Panel A: the current
   footprint-based prior (``composite_prior_static``) on the real 1N8Z
   HER2 receptor. Panel B: the real epitope catalog Phase 10 built (5
   VHH-HER2 poses, `reports/phase10_domain_coverage/her2_epitope_catalog.csv`),
   colored by how many of those 5 poses actually contact each residue.
   Visualizes Phase 10's headline finding directly on the structure: where
   the prior has signal vs. where real nanobodies actually bind.
2. ``composite_prior_v1_vs_v2_structural_render.png`` - Panel A:
   ``composite_prior_static`` (v1, Phase 3/G2b). Panel B:
   ``composite_prior_v2`` (Phase 12), same shared color scale (both are the
   same metric, before/after, so one hue/one scale throughout - never two
   scales for one magnitude).

Colors and layout match `phase7_docking_figures.py` exactly for continuity:
the same dark theme constants, the same blue sequential ramp for prior
magnitude. A new orange sequential ramp (derived from the existing A9
"real/restraint-guided" orange, `#eb6834`) is used only for the real-pose
touch-count panel, since that is a genuinely different quantity (an
integer count of real observations, not a predicted probability) and
reusing blue there would visually claim it's the same kind of number.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "reports" / "phase10_domain_coverage" / "her2_epitope_catalog.csv"
PRIOR_V1_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
PRIOR_V2_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior_v2.parquet"
PHASE10_FIGURES_DIR = REPO_ROOT / "reports" / "phase10_domain_coverage" / "figures"
PHASE12_FIGURES_DIR = REPO_ROOT / "reports" / "phase12_improved_prior" / "figures"

# Same palette as src/phase7_docking_figures.py, reused verbatim for continuity.
DARK_BG = "#14141a"
DARK_PANE = "#1e1e26"
DARK_TEXT = "#e8e6e1"
DARK_GRID = "#3a3a44"
SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]
SEQUENTIAL_ORANGE = ["#fbe0d0", "#f5b797", "#ef8f5f", "#eb6834", "#a84718"]


def _load_receptor_full_length():
    """1N8Z receptor CA coordinates, with residue IDs already shifted to
    P04626 full-length numbering (G2b) so they line up directly with both
    prior parquets and the catalog's residue IDs - no offset juggling in
    the plotting code itself."""
    from src.priors import PDB_AUTHOR_TO_P04626_OFFSET
    from src.structure.dock import load_receptor_ca

    mature_ids, coords = load_receptor_ca()
    full_length_ids = mature_ids + PDB_AUTHOR_TO_P04626_OFFSET
    return full_length_ids, coords


def _dual_panel_render(
    out_path: Path,
    left_values,
    left_title: str,
    left_cmap,
    left_vmax: float,
    left_label: str,
    right_values,
    right_title: str,
    right_cmap,
    right_vmax: float,
    right_label: str,
    suptitle: str,
) -> Path:
    from matplotlib.colors import LinearSegmentedColormap

    receptor_ids, receptor_coords = _load_receptor_full_length()

    fig = plt.figure(figsize=(11, 6.0), facecolor=DARK_BG)
    panels = [
        (left_values, left_title, left_cmap, left_vmax, left_label),
        (right_values, right_title, right_cmap, right_vmax, right_label),
    ]
    for panel_idx, (values_by_id, title, cmap_colors, vmax, cbar_label) in enumerate(panels):
        ax = fig.add_subplot(1, 2, panel_idx + 1, projection="3d", facecolor=DARK_BG)
        cmap = LinearSegmentedColormap.from_list("seq", cmap_colors)
        values = values_by_id.reindex(receptor_ids).fillna(0.0).to_numpy()

        scatter = ax.scatter(
            receptor_coords[:, 0], receptor_coords[:, 1], receptor_coords[:, 2],
            c=values, cmap=cmap, vmin=0, vmax=vmax,
            s=14, depthshade=True,
        )
        ax.set_title(title, fontsize=11, color=DARK_TEXT)
        ax.set_axis_off()
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor(DARK_PANE)
            pane.set_edgecolor(DARK_GRID)
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.02, label=cbar_label)
        cbar.ax.yaxis.label.set_color(DARK_TEXT)
        cbar.ax.tick_params(colors=DARK_TEXT)
        cbar.outline.set_edgecolor(DARK_GRID)

    fig.suptitle(suptitle, fontsize=12, color=DARK_TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def plot_real_epitope_structural_render(
    out_path: Path = PHASE10_FIGURES_DIR / "real_epitope_structural_render.png",
) -> Path:
    prior = pd.read_parquet(PRIOR_V1_PATH).set_index("residue_id")["composite_prior_static"]

    catalog = pd.read_csv(CATALOG_PATH)
    touch_count = pd.Series(0, index=prior.index, dtype=float)
    for cell in catalog["true_epitope_full_length_residues"]:
        residues = [int(x) for x in cell.strip("[]").split(",") if x.strip()]
        for rid in residues:
            if rid in touch_count.index:
                touch_count.loc[rid] += 1

    return _dual_panel_render(
        out_path,
        left_values=prior,
        left_title="Current structural prior\n(trastuzumab/pertuzumab footprints)",
        left_cmap=SEQUENTIAL_BLUE,
        left_vmax=float(prior.max()),
        left_label="composite_prior_static",
        right_values=touch_count,
        right_title="Real epitope catalog\n(Phase 10, 5 VHH-HER2 poses)",
        right_cmap=SEQUENTIAL_ORANGE,
        right_vmax=float(touch_count.max()),
        right_label="# real VHH poses contacting residue",
        suptitle=(
            "HER2 receptor (1N8Z, real coordinates): where the current prior has signal "
            "vs. where real nanobodies actually bind"
        ),
    )


def plot_composite_prior_v1_vs_v2_render(
    out_path: Path = PHASE12_FIGURES_DIR / "composite_prior_v1_vs_v2_structural_render.png",
) -> Path:
    v2_df = pd.read_parquet(PRIOR_V2_PATH).set_index("residue_id")
    v1 = v2_df["composite_prior_static"]
    v2 = v2_df["composite_prior_v2"]
    # Shared vmax across both panels - same magnitude, before/after, per the
    # "one axis / one scale for one metric" rule this project already
    # follows in phase7_docking_figures.py's structural render.
    shared_vmax = float(max(v1.max(), v2.max()))

    return _dual_panel_render(
        out_path,
        left_values=v1,
        left_title="Composite Prior v1\n(Phase 3/G2b, footprints only)",
        left_cmap=SEQUENTIAL_BLUE,
        left_vmax=shared_vmax,
        left_label="prior score",
        right_values=v2,
        right_title="Composite Prior v2\n(Phase 12, + accessibility/protrusion/\npropensity/camelid terms)",
        right_cmap=SEQUENTIAL_BLUE,
        right_vmax=shared_vmax,
        right_label="prior score",
        suptitle=(
            "HER2 receptor (1N8Z): Composite Prior v1 vs. v2\n"
            "(NOT deployed - Phase 13 NO-GO; shown for illustration only)"
        ),
    )


def main() -> None:
    paths = [
        plot_real_epitope_structural_render(),
        plot_composite_prior_v1_vs_v2_render(),
    ]
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
