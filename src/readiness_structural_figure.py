"""Endgame readiness audit (`reports/final_readiness_audit.md`, S1.3)
structural figure - same dual-panel dark-theme visual language as
`src/extension_structural_figures.py`/`src/phase7_docking_figures.py`,
reusing that module's rendering primitive directly rather than
reimplementing it.

``contact_definition_structural_render.png`` - Panel A: this project's own
binary <=4.5A heavy-atom contact set for 1N8Z chain C (Trastuzumab arm),
`src.priors.compute_contact_residues()`, unchanged from the deployed
composite prior's build step. Panel B: the official Voronota-LT area-based
contact definition (the same procedure verified against the organizers'
5F7L worked example), real per-residue contact area in A^2, from a cached
run against 1N8Z (`reports/final_readiness/
voronota_lt_1n8z_chainC_contacts.csv` - Voronota-LT v1.1.497, exact command
in `reports/final_readiness_audit.md` S1.2/1.3; not re-run here since the
binary is an external tool, not part of this repo).

Visualizes S1.3's finding directly: every one of our binary-cutoff
residues is a subset of the area-based set (no blue-only points), and the
handful of area-only "fringe" residues Voronota-LT finds sit immediately
adjacent to the core footprint, not scattered across the structure -
exactly why the deployed 6-8A spatial dilation already recovers almost all
of them (S1.3's 11/12 finding).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.extension_structural_figures import (
    DARK_BG,
    SEQUENTIAL_BLUE,
    SEQUENTIAL_ORANGE,
    _dual_panel_render,
)
from src.priors import PDB_AUTHOR_TO_P04626_OFFSET, compute_contact_residues, load_structure

REPO_ROOT = Path(__file__).resolve().parent.parent
VORONOTA_CSV_PATH = REPO_ROOT / "reports" / "final_readiness" / "voronota_lt_1n8z_chainC_contacts.csv"
FIGURES_DIR = REPO_ROOT / "reports" / "final_readiness" / "figures"


def _our_contact_series_full_length() -> pd.Series:
    """Our own binary <=4.5A contact set for 1N8Z chain C, full-length-keyed."""
    structure = load_structure("1N8Z")
    model = structure[0]
    contacts_mature = compute_contact_residues(model["C"], [model["A"], model["B"]])
    full_length_ids = [rid + PDB_AUTHOR_TO_P04626_OFFSET for rid in contacts_mature]
    return pd.Series(1.0, index=pd.Index(full_length_ids, name="residue_id"))


def _voronota_area_series_full_length() -> pd.Series:
    """Cached Voronota-LT per-residue contact area for 1N8Z chain C, full-length-keyed."""
    df = pd.read_csv(VORONOTA_CSV_PATH)
    df["residue_id"] = df["residue_id_mature"] + PDB_AUTHOR_TO_P04626_OFFSET
    return df.set_index("residue_id")["voronota_lt_area_A2"]


def plot_contact_definition_structural_render(
    out_path: Path = FIGURES_DIR / "contact_definition_structural_render.png",
) -> Path:
    ours = _our_contact_series_full_length()
    voronota = _voronota_area_series_full_length()

    return _dual_panel_render(
        out_path,
        left_values=ours,
        left_title="Our contact definition\n(binary, <=4.5A heavy-atom cutoff)",
        left_cmap=SEQUENTIAL_BLUE,
        left_vmax=1.0,
        left_label="contact (1) / no contact (0)",
        right_values=voronota,
        right_title="Official contact definition\n(Voronota-LT, area-weighted)",
        right_cmap=SEQUENTIAL_ORANGE,
        right_vmax=float(voronota.max()),
        right_label="contact area (A^2)",
        suptitle=(
            "HER2 receptor (1N8Z), Trastuzumab arm:\n"
            "our binary contact cutoff vs. the official Voronota-LT area-weighted definition"
        ),
    )


def main() -> None:
    path = plot_contact_definition_structural_render()
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
