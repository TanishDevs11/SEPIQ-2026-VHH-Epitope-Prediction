"""Official-template Track A submission I/O (Task-0-confirmed schema).

`reports/submission_build/task0_template_audit.md` established the real
`data/Template/prediction_template_ONU{11,13,23}.csv` schema: columns
``chain, seqNum, resName, prediction``; chain A rows are HER2 residues
1-624 in `src/her2_numbering.py`'s P04626 full-length numbering (a direct,
1:1, no-offset match to `get_residue_ids()`); chain B rows are the VHH
paratope, sequentially numbered 1..N over this project's own tail-stripped
sequence (`data.interim.sequences_stripped.fasta` /
`src.clustering.load_labeled_sequences_stripped()`), NOT IMGT.

This module only reads templates and writes filled-in copies of them - it
never touches `src/priors.py`, `src/her2_numbering.py`,
`data/reference/her2_residue_prior.parquet`, or `submissions/latest.csv`.
Score dictionaries (residue id -> probability) are supplied by callers
(`src/paratope.py` for chain B; Task 1/3 build scripts for chain A) so this
module stays a pure format adapter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = REPO_ROOT / "data" / "Template"
TEMPLATE_COLUMNS = ["chain", "seqNum", "resName", "prediction"]

TEMPLATE_TARGETS = ["ONU11", "ONU13", "ONU23"]


def template_path(target_id: str) -> Path:
    path = TEMPLATE_DIR / f"prediction_template_{target_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"No official template for {target_id!r} at {path}")
    return path


def load_template(target_id: str) -> pd.DataFrame:
    """Load one target's official template, chain/seqNum/resName only."""
    df = pd.read_csv(template_path(target_id), usecols=["chain", "seqNum", "resName"])
    if list(df.columns) != ["chain", "seqNum", "resName"]:
        raise ValueError(f"{target_id}: unexpected template columns {list(df.columns)}")
    return df


def fill_template(
    target_id: str,
    chain_a_scores: Dict[int, float],
    chain_b_scores: Dict[int, float],
) -> pd.DataFrame:
    """Fill one target's template `prediction` column from two score dicts.

    Row set and order are taken verbatim from the template (Task 0: grouped
    by chain, ascending seqNum within each chain) - this function never
    reorders or drops rows. A `seqNum` absent from the supplied score dict
    gets 0.0, never a missing/NaN cell, so every template row is filled.
    """
    df = load_template(target_id)

    def _score(row: pd.Series) -> float:
        table = chain_a_scores if row["chain"] == "A" else chain_b_scores
        return float(table.get(int(row["seqNum"]), 0.0))

    df["prediction"] = df.apply(_score, axis=1)
    return df[TEMPLATE_COLUMNS]


def write_submission(target_id: str, filled: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filled.to_csv(out_path, index=False)


def out_path_for(variant: str, target_id: str) -> Path:
    return REPO_ROOT / "submissions" / "track_a" / variant / f"prediction_{target_id}.csv"
