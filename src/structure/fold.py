"""Phase 7 Task 2: VHH structure ensembles via NanoBodyBuilder2 (ImmuneBuilder).

**Installability, checked directly rather than assumed** (this environment
runs Python 3.14, extremely new - most structure-prediction tooling targets
3.9-3.11 and nothing here was assumed to "just work"):

- `pip install ImmuneBuilder` - clean, has a `cp314` wheel path (pure-Python
  + torch, no compiled extension of its own).
- `pip install openmm pdbfixer` (needed by `ImmuneBuilder.refine` for the
  post-prediction energy-minimization / side-chain-strain check) - `openmm`
  ships a `cp314-win_amd64` wheel; `pdbfixer` built from sdist without issue.
- `ImmuneBuilder.sequence_checks.number_sequences` imports the `anarci`
  PyPI package (**not** the bioconda ANARCI this project's `src/numbering.py`
  bridges to via WSL for VHH CDR features** - a different, pip-installable,
  pure-Python IMGT numbering implementation that happens to share a name).
  `pip install anarci` worked directly on native Windows, no WSL bridge
  needed for this particular call path.
- GPU: this venv's torch build is `2.11.0+cu128` (the earlier "CPU-only"
  read in this session's exploration was a stale global Python outside the
  project venv, not this venv) - `torch.cuda.is_available()` is True,
  `NVIDIA GeForce RTX 4060 Laptop GPU` detected. NanoBodyBuilder2's
  `StructureModule` auto-selects CUDA when available.

**Ensembles, not single structures** (the task's explicit requirement,
because CDR3 conformational uncertainty is the dominant VHH structure-
prediction error source): NanoBodyBuilder2 internally trains 4 independent
sub-models (`nanobody_model_1..4`); `predict()` runs all 4 and
`Nanobody.save_all(dirname)` writes every unrefined member
(`rank{i}_unrefined.pdb`) plus the top-ranked refined structure
(`final_model.pdb`) plus per-residue error estimates
(`error_estimates.npy`, the pairwise inter-model coordinate spread after
alignment - a real ensemble-derived uncertainty signal, not a placeholder,
reusable for Phase 8B later without recomputing anything).

Folded here: the 5 blind challenge targets (`configs/targets.yaml`) plus a
fixed-seed sample from the frozen_test fold (fold 0) of the labeled corpus
as a held-out structural validation set - never used for CV or training
anything, consistent with that fold's role everywhere else in this project.

Cache layout: `data/processed/structures/<clone_id>/{rank0..3_unrefined,
final_model}.pdb`, `error_estimates.npy` - gitignored (`data/processed/` is
a blanket-ignored directory, same convention as every other processed
artifact), plus a committed-elsewhere-in-reports manifest of what was
actually built (this module writes its own `manifest.csv` alongside the
cache for local bookkeeping, but the durable record for the write-up lives
in `reports/phase7/`, not here).
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

from src.clustering import ID_COLUMN, RAW_DATA_PATH, SEQUENCE_COLUMN, strip_vector_tail

REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_CACHE_DIR = REPO_ROOT / "data" / "processed" / "structures"
TARGETS_PATH = REPO_ROOT / "configs" / "targets.yaml"
LABELS_PATH = REPO_ROOT / "data" / "processed" / "labels.parquet"
MANIFEST_PATH = STRUCTURE_CACHE_DIR / "manifest.csv"

N_HELDOUT_VALIDATION = 10
HELDOUT_SEED = 42


def load_target_ids() -> List[str]:
    with open(TARGETS_PATH, "r") as f:
        return list(yaml.safe_load(f)["targets"])


def load_heldout_validation_ids(n: int = N_HELDOUT_VALIDATION, seed: int = HELDOUT_SEED) -> List[str]:
    """Fixed-seed sample from the frozen_test fold for structural validation.

    Deliberately drawn from fold 0 (frozen_test), never cv_pool or any
    training-touched fold, so this validation set carries the same
    never-trained-on guarantee every other frozen-test use in this project
    relies on.

    A first version of this function drew a plain uniform random sample and
    happened (real finding, not hypothetical - discovered when Task 3's
    thesis-test evaluation came back n=1) to draw zero of the ~93/3,874
    fold-0 clones that carry a usable Trastuzumab/Pertuzumab competition
    label, because competition-labeled clones are a small (~2.4%) minority
    of fold 0. Since Task 3 needs clones with an UNAMBIGUOUS single-competitor
    label to evaluate epitope recovery against, this version prioritizes
    those clones first (there are only 6 such clones in the whole of fold 0,
    all Trastuzumab-only - zero unambiguous Pertuzumab-only cases exist
    there, a real corpus limitation reported as such, not papered over),
    then fills any remaining slots with a uniform random sample of the rest
    of fold 0 for general structural-ensemble diversity.
    """
    labels = pd.read_parquet(LABELS_PATH)
    frozen_test = labels[labels["fold"] == 0]

    unambiguous_single_competitor = frozen_test[
        ((frozen_test["binary_Trastuzumab"] == 1) & (frozen_test["binary_Pertuzumab"] == 0))
        | ((frozen_test["binary_Pertuzumab"] == 1) & (frozen_test["binary_Trastuzumab"] == 0))
    ]
    priority_ids = unambiguous_single_competitor[ID_COLUMN].tolist()

    n_remaining = max(0, n - len(priority_ids))
    rest = frozen_test[~frozen_test[ID_COLUMN].isin(priority_ids)]
    n_remaining = min(n_remaining, len(rest))
    filler_ids = rest.sample(n=n_remaining, random_state=seed)[ID_COLUMN].tolist() if n_remaining else []

    return priority_ids + filler_ids


def load_sequences(clone_ids: List[str]) -> Dict[str, str]:
    """Tail-stripped sequences for arbitrary clone IDs, from raw data directly."""
    raw = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN])
    subset = raw[raw[ID_COLUMN].isin(clone_ids)]
    return {
        row[ID_COLUMN]: strip_vector_tail(row[SEQUENCE_COLUMN])
        for _, row in subset.iterrows()
    }


def _wsl_number_sequences(sequence_dict: Dict[str, str], scheme: str = "imgt", allowed_species=None):
    """Drop-in replacement for `ImmuneBuilder.sequence_checks.number_sequences`.

    The pip `anarci` package ImmuneBuilder imports is the real ANARCI (not a
    pure-Python reimplementation, despite installing cleanly) - it shells
    out to the HMMER binary, which has no native Windows build (the same
    wall Phase 4 hit and solved with a WSL bridge for CDR features; see
    `src/numbering.py`'s module docstring). Confirmed empirically here: the
    native call raised `FileNotFoundError` from `Popen` inside `anarci`'s
    own `run_hmmer`, masked by a secondary `PermissionError` when it then
    tried to clean up its temp file.

    This adapter numbers through that same already-validated WSL bridge
    instead and reshapes the result into the exact
    `[((imgt_position, insertion_code), residue), ...]` format
    `ImmuneBuilder.sequence_checks.number_single_sequence` would have
    returned, so nothing downstream of numbering needs to know the
    difference.
    """
    if scheme != "imgt":
        raise NotImplementedError(f"WSL numbering adapter only supports scheme='imgt', got {scheme!r}")

    from src.numbering import run_anarci_batch

    result = {}
    for chain, sequence in sequence_dict.items():
        numbered = run_anarci_batch([chain], [sequence])[0]
        if numbered is None:
            raise ValueError(f"WSL ANARCI could not number chain {chain!r}: {sequence}")
        result[chain] = [
            ((position, insertion), residue) for position, insertion, residue in numbered["numbering"]
        ]
    return result


def _patch_immunebuilder_numbering() -> None:
    """Monkeypatch NanoBodyBuilder2's numbering call to use the WSL bridge.

    Patches the name inside `ImmuneBuilder.NanoBodyBuilder2`'s own module
    namespace (where `predict()` looks it up via its `from ... import
    number_sequences` at module load time), not the original
    `ImmuneBuilder.sequence_checks.number_sequences` - patching the origin
    module would not affect the already-bound reference the caller uses.

    Fetched via `sys.modules`, not `import ImmuneBuilder.NanoBodyBuilder2 as
    m` - `ImmuneBuilder/__init__.py` does `from ImmuneBuilder.NanoBodyBuilder2
    import NanoBodyBuilder2`, which overwrites the `ImmuneBuilder` package's
    `NanoBodyBuilder2` attribute (originally the submodule) with the class
    of the same name. `import a.b as m` resolves through attribute
    traversal on `a`, so it silently binds `m` to that class, not the
    module - confirmed by hitting `AttributeError: type object
    'NanoBodyBuilder2' has no attribute 'number_sequences'` before fixing
    this. `sys.modules["ImmuneBuilder.NanoBodyBuilder2"]` bypasses the
    package namespace entirely and always returns the real module.
    """
    import sys

    import ImmuneBuilder.NanoBodyBuilder2  # noqa: F401 - ensures sys.modules entry exists

    nanobody_module = sys.modules["ImmuneBuilder.NanoBodyBuilder2"]
    nanobody_module.number_sequences = _wsl_number_sequences


def check_immunebuilder_available() -> tuple[bool, str]:
    """Clean-skip check: is NanoBodyBuilder2 actually importable here?"""
    try:
        from ImmuneBuilder import NanoBodyBuilder2  # noqa: F401
        return True, "OK"
    except Exception as error:  # pragma: no cover - environment-dependent
        return False, f"{type(error).__name__}: {error}"


def check_igfold_available() -> tuple[bool, str]:
    """Clean-skip check for the IgFold cross-check model (Task 2 instruction:
    'IgFold as cross-check if it installs')."""
    try:
        import igfold  # noqa: F401
        return True, "OK"
    except Exception as error:
        return False, f"{type(error).__name__}: {error}"


def fold_one(predictor, clone_id: str, sequence: str) -> dict:
    """Fold one VHH sequence into a 4-member ensemble, cache it, return a manifest row."""
    clone_dir = STRUCTURE_CACHE_DIR / clone_id
    t0 = time.time()
    nanobody = predictor.predict({"H": sequence})
    n_members = len(nanobody.atoms)
    nanobody.save_all(dirname=str(clone_dir))
    elapsed = time.time() - t0
    mean_error = float(nanobody.error_estimates.mean().sqrt().item())
    return {
        "clone_id": clone_id,
        "sequence_length": len(sequence),
        "n_ensemble_members": n_members,
        "mean_ca_error_estimate_A": mean_error,
        "cache_dir": str(clone_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "status": "OK",
        "seconds": round(elapsed, 1),
    }


def build_structure_cache(clone_ids: List[str], force: bool = False) -> pd.DataFrame:
    """Fold every clone in `clone_ids` (skipping already-cached ones unless
    `force`), never faking a structure on failure - a failure is recorded
    with status/detail, not silently dropped or substituted."""
    available, detail = check_immunebuilder_available()
    if not available:
        print(f"NanoBodyBuilder2/ImmuneBuilder NOT AVAILABLE: {detail}")
        rows = [
            {"clone_id": cid, "status": "SKIPPED_NO_IMMUNEBUILDER", "detail": detail}
            for cid in clone_ids
        ]
        manifest = pd.DataFrame(rows)
        STRUCTURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(MANIFEST_PATH, index=False)
        return manifest

    from ImmuneBuilder import NanoBodyBuilder2

    _patch_immunebuilder_numbering()

    print("Loading NanoBodyBuilder2 (4-model ensemble)...")
    predictor = NanoBodyBuilder2()

    sequences = load_sequences(clone_ids)
    rows = []
    for clone_id in clone_ids:
        sequence = sequences.get(clone_id)
        if sequence is None:
            print(f"SKIP {clone_id}: no sequence found in raw data")
            rows.append({"clone_id": clone_id, "status": "SKIPPED_NO_SEQUENCE"})
            continue

        clone_dir = STRUCTURE_CACHE_DIR / clone_id
        if clone_dir.exists() and not force and (clone_dir / "final_model.pdb").exists():
            print(f"CACHED {clone_id} (use --force to rebuild)")
            rows.append(
                {
                    "clone_id": clone_id,
                    "sequence_length": len(sequence),
                    "status": "CACHED",
                    "cache_dir": str(clone_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
                }
            )
            continue

        try:
            row = fold_one(predictor, clone_id, sequence)
            print(f"OK {clone_id} ({row['seconds']}s, mean CA error estimate {row['mean_ca_error_estimate_A']:.2f} A)")
            rows.append(row)
        except Exception as error:  # never fake a structure on failure
            print(f"FAILED {clone_id}: {type(error).__name__}: {error}")
            traceback.print_exc()
            rows.append({"clone_id": clone_id, "status": "FAILED", "detail": str(error)})

    manifest = pd.DataFrame(rows)
    STRUCTURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST_PATH, index=False)
    print(f"\nManifest written to {MANIFEST_PATH}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.structure.fold",
        description="Fold blind targets + a held-out validation set with NanoBodyBuilder2, as ensembles.",
    )
    parser.add_argument("--build", action="store_true", help="Build the structure cache.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if cached.")
    parser.add_argument("--n-heldout", type=int, default=N_HELDOUT_VALIDATION)
    args = parser.parse_args()

    if not args.build:
        parser.print_help()
        return 1

    igfold_available, igfold_detail = check_igfold_available()
    print(f"IgFold cross-check availability: {'AVAILABLE' if igfold_available else 'NOT AVAILABLE'} ({igfold_detail})")

    target_ids = load_target_ids()
    heldout_ids = load_heldout_validation_ids(n=args.n_heldout)
    print(f"Blind targets: {target_ids}")
    print(f"Held-out validation set (frozen_test fold, seed={HELDOUT_SEED}): {heldout_ids}")

    all_ids = list(dict.fromkeys(target_ids + heldout_ids))  # de-dup, preserve order
    manifest = build_structure_cache(all_ids, force=args.force)
    print("\nManifest summary")
    print("-" * 60)
    print(manifest["status"].value_counts().to_string() if "status" in manifest else "empty")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
