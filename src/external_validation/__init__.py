"""Phase 7 external validation: scoring the docking/prior machinery against
real SAbDab-nano nanobody-antigen co-complexes external to this project's
own frozen HER2 pipeline.

Built strictly on top of the Phase 7 audit's frozen findings
(`reports/phase7_external/feasibility_audit.md`) and this project's existing
Phase 7/8A modules (`src/priors.py`, `src/structure/fold.py`,
`src/structure/dock.py`, `src/bin_classifier.py`) - nothing here regenerates
`data/processed/splits.parquet`, `data/processed/labels.parquet`, the HER2
composite prior, or the bin classifier checkpoints; all are loaded read-only.
"""
