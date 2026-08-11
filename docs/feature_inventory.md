# Feature Inventory

Phase 3 uses handcrafted sequence features derived from the frozen Phase 2 labels table, computed by `src/features.py` on tail-stripped VHH sequences (`src.clustering.load_labeled_sequences_stripped()` — the universal C-terminal 6xHis vector tail is removed before any descriptor is computed, so nothing here is contaminated by the constant tag). 36 features per clone, listed below exactly as implemented — no aspirational/future entries.

| Feature | Category | Biological Meaning |
| --- | --- | --- |
| `sequence_length` | Global sequence descriptor | Total number of amino acids in the tail-stripped VHH sequence; captures broad differences in domain architecture. |
| `molecular_weight` | Global biochemical descriptor (Biopython `ProteinAnalysis`) | Approximate mass of the sequence; detects sequence-scale variation. |
| `aromaticity` | Global biochemical descriptor | Proportion of aromatic amino acids (F, W, Y) across the full sequence. |
| `instability_index` | Global biochemical descriptor | Empirical estimate of protein stability from dipeptide composition. |
| `isoelectric_point` | Global biochemical descriptor | Predicted pH at which the sequence has net neutral charge. |
| `gravy_score` | Global biochemical descriptor | Grand average of hydropathy; overall hydrophobic/hydrophilic tendency. |
| `aa_<residue>_frequency` (×20) | Amino acid composition | Normalized frequency of each of the 20 standard amino acids. |
| `positive_residue_count` / `_fraction` | Physicochemical composition | Count/fraction of H, K, R (basic residues). |
| `negative_residue_count` / `_fraction` | Physicochemical composition | Count/fraction of D, E (acidic residues). |
| `aromatic_residue_count` / `_fraction` | Physicochemical composition | Count/fraction of F, W, Y. |
| `hydrophobic_residue_count` / `_fraction` | Physicochemical composition | Count/fraction of A, I, L, M, F, W, V, Y. |
| `polar_residue_count` / `_fraction` | Physicochemical composition | Count/fraction of C, D, E, H, K, N, Q, R, S, T. |

## Why These Features Help Epitope Prediction

Amino acid frequencies and physicochemical group fractions provide compact signals about charge, polarity, hydrophobicity, and aromatic contact potential — properties relevant to how a VHH's binding surface interacts with a HER2 epitope. The global descriptors (molecular weight, isoelectric point, aromaticity, instability index, GRAVY) capture broader biochemical differences across clones that may correlate with assay outcomes or expression/stability behavior. These handcrafted features are the Phase 3 baseline. CDR/framework-resolved features landed in Phase 4 (`src/cdr_features.py`); learned PLM embeddings (ESM2, ProtT5, AntiBERTy — see `src/embeddings.py`, `src/embedding_benchmark.py`) landed in Phase 5.
