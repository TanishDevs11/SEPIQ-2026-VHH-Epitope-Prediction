# Feature Inventory

Phase 3 uses handcrafted sequence features derived from the frozen Phase 2
labels table. These features summarize VHH amino acid composition, global
biochemical behavior, and antibody-region structure without using test labels
or learned protein language model embeddings.

The implemented Phase 3 feature table is computed by `src/features.py` on
tail-stripped VHH sequences loaded through
`src.clustering.load_labeled_sequences_stripped()`. The universal C-terminal
6xHis vector tail is removed before any descriptor is computed, so the
features are not contaminated by the constant expression tag. The current
implementation emits 36 numeric features per clone.

| Feature | Category | Biological Meaning | Used In |
| --- | --- | --- | --- |
| `sequence_length` | Global sequence descriptor | Total number of amino acids in the tail-stripped VHH sequence; captures truncations, insertions, and broad differences in domain architecture that can affect antigen recognition. | Handcrafted baseline features |
| `molecular_weight` | Global biochemical descriptor | Approximate mass of the amino acid sequence; helps detect sequence-scale variation and unusual constructs. | Handcrafted baseline features |
| `aromaticity` | Global biochemical descriptor | Proportion of aromatic amino acids computed from the full sequence; may reflect paratope enrichment for aromatic contact residues. | Handcrafted baseline features |
| `instability_index` | Global biochemical descriptor | Empirical estimate of protein stability from dipeptide composition; unstable sequences may have altered expression or binding behavior. | Handcrafted baseline features |
| `isoelectric_point` | Global biochemical descriptor | Predicted pH at which the sequence has net neutral charge; can influence antigen interaction, solubility, and assay behavior. | Handcrafted baseline features |
| `gravy_score` | Global biochemical descriptor | Grand average of hydropathy; captures overall hydrophobic or hydrophilic tendency. | Handcrafted baseline features |
| `aa_<residue>_frequency` (x20) | Amino acid composition | Normalized frequency of each standard amino acid; captures residue enrichment or depletion associated with binding surfaces, developability, and epitope preferences. | Handcrafted baseline features |
| `positive_residue_count` / `positive_residue_fraction` | Physicochemical composition | Count and fraction of H, K, and R; helps model electrostatic complementarity with HER2 epitope regions. | Handcrafted baseline features |
| `negative_residue_count` / `negative_residue_fraction` | Physicochemical composition | Count and fraction of D and E; helps model acidic residue enrichment and electrostatic compatibility. | Handcrafted baseline features |
| `aromatic_residue_count` / `aromatic_residue_fraction` | Physicochemical composition | Count and fraction of F, W, and Y; aromatic residues are common in antibody paratopes and can mediate stacking or hydrophobic contacts. | Handcrafted baseline features |
| `hydrophobic_residue_count` / `hydrophobic_residue_fraction` | Physicochemical composition | Count and fraction of A, I, L, M, F, W, V, and Y; can indicate buried interface propensity and hydrophobic contacts at the antibody-antigen surface. | Handcrafted baseline features |
| `polar_residue_count` / `polar_residue_fraction` | Physicochemical composition | Count and fraction of C, D, E, H, K, N, Q, R, S, and T; reflects hydrogen-bonding capacity and solvent-facing interaction potential. | Handcrafted baseline features |

## Planned / Numbering-Aware Feature Expansion

Phase 3 also established antibody-numbering utilities so future feature sets
can add CDR and framework statistics without changing the frozen-label or
frozen-split contract.

| Feature Family | Category | Biological Meaning | Used In |
| --- | --- | --- | --- |
| CDR statistics | Antibody-region descriptor | Summary statistics for complementarity-determining regions, including region lengths and residue composition; CDRs form the primary antigen-contacting surface and are expected to be highly informative for epitope prediction. | Numbering-aware analysis and future baselines |
| Framework statistics | Antibody-region descriptor | Summary statistics for framework regions; framework residues shape CDR presentation, VHH stability, and possible indirect effects on epitope specificity. | Numbering-aware analysis and future baselines |
| Charge-related descriptors | Global or region biochemical descriptor | Net sequence charge or charge group summaries; epitope recognition can depend on electrostatic compatibility between VHH and HER2 surface patches. | Baseline protocol and future feature expansion |
| Hydrophobicity descriptors | Global or region biochemical descriptor | Sequence-level or region-level hydrophobic tendency; helps represent hydrophobic interface contacts and nonspecific binding risk. | Baseline protocol and future feature expansion |
| Flexibility descriptors | Structural propensity | Sequence or region flexibility estimates; flexible CDR loops may access different antigen conformations and binding modes. | Baseline protocol and future feature expansion |

## Why These Features Help Epitope Prediction

Epitope prediction depends on recognizing sequence patterns that influence how
each VHH presents its binding surface to HER2. Amino acid frequencies and
physicochemical properties provide compact signals about charge, polarity,
hydrophobicity, aromatic contact potential, and stability. Global descriptors
such as molecular weight, isoelectric point, aromaticity, instability index,
and GRAVY help identify broad biochemical differences that may correlate with
assay outcomes or binding modes.

CDR and framework statistics add antibody-specific context once numbering-aware
features are promoted into the model table. CDR features directly describe the
most likely antigen-contacting regions, while framework features capture
structural support that can alter CDR geometry. Together, these handcrafted
features provide transparent Phase 3 baselines before learned ESM2, ProtT5,
and AntiBERTy embedding work is layered in Phase 4.
