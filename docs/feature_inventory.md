# Feature Inventory

Phase 3 uses handcrafted sequence features derived from the frozen Phase 2 labels table. These features summarize VHH amino acid composition, global biochemical behavior, and antibody-region structure without using test labels or learned protein language model embeddings.

| Feature | Category | Biological Meaning | Used In |
| --- | --- | --- | --- |
| `sequence_length` | Global sequence descriptor | Total number of amino acids in the VHH sequence; captures truncations, insertions, and broad differences in domain architecture that can affect antigen recognition. | Handcrafted baseline features |
| `aa_<residue>_frequency` | Amino acid composition | Normalized frequency of each standard amino acid; captures residue enrichment or depletion associated with binding surfaces, developability, and epitope preferences. | Handcrafted baseline features |
| Charged residue counts and fractions | Physicochemical composition | Abundance of acidic and basic residues; helps model electrostatic complementarity with HER2 epitope regions. | Handcrafted baseline features |
| Polar residue counts and fractions | Physicochemical composition | Fraction of polar side chains; reflects hydrogen-bonding capacity and solvent-facing interaction potential. | Handcrafted baseline features |
| Hydrophobic residue counts and fractions | Physicochemical composition | Fraction of hydrophobic side chains; can indicate buried interface propensity and hydrophobic contacts at the antibody-antigen surface. | Handcrafted baseline features |
| Aromatic residue counts and fractions | Physicochemical composition | Abundance of phenylalanine, tryptophan, and tyrosine; aromatic residues are common in antibody paratopes and can mediate stacking or hydrophobic contacts. | Handcrafted baseline features |
| Small residue counts and fractions | Physicochemical composition | Abundance of compact residues; may capture loop flexibility and packing constraints around CDRs. | Handcrafted baseline features |
| Sulfur-containing residue counts and fractions | Physicochemical composition | Methionine and cysteine content; may reflect stability, oxidation sensitivity, or conserved structural constraints. | Handcrafted baseline features |
| `molecular_weight` | Global biochemical descriptor | Approximate mass of the amino acid sequence; helps detect sequence-scale variation and unusual constructs. | Handcrafted baseline features |
| `aromaticity` | Global biochemical descriptor | Proportion of aromatic amino acids computed from the full sequence; may reflect paratope enrichment for aromatic contact residues. | Handcrafted baseline features |
| `instability_index` | Global biochemical descriptor | Empirical estimate of protein stability from dipeptide composition; unstable sequences may have altered expression or binding behavior. | Handcrafted baseline features |
| `isoelectric_point` | Global biochemical descriptor | Predicted pH at which the sequence has net neutral charge; can influence antigen interaction, solubility, and assay behavior. | Handcrafted baseline features |
| Charge-related descriptors | Global biochemical descriptor | Net sequence charge or charge group summaries; epitope recognition can depend on electrostatic compatibility between VHH and HER2 surface patches. | Baseline protocol and future feature expansion |
| Hydrophobicity descriptors | Global biochemical descriptor | Sequence-level or region-level hydrophobic tendency; helps represent hydrophobic interface contacts and nonspecific binding risk. | Baseline protocol and future feature expansion |
| Flexibility descriptors | Structural propensity | Sequence or region flexibility estimates; flexible CDR loops may access different antigen conformations and binding modes. | Baseline protocol and future feature expansion |
| CDR statistics | Antibody-region descriptor | Summary statistics for complementarity-determining regions, including region lengths and residue composition; CDRs form the primary antigen-contacting surface and are expected to be highly informative for epitope prediction. | Numbering-aware analysis and future baselines |
| Framework statistics | Antibody-region descriptor | Summary statistics for framework regions; framework residues shape CDR presentation, VHH stability, and possible indirect effects on epitope specificity. | Numbering-aware analysis and future baselines |

## Why These Features Help Epitope Prediction

Epitope prediction depends on recognizing sequence patterns that influence how each VHH presents its binding surface to HER2. Amino acid frequencies and physicochemical properties provide compact signals about charge, polarity, hydrophobicity, aromatic contact potential, and stability. Global descriptors such as molecular weight, isoelectric point, aromaticity, and instability index help identify broad biochemical differences that may correlate with assay outcomes or binding modes.

CDR and framework statistics add antibody-specific context. CDR features directly describe the most likely antigen-contacting regions, while framework features capture structural support that can alter CDR geometry. Together, these handcrafted features provide transparent Phase 3 baselines before Phase 4 adds learned ESM2, ProtT5, and AntiBERTy embeddings.
