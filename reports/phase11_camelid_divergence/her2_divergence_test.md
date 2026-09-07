# HER2-specific camelid-divergence test (Phase 11, qualitative)

Human P04626 full-length ECD (1-624) vs. its Vicugna pacos (alpaca) ERBB2
ortholog, UniProt `A0A6I9IK38` (unreviewed TrEMBL,
the only Vicugna pacos ERBB2 entry in UniProt as of 2026-08-17). Real
pairwise global alignment (BLOSUM62, affine gaps), same method as
`src.external_validation.her2_alignment`.

- Alignment identity, human vs. camelid ERBB2: **0.9231**
  (624 aligned positions)
- Overall per-residue divergence rate across the whole ECD: **0.077**

## Does the divergence rate differ inside known footprints / the real epitope catalog?

| region | n aligned residues | divergence rate |
|---|---:|---:|
| Whole ECD (background) | 624 | 0.077 |
| Trastuzumab footprint | 42 | 0.071 |
| Pertuzumab footprint | 118 | 0.042 |
| Real epitope catalog (Phase 10, 5 poses pooled) | 65 | 0.154 |

## Per-domain divergence rate

| domain | n aligned residues | divergence rate |
|---|---:|---:|
| Domain I | 195 | 0.108 |
| Domain II | 125 | 0.024 |
| Domain III | 168 | 0.077 |
| Domain IV | 114 | 0.079 |
| signal peptide (1-22) | 22 | 0.091 |

