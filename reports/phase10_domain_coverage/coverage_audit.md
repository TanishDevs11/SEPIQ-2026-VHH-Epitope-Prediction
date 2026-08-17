# Domain coverage audit (Phase 10, Task 10.3)

Current structural prior footprints (`data/reference/her2_residue_prior.parquet`,
P04626 full-length numbering, G2b) vs. the real epitope catalog built in Task 10.2.

## Current prior coverage by domain

| Domain | full-length range | residues in domain | trastuzumab footprint | pertuzumab footprint | any current footprint | % domain covered |
|---|---|---:|---:|---:|---:|---:|
| Domain I | 23-217 | 195 | 0 | 53 | 53 | 27.2% |
| Domain II | 218-342 | 125 | 0 | 65 | 65 | 52.0% |
| Domain III | 343-510 | 168 | 0 | 0 | 0 | 0.0% |
| Domain IV | 511-652 | 114 | 42 | 0 | 42 | 36.8% |

## Headline: real-epitope-mass coverage gap

- Pooled distinct real epitope residues across all 5 known HER2-VHH poses: **65**
- Of those, in Domain I or III (current prior has zero footprint mass there by construction): **52 (80.0%)**
- Of those, NOT covered by any current trastuzumab/pertuzumab footprint residue: **45 (69.2%)**
- In Domain I/III AND uncovered (the strict headline number): **34**

