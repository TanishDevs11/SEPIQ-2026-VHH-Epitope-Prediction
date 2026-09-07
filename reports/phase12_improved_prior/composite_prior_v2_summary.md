# Composite Prior v2 (Phase 12 / E12)

Combines the existing (Phase 3/G2b) trastuzumab/pertuzumab-footprint-based
`composite_prior_static` with ablation-earned candidate terms, weighted by
each term's own PR-AUC margin over the A0 uniform baseline on the Phase 7
external corpus (`ablation_results.md`) - not fit to the 3-5 real HER2 cases.

## Weights used (0.0 = ablated out, did not clear the A0 baseline)

| term | weight |
|---|---:|
| composite_prior_static | 0.500 |
| accessibility | 0.183 |
| protrusion | 0.176 |
| nb_epitope_propensity | 0.106 |
| camelid_divergence | 0.035 |

**Hard `exposure_mask` gate removed** (deliberate change from v1): 20 of the
65 pooled real epitope residues in Phase 10's catalog (31%) have
`exposure_mask == 0` under the old binary apo-SASA cutoff - a hard gate would
have zeroed real epitope mass regardless of term quality. Replaced with the
continuous, ablation-scored `accessibility` term instead.

## Domain-level mean/max prior mass, v1 vs v2

| domain | n residues | mean v1 | mean v2 | max v1 | max v2 |
|---|---:|---:|---:|---:|---:|
| Domain I | 195 | 0.0950 | 0.2434 | 0.6414 | 0.8221 |
| Domain II | 125 | 0.1765 | 0.3294 | 0.5917 | 0.8059 |
| Domain III | 168 | 0.0607 | 0.2186 | 0.2963 | 0.6187 |
| Domain IV | 114 | 0.1585 | 0.3126 | 0.6279 | 0.8865 |

