# Phase 12 (E12) ablation: candidate terms for Composite Prior v2

PR-AUC of each candidate term against the real 4.5 A true epitope, per
structure, across (up to) 234 scorable Phase 7 external clusters
(all locally cached from the Phase 7 session - no new downloads needed for
the three structural/sequence terms; the camelid term reuses Phase 11's
n=94 human-origin-with-ortholog subset). Paired per-structure delta
(PR-AUC minus that structure's own uniform-prevalence baseline) plus a sign
test across structures - the same methodology as Phase 4/6/7/11's sign
tests, robust to degenerate rows a single pooled mean-vs-mean comparison
is not (one such row, 8GZ3, had zero standard-residue-mappable antigen
positions and was excluded before any aggregate was computed, not after -
see `build_case_data`'s inline guard).

| term | n | mean PR-AUC | mean prevalence (A0) | mean delta | n delta>0 | n delta<0 | sign test p |
|---|---:|---:|---:|---:|---:|---:|---:|
| accessibility | 234 | 0.1369 | 0.0757 | +0.0612 | 230 | 4 | 8.97e-63 |
| protrusion | 234 | 0.1348 | 0.0757 | +0.0591 | 220 | 14 | 8.80e-49 |
| nb_epitope_propensity | 234 | 0.1112 | 0.0757 | +0.0355 | 206 | 28 | 1.11e-34 |
| camelid_divergence (n=94 subset) | 94 | 0.0822 | 0.0705 | +0.0117 | 51 | 14 | 4.48e-06 |

