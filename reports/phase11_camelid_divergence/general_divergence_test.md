# General cross-antigen camelid-divergence test (Phase 11, statistically powered arm)

Scope correction made this session: the camelid-divergence hypothesis only
applies to human-origin antigens (a camelid ortholog must exist to define
a divergence gradient), so the Phase 7 n=235 external scorable set is
first restricted to human-origin clusters, then further narrowed by real
UniProt/ortholog resolution - not assumed to stay at 115 or 235.

## Funnel

| step | n |
|---|---:|
| n_human_origin_clusters | 115 |
| n_resolved_uniprot_accession | 111 |
| n_with_gene_name | 110 |
| n_with_camelid_ortholog | 94 |

## Sign test: is the true epitope more divergent from the camelid ortholog than background?

Per structure: `delta = epitope_divergence_rate - background_divergence_rate`.
Sign test across structures (same methodology as Phase 4/6/7's sign tests).

| metric | value |
|---|---:|
| n_scored_structures | 94 |
| n_delta_positive | 51 |
| n_delta_negative | 40 |
| n_delta_tied | 3 |
| mean_delta | 0.0496 |
| median_delta | 0.0180 |
| sign_test_p_value | 0.2945 |

