# Phase 13 (E13): re-evaluation of Composite Prior v2

## 1. Primary: does the v2 blending recipe help, on the n=234 external corpus?

The generic (HER2-independent) part of Composite Prior v2's recipe -
accessibility + protrusion + nb_epitope_propensity, weighted exactly as
in v2 (renormalized to exclude the HER2-only `composite_prior_static`
term) - vs. the single best individual term (accessibility) and a naive
unweighted average of the same three terms. Paired per-structure sign test.

| comparison | n | mean delta | n favoring blend | n favoring other | p-value |
|---|---:|---:|---:|---:|---:|
| blend vs. best solo term (accessibility) | 234 | +0.0044 | 126 | 108 | 2.664e-01 |
| blend vs. naive unweighted average | 234 | -0.0019 | 121 | 113 | 6.473e-01 |

Mean PR-AUC: blended=0.1414, best solo (accessibility)=0.1369, naive average=0.1432.

## 2. Qualitative: per-case PR-AUC, v1 vs. v2, on Phase 10's 5 real HER2 poses

Never the deciding signal (n=5, not statistically powered) - but scored
per-case (Phase 9's own established methodology: mean PR-AUC across
cases, never beaten on any single case) rather than pooled-residue,
because that is the metric this project's actual go/no-go calls have
always used.

| VHH | PDB | n epitope | PR-AUC v1 (composite_prior_static) | PR-AUC v2 (composite_prior_v2) | delta |
|---|---|---:|---:|---:|---:|
| 27A05 | 9MTE | 23 | 0.0416 | 0.0459 | +0.0043 |
| 47D05 | 9MTE | 14 | 0.1278 | 0.0884 | -0.0394 |
| 29E09 | 9MTX | 19 | 0.0380 | 0.0430 | +0.0049 |
| NM-02 | 7QVK | 18 | 0.0369 | 0.0389 | +0.0020 |
| 2Rs15d | 5MY6 | 18 | 0.1130 | 0.0861 | -0.0269 |

Mean PR-AUC v1: 0.0715, mean PR-AUC v2: 0.0605. v2 wins on 3/5 cases.

